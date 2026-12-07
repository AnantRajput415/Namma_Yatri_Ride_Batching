"""Shared constants and helpers for the NY Pool greedy-vs-MILP pipeline.

Parameters mirror nypool2.18.ipynb so the greedy replay reproduces the notebook's behaviour.
"""
import math
import os

import numpy as np
import requests
import h3.api.basic_int as h3i

# ─── Parameters (same as nypool2.18) ─────────────────────────────
H3_RES = 9
K_NEIGHBOR = 2          # H3 rings around B's pickup to look for active rides
K_SIM = 2               # dilation used in path similarity
DIR_THRESHOLD = 90.0    # max bearing difference (deg)
SIM_MIN = 0.01          # greedy only checks OSRM if best similarity > this
DETOUR_MAX = 30.0       # max detour (%) for either rider
RETRY_S = 15            # a waiting ride is re-tried at most every 15 s

# Bangalore OSRM extract (osrm_blr)
BBOX = dict(lat_min=12.55, lat_max=13.60, lon_min=77.25, lon_max=78.05)
IST_OFFSET = np.timedelta64(330, "m")

OSRM_URL = os.environ.get("OSRM_URL", "http://127.0.0.1:5000")


# ─── Geometry ────────────────────────────────────────────────────
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def bearing(lat1, lon1, lat2, lon2):
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(math.radians(lat2))
    y = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) -
         math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(dlon))
    return math.degrees(math.atan2(x, y)) % 360


def bearing_diff(b1, b2):
    d = abs(b1 - b2)
    return min(d, 360 - d)


def in_bbox(lat, lon):
    return ((lat >= BBOX["lat_min"]) & (lat <= BBOX["lat_max"]) &
            (lon >= BBOX["lon_min"]) & (lon <= BBOX["lon_max"]))


# ─── H3 helpers with caching ─────────────────────────────────────
_disk_cache = {}


def disk(h, k):
    key = (h, k)
    s = _disk_cache.get(key)
    if s is None:
        s = frozenset(h3i.grid_disk(h, k))
        if len(_disk_cache) > 2_000_000:
            _disk_cache.clear()
        _disk_cache[key] = s
    return s


def dilate(path, k=K_SIM):
    out = set()
    for h in path:
        out.update(disk(h, k))
    return out


def path_similarity(rem_a, rem_b, dil_b, k=K_SIM):
    """min(coverage of A by B, coverage of B by A), as in nypool2.18.path_similarity.

    rem_a, rem_b: remaining hex paths; dil_b: dilate(rem_b, k) (cached per waiting ride).
    """
    if not rem_a or not rem_b:
        return 0.0
    cov_a = sum(1 for h in rem_a if h in dil_b) / len(rem_a)
    set_a = set(rem_a)
    cov_b = sum(1 for h in rem_b if not set_a.isdisjoint(disk(h, k))) / len(rem_b)
    return min(cov_a, cov_b)


# ─── Detour evaluation from a 4x4 distance matrix ────────────────
# point order: 0 = A current position, 1 = B pickup, 2 = A drop, 3 = B drop
def detour_both_orders(D):
    """Return dict with both stop orders evaluated. D is a 4x4 array (metres)."""
    dA, dB = D[0, 2], D[1, 3]
    abab = D[0, 1] + D[1, 2] + D[2, 3]          # A_curr -> B_pick -> A_drop -> B_drop
    abba = D[0, 1] + D[1, 3] + D[3, 2]          # A_curr -> B_pick -> B_drop -> A_drop
    with np.errstate(divide="ignore", invalid="ignore"):
        abab_detA = (D[0, 1] + D[1, 2] - dA) / dA * 100
        abab_detB = (D[1, 2] + D[2, 3] - dB) / dB * 100
        abba_detA = (abba - dA) / dA * 100
        abba_detB = np.zeros_like(np.asarray(dB, dtype=float))  # B rides pickup -> drop directly
    return dict(directA=dA, directB=dB, abab=abab, abba=abba,
                abab_detA=abab_detA, abab_detB=abab_detB, abba_detA=abba_detA, abba_detB=abba_detB)


def score(cand, rule="both"):
    """Feasibility, stop order and distance saved for each candidate row of candidates_osrm.parquet.

    rule="asis": the notebook's check (take the shorter order, then test its detours).
    rule="both": a pair is feasible if either order passes; the shorter feasible order is used.
    Adds columns to `cand` in place (no copy, to keep a full day within laptop RAM) and returns it.
    """
    if rule == "asis":
        feas = cand.asis_ok.to_numpy()
        abab = cand.asis_abab.to_numpy()
    elif rule == "both":
        ok1, ok2 = cand.abab_ok.to_numpy(), cand.abba_ok.to_numpy()
        feas = ok1 | ok2
        abab = ok1 & (~ok2 | (cand.abab_dist.to_numpy() < cand.abba_dist.to_numpy()))
    else:
        raise ValueError(rule)
    path = np.where(abab, cand.abab_dist, cand.abba_dist).astype(np.float32)
    cand["feasible"] = feas
    cand["is_abab"] = abab
    cand["path_m"] = path
    cand["detA"] = np.where(abab, cand.abab_detA, cand.abba_detA).astype(np.float32)
    cand["detB"] = np.where(abab, cand.abab_detB, 0.0).astype(np.float32)
    cand["vkt_saved_m"] = (cand.d02.to_numpy() + cand.d13.to_numpy() - path).astype(np.float32)
    return cand


def as_pairs(df, method):
    """Chosen pairs ready to write: adds the stop-order label and the method name."""
    return df.assign(order=np.where(df.is_abab, "ABAB", "ABBA"), method=method)


# columns of candidates_osrm.parquet that greedy.py / solve_milp.py need
SCORE_COLS = ["try_id", "t", "a", "b", "sim", "d01", "d02", "d13", "abab_dist", "abba_dist",
              "abab_detA", "abab_detB", "abba_detA", "abab_ok", "abba_ok", "asis_ok", "asis_abab"]


# ─── OSRM client ─────────────────────────────────────────────────
_session = None


def _sess():
    global _session
    if _session is None:
        _session = requests.Session()
    return _session


def osrm_table(points, timeout=30):
    """points: list of (lat, lon). Returns NxN distance matrix in metres (np.nan where unroutable)."""
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    for attempt in range(3):
        try:
            r = _sess().get(f"{OSRM_URL}/table/v1/driving/{coords}?annotations=distance", timeout=timeout).json()
            if r.get("code") == "Ok":
                return np.array([[np.nan if v is None else v for v in row] for row in r["distances"]], dtype=float)
            return None
        except requests.RequestException:
            if attempt == 2:
                raise
    return None


def osrm_route_legs(points, timeout=30):
    """Leg distances of a route through the given waypoints (the notebook's method)."""
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    r = _sess().get(f"{OSRM_URL}/route/v1/driving/{coords}?overview=false", timeout=timeout).json()
    if r.get("code") == "Ok":
        return [leg["distance"] for leg in r["routes"][0]["legs"]]
    return None
