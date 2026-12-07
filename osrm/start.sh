#!/usr/bin/env bash
# Start the Bangalore OSRM server (CH, OSRM v26.10 from the osrm-bindings wheel) in the background.
# Builds the routing files from blr.osm.pbf if they are missing (or with REBUILD=1, e.g. after an OSRM upgrade).
#   PORT=5055 THREADS=32 osrm/start.sh
#   MAP_DIR=<folder with blr.osm.pbf> PY=<python with osrm-bindings> osrm/start.sh   (defaults: osrm/ and .venv/)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HERE/../.venv/bin/python}"
MAP_DIR="${MAP_DIR:-$HERE}"
OSRM_DIR=$("$PY" -c "import osrm, os; print(os.path.dirname(osrm.__file__))")
BIN="$OSRM_DIR/bin"; PORT="${PORT:-5055}"; THREADS="${THREADS:-32}"
URL="http://127.0.0.1:$PORT/route/v1/driving/77.59,12.97;77.62,12.93?overview=false"
cd "$MAP_DIR"
[ -f blr.osm.pbf ] || [ -f blr.osrm.hsgr ] || { echo "no blr.osm.pbf in $MAP_DIR - run osrm/get_map.sh first"; exit 1; }

if curl -sf -m 2 "$URL" >/dev/null; then echo "something already answers on port $PORT - pick another PORT"; exit 1; fi
if [ ! -f blr.osrm.hsgr ] || [ "${REBUILD:-0}" = 1 ]; then
  echo "building routing files from blr.osm.pbf ..."
  "$BIN/osrm-extract" -t "$THREADS" -p "$OSRM_DIR/share/profiles/car.lua" blr.osm.pbf > build.log 2>&1
  "$BIN/osrm-contract" -t "$THREADS" blr.osrm >> build.log 2>&1
fi

# WARNING level: INFO would log every request (~2 GB of log per day of data)
nohup "$BIN/osrm-routed" --algorithm ch --max-table-size 2000 -i 127.0.0.1 -p "$PORT" -t "$THREADS" \
  --verbosity WARNING blr.osrm > routed.log 2>&1 &
echo $! > routed.pid
for _ in $(seq 90); do
  if curl -sf -m 2 "$URL" >/dev/null; then
    echo "OSRM ready on port $PORT (pid $(cat routed.pid)). Now run:"
    echo "  export OSRM_URL=http://127.0.0.1:$PORT"
    exit 0
  fi
  if ! kill -0 "$(cat routed.pid)" 2>/dev/null; then
    echo "osrm-routed exited - see $MAP_DIR/routed.log (if it reports a version/fingerprint error: REBUILD=1 osrm/start.sh)"
    exit 1
  fi
  sleep 2
done
echo "OSRM did not answer within 3 min - see $MAP_DIR/routed.log"; exit 1
