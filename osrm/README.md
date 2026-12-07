# OSRM: the Bangalore road network

The pipeline asks an OSRM server for driving distances: one 4×4 distance table per candidate pair. The map and the
routing files are not in the repository (about 50 MB + 370 MB). Build them here:

```bash
osrm/get_map.sh                        # Geofabrik "India: Southern Zone", clipped to Bangalore -> osrm/blr.osm.pbf
PORT=5055 THREADS=32 osrm/start.sh     # the first start builds blr.osrm.* (~2 min), then serves on the port
export OSRM_URL=http://127.0.0.1:5055
osrm/stop.sh                           # when finished
```

* **Area:** longitude 77.25–78.05, latitude 12.55–13.60 (`osmium extract -b 77.25,12.55,78.05,13.60`).
* **OSRM:** v26.10 from the `osrm-bindings` wheel (installed by `../setup.sh`; no root or Docker). Car profile,
  contraction hierarchies, `--max-table-size 2000`, log level WARNING.
* **Map version:** the reported results used the Geofabrik snapshot of 27 March 2026, which Geofabrik no longer
  serves. A newer map gives slightly different detours. As a measure of sensitivity, OSRM v5.26 and v26.10 on the same
  map agreed on 98.2% of detour decisions.
* **Files elsewhere:** `MAP_DIR=<folder>` makes `start.sh` and `stop.sh` use map files kept outside this folder, and
  `PY=<python>` picks a Python that has `osrm-bindings`.

Map data © OpenStreetMap contributors, available under the Open Database License (ODbL).
