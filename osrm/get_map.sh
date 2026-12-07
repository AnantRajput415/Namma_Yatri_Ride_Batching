#!/usr/bin/env bash
# Download the OpenStreetMap extract of South India (Geofabrik) and clip it to the Bangalore box -> osrm/blr.osm.pbf.
# Needs curl and osmium-tool (Ubuntu: sudo apt install osmium-tool).
#   osrm/get_map.sh                       latest map
#   SNAPSHOT=YYMMDD osrm/get_map.sh       a dated Geofabrik snapshot, while Geofabrik still serves it
set -euo pipefail
cd "$(dirname "$0")"
SRC="southern-zone-${SNAPSHOT:-latest}.osm.pbf"
[ -f "$SRC" ] || curl -fL -o "$SRC" "https://download.geofabrik.de/asia/india/$SRC"
osmium extract -b 77.25,12.55,78.05,13.60 "$SRC" -o blr.osm.pbf --overwrite
echo "wrote osrm/blr.osm.pbf ($(du -h blr.osm.pbf | cut -f1)); osrm/start.sh builds the routing files from it"
