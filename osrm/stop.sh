#!/usr/bin/env bash
# Stop the OSRM server started by osrm/start.sh (pass the same MAP_DIR if you set one there).
set -euo pipefail
cd "${MAP_DIR:-$(dirname "$0")}"
[ -f routed.pid ] && kill "$(cat routed.pid)" 2>/dev/null && echo "stopped OSRM (pid $(cat routed.pid))" || echo "OSRM not running"
rm -f routed.pid
