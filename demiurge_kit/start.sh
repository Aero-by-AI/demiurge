#!/bin/sh
# Opens the panel of the Demiurge: http://127.0.0.1:8210
cd "$(dirname "$0")" && exec python3 -B -u panel/server.py "${1:-8210}"
