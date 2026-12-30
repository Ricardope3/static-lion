#!/bin/bash
# run.sh : the small network of the film, from nothing to every number in it. Needs node, ffmpeg, python3 with numpy. About three minutes.
H=$(cd "$(dirname "$0")" && pwd); W=${1:-$(mktemp -d)}; P=${PYTHON:-python3}; mkdir -p "$W"
[ -d "$H/node_modules" ] || (cd "$H" && npm install) || exit 1
[ -s "$W/lion.png" ] || node "$H/things.js" "$W" || exit 1
for f in net five again open; do $P "$H/$f.py" "$W" || exit 1; done
echo "results: $H/*.json"
