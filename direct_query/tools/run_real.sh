#!/bin/sh
# A3 to A5 on the real model: headers and a few MB of rows. No token is run.
# Never run so far. Check that the machine is free first.
# usage: run_real.sh /path/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
set -eu
cd "$(dirname "$0")/.."
MODEL=$1
PY=${PY:-python3}
echo "== ours x original engine text"
timeout 600 build_linux/test_bind "$MODEL" 8 </dev/null
echo "== ours x gguf package"
timeout 900 "$PY" tools/compare_gguf.py "$MODEL" build_linux/dq_inspect build_linux/real </dev/null
