#!/bin/sh
# Builds the oracle and our programs with g++ into build_linux/. CPU only.
set -eu
cd "$(dirname "$0")/.."
CXX=${CXX:-g++}
PY=${PY:-python3}
FLAGS="-std=c++20 -O2 -ffp-contract=off -mf16c"
OUT=${OUT:-build_linux}
M=gufo_ref/src/families/qwen/qwen4exp_model
G=oracle/gen/src/families/qwen/qwen4exp_model
mkdir -p "$OUT/oracle"
"$PY" oracle/make_oracle.py </dev/null
for f in "$G/reference.cpp" "$G/config.cpp" "$M/cpu_ops.cpp" "$M/ngram.cpp" "$M/rope_scaling.cpp" "$M/weights.cpp" \
  gufo_ref/src/runtime/quant/ggml_dequant.cpp gufo_ref/src/formats/gguf/cpp/gguf_reader.cpp \
  oracle/oracle_platform.cpp oracle/oracle_api.cpp; do
  "$CXX" $FLAGS -w -c -Ioracle/gen -Igufo_ref -Ioracle/stubs -Ioracle "$f" -o "$OUT/oracle/$(basename "$f" .cpp).o"
done
# Our programs: same floating-point rules, plus the fast products (FastMatVec.h).
FAST="-DDQ_FAST_MATVEC -fopenmp -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma"
for t in tests/test_ops tests/test_bind tests/test_step tools/dq_inspect; do
  "$CXX" $FLAGS $FAST -Wall -Ioracle "$t.cpp" "$OUT"/oracle/*.o -pthread -o "$OUT/$(basename "$t")"
done
for t in tools/dq_ask tools/dq_compare tools/dq_memory tests/test_overlay; do
  "$CXX" $FLAGS $FAST -Wall "$t.cpp" -o "$OUT/$(basename "$t")"
done
echo "built in $OUT"
