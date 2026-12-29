#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TMPDIR="$PWD"
timeout -k 10s 120s "${CXX:-g++}" -std=c++20 -O3 -ffp-contract=off \
	-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma -mf16c -fopenmp \
	-x c++ tests/Bench.h -o bench
OMP_NUM_THREADS=32 timeout -k 10s 1200s ./bench --bench
