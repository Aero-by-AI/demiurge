#!/bin/bash
# The engine for a computer with a card, compiled for this processor and with the libraries of this system: engine/linux-card.
# bash build_card.sh                     NVIDIA: nothing else is needed, the driver compiles the products when the engine opens.
# HIP_ARCH=gfx1151 bash build_card.sh    AMD: also the module of the card, with hipcc of ROCm (HIPCXX: another one). HIP_ARCH: the one of your card (rocminfo says it).
# CXX=: only the module.  OUT: another folder.
set -e; cd "$(dirname "$0")"; S=$(cd .. && pwd); O=${OUT:-$PWD/engine/linux-card}; mkdir -p "$O"
if [ -n "${CXX-g++}" ]; then
	${CXX:-g++} -std=c++20 -O3 -ffp-contract=off -DDQ_FAST_MATVEC -fopenmp -march=native -Wall -Wno-unused-function -Wno-unknown-pragmas "$S/pulse_language/chat/dq_chat.cpp" -o "$O/demiurge.new" -ldl
	mv "$O/demiurge.new" "$O/demiurge"; echo "$O/demiurge"
fi
if [ -n "$HIP_ARCH" ]; then
	${HIPCXX:-hipcc} -x hip -std=c++17 -O2 -fPIC -shared -ffp-contract=off --offload-arch="$HIP_ARCH" $HIPFLAGS "$S/direct_query/src/CardHip.hip" -o "$O/libdemi_hip.so"; echo "$O/libdemi_hip.so"
fi
