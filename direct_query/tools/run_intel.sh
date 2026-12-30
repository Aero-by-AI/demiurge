#!/bin/bash
# The Demiurge on an Intel computer with little memory. run_intel.sh MODEL.gguf TOKENS.txt [dq_predict options]   (as root, for the read-ahead)
# Compile dq_predict with -mavxvnni into direct_query/b_vnni first, or say its folder: BUILD=folder, inside direct_query.
# One thread per strong core (THREADS, 6 here), no long spinning, and a read-ahead of 128 KB while it runs: with the
# 8 MB of WSL every miss pushes out what the next word needs. The value found is put back at the end.
P="$(dirname "$0")/../${BUILD:-b_vnni}/dq_predict"; [ -x "$P" ] || { echo "there is no $P: see the first lines of this file"; exit 1; }
Q=/sys/dev/block/$(stat -c '%Hd:%Ld' "$1")/queue/read_ahead_kb; old=$(cat $Q) || exit 1
trap 'echo $old > $Q' EXIT; trap 'exit 130' INT TERM; echo ${AHEAD:-128} > $Q
export OMP_NUM_THREADS=${THREADS:-6} GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-2000}
"$P" "$@" --stream-from "${STREAM:-1}" </dev/null
