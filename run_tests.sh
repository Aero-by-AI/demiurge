#!/bin/bash
# All the tests that need no model and no card: compiles every program and runs them on tiny models with drawn weights.
# bash run_tests.sh [FOLDER]     FOLDER: what it makes (build/tests). Exit 1 when something fails. Needs g++ 12 or later and python3 with numpy.
# JOBS: how many at a time (6). AVX512=0: as on a processor without it (by itself where the processor has no AVX-512 with VNNI).
cd "$(dirname "$0")" || exit 2
R=${1:-build/tests}; mkdir -p "$R" || exit 2; R=$(cd "$R" && pwd); B=$R/bin; O=$R/out; T=$R/tiny; P=$R/scratch; C=$R/circuits; rm -rf "$B" "$O" "$P" "$C"; mkdir -p "$B" "$O" "$P" "$C"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; JOBS=${JOBS:-6}
F="-std=c++20 -O2 -ffp-contract=off -DDQ_FAST_MATVEC -fopenmp -mavx2 -mfma -mf16c"
[ "${AVX512:-1}" = 1 ] && grep -q avx512_vnni /proc/cpuinfo && F="$F -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni"
turn() { while [ $(jobs -rp | wc -l) -ge $JOBS ]; do wait -n; done; }
[ -e $T/no_ple.tokens.txt ] || python3 direct_query/tools/make_tiny.py $T > $O/tiny 2>&1 </dev/null || { tail -2 $O/tiny; echo "no tiny models: numpy is needed (pip install numpy)"; exit 1; }

echo "compiling: $F"
build() { turn; ( g++ $F "$2" "${@:3}" -o $B/$1 > $O/$1.build 2>&1; echo "$? $2" >> $O/built ) & }
# These need the card, or the sources of gufo.
for f in {direct_query,answer_trace,synthetic_debugger,pulse_language}/tools/*.cpp pulse_language/chat/*.cpp {direct_query,answer_trace,synthetic_debugger,pulse_language}/tests/*.cpp pulse_language/tests/signals/*.cpp; do
	case $f in */test_bind.cpp|*/test_ops.cpp|*/test_step.cpp|*/dq_inspect.cpp|*/test_device.cpp|*/test_fast_device.cpp|*/fake_plugin.cpp) continue;; esac
	n=$(basename $f .cpp); case $n in test_fast_rows) build $n $f -DQ4_GPU_EMU;; dq_crew) build $n $f -ldl;; *) build $n $f;; esac
done
build fake_plugin.so direct_query/tests/fake_plugin.cpp -shared -fPIC; wait
echo "compiled $(grep -c '^0 ' $O/built) of $(wc -l < $O/built)"; for f in $(grep -v '^0 ' $O/built | cut -d' ' -f2); do echo "-- $f"; grep -m2 error: $O/$(basename $f .cpp).build | cut -c1-220; done

one() { n=$1; shift; turn; ( s=$(date +%s); timeout ${LIMIT:-300} "$@" > $O/$n.txt 2>&1 </dev/null; echo "$? $n $(( $(date +%s) - s ))s" >> $O/tests ) & }
file() { ls $T/$1*.gguf | head -1; }
one wide $B/test_wide; one fast_rows $B/test_fast_rows; one device_rows $B/test_device_rows; one inject $B/test_inject; one transposed $B/test_transposed; one rounding $B/test_block --rounding
one crew python3 direct_query/tests/test_crew.py $B/dq_crew $B/fake_plugin.so; one server python3 agents/tests/test_server.py; one memories python3 demiurge_kit/tests/test_memories.py
one language python3 pulse_language/tests/test_language.py $C; one signals python3 pulse_language/tests/signals/test_signals.py; one signal_rules $B/test_rules
for m in fused3 split_ties allq8 no_ple; do k=$T/$m.tokens.txt; f=$(file $m); timeout 60 python3 pulse_language/tests/signals/test_signals.py $f > $P/$m.circuit </dev/null
	for s in float32 decode; do d=$P/$m.$s; mkdir -p $d/reading $d/split $d/sockets
		one block.$m.$s $B/test_block $f $k $s; one parallel.$m.$s $B/test_parallel $f $k $s; one reading.$m.$s $B/test_reading $f $k $d/reading $s; one split.$m.$s $B/test_split $f $k $s $d/split; one sockets.$m.$s $B/test_sockets $f $k $s $d/sockets
		one tape.$m.$s $B/test_tape $f $k $s 24 5; one knock.$m.$s $B/test_knock $f $k $s 24; one frozen.$m.$s $B/test_frozen $f $k $s 24
		one engine.$m.$s $B/test_engine $f $k $s; one live.$m.$s $B/test_live $f $k $s; one engine_rules.$m.$s $B/test_engine_rules $f $k $s $P/$m.circuit
	done; done; wait
one proof $B/test_proof demiurge_kit/circuits/*.circuit $(ls $C/*.circuit 2>/dev/null)
for t in add fire inject plugs route; do one chat_$t python3 direct_query/tests/test_chat_$t.py $B/dq_chat $T; done
for t in chat memory whole_way rules_run; do one $t python3 pulse_language/tests/test_$t.py $B $T; done; one weights python3 pulse_language/tests/test_weights.py run $B $T
for t in trace out path; do one $t python3 answer_trace/tests/test_$t.py $B $T; done; one mcp python3 answer_trace/mcp/test_server.py $B $T; one debug python3 synthetic_debugger/tests/test_debug.py $B $T; wait

echo "passed $(grep -c '^0 ' $O/tests) of $(wc -l < $O/tests)"
for n in $(grep -v '^0 ' $O/tests | cut -d' ' -f2); do echo "-- $(grep " $n " $O/tests)"; grep -m3 -E 'FAIL|rror|DIFF|usage' $O/$n.txt | cut -c1-220 || tail -2 $O/$n.txt | cut -c1-220; done
! grep -qv '^0 ' $O/built $O/tests -h
