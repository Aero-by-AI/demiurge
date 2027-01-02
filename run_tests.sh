#!/bin/bash
# All the tests that need no model and no card: compiles every program and runs them on tiny models with drawn weights.
# bash run_tests.sh [FOLDER]     FOLDER: what it makes (build/tests). Exit 1 when something fails. Needs g++ 12 or later and python3 with numpy.
# KFILES: a folder made by direct_query/tests/make_k.py (it needs the library of ggml): also the products in 4, 5 and 6 bits. CARD=1: also the card of this machine; with an AMD one, libdemi_hip.so has to be in FOLDER/bin (demiurge_kit/build_card.sh).
# JOBS: how many at a time (6). AVX512=0: as on a processor without it (by itself where the processor has no AVX-512 with VNNI).
cd "$(dirname "$0")" || exit 2
R=${1:-build/tests}; mkdir -p "$R" || exit 2; R=$(cd "$R" && pwd); B=$R/bin; O=$R/out; T=$R/tiny; P=$R/scratch; C=$R/circuits; [ -e "$B/libdemi_hip.so" ] && mv "$B/libdemi_hip.so" "$R/"; rm -rf "$B" "$O" "$P" "$C"; mkdir -p "$B" "$O" "$P" "$C"; [ -e "$R/libdemi_hip.so" ] && mv "$R/libdemi_hip.so" "$B/"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; JOBS=${JOBS:-6}
F="-std=c++20 -O2 -ffp-contract=off -DDQ_FAST_MATVEC -fopenmp -mavx2 -mfma -mf16c"
[ "${AVX512:-1}" = 1 ] && grep -q avx512_vnni /proc/cpuinfo && F="$F -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni"
turn() { while [ $(jobs -rp | wc -l) -ge $JOBS ]; do wait -n; done; }
[ -e $T/no_ple.tokens.txt ] || python3 direct_query/tools/make_tiny.py $T > $O/tiny 2>&1 </dev/null || { tail -2 $O/tiny; echo "no tiny models: numpy is needed (pip install numpy)"; exit 1; }

echo "compiling: $F"
build() { turn; ( g++ $F "$2" "${@:3}" -o $B/$1 -ldl > $O/$1.build 2>&1; echo "$? $2" >> $O/built ) & }
# The first four need the sources of gufo.
for f in {direct_query,answer_trace,synthetic_debugger,pulse_language}/tools/*.cpp pulse_language/chat/*.cpp {direct_query,answer_trace,synthetic_debugger,pulse_language}/tests/*.cpp pulse_language/tests/signals/*.cpp; do
	case $f in */test_bind.cpp|*/test_ops.cpp|*/test_step.cpp|*/dq_inspect.cpp|*/fake_plugin.cpp|pulse_language/tests/test_engine.cpp) continue;; esac
	build $(basename $f .cpp) $f
done
build fake_plugin.so direct_query/tests/fake_plugin.cpp -shared -fPIC
build test_block_alloc direct_query/tests/test_block.cpp -include direct_query/tests/fail_alloc.h
# A tiny model seldom has the 19 different draws that a proof needs: these two run the 5 that their tests ask for.
build pulse_run5 pulse_language/tools/pulse_run.cpp -DPULSE_LEAST_DRAWS=5; build test_engine pulse_language/tests/test_engine.cpp -DPULSE_LEAST_DRAWS=5; wait
echo "compiled $(grep -c '^0 ' $O/built) of $(wc -l < $O/built)"; for f in $(grep -v '^0 ' $O/built | cut -d' ' -f2); do echo "-- $f"; grep -m2 error: $O/$(basename $f .cpp).build | cut -c1-220; done

one() { n=$1; shift; turn; ( s=$(date +%s); timeout ${LIMIT:-300} "$@" > $O/$n.txt 2>&1 </dev/null; echo "$? $n $(( $(date +%s) - s ))s" >> $O/tests ) & }
file() { ls $T/$1*.gguf | head -1; }
control() { n=$1; shift; one $n bash -c '"$@"; [ $? = 1 ]' _ "$@"; }; words() { tr -s ' \n\t,' '\n' < $1 | sort -n | tail -1; }  # control: a planted error, that has to show.
one wide $B/test_wide; one inject $B/test_inject; one transposed $B/test_transposed; one rounding $B/test_block --rounding
one crew python3 direct_query/tests/test_crew.py $B/dq_crew $B/fake_plugin.so; one server python3 agents/tests/test_server.py; one memories python3 demiurge_kit/tests/test_memories.py
one language python3 pulse_language/tests/test_language.py $C; one signals python3 pulse_language/tests/signals/test_signals.py; one signal_rules $B/test_rules; one judged $B/test_judged $P/judged
for m in fused3 split_ties allq8 no_ple; do k=$T/$m.tokens.txt; f=$(file $m); timeout 60 python3 pulse_language/tests/signals/test_signals.py $f > $P/$m.circuit </dev/null
	for s in float32 decode; do d=$P/$m.$s; mkdir -p $d/reading $d/split $d/sockets
		one block.$m.$s $B/test_block $f $k $s; one parallel.$m.$s $B/test_parallel $f $k $s; one reading.$m.$s $B/test_reading $f $k $d/reading $s; one split.$m.$s $B/test_split $f $k $s $d/split; one sockets.$m.$s $B/test_sockets $f $k $s $d/sockets
		one tape.$m.$s $B/test_tape $f $k $s 24 5; one knock.$m.$s $B/test_knock $f $k $s 24; one frozen.$m.$s $B/test_frozen $f $k $s 24
		one engine.$m.$s $B/test_engine $f $k $s; one live.$m.$s $B/test_live $f $k $s; one engine_rules.$m.$s $B/test_engine_rules $f $k $s $P/$m.circuit
	done; done; wait
# The question with its memory refused on purpose: room for some experts, for one, for none, and the memory that comes back after some or none. Refused and, in the last two, given again afterwards.
little() { one "little_memory_${1// /_}" bash -c "set -o pipefail; env ALLOC_GOOD=$1 \"\$@\" | grep -E '$2'" _ $B/test_block_alloc $(file allq8) $T/allq8.tokens.txt decode; }
for a in 20 3 0; do little $a "refused [1-9]"; done; for a in 20 0; do little "$a ALLOC_BAD=5" "asked [0-9]{3,}, refused 5$"; done; wait
one attention $B/test_attention; control attention_error $B/test_attention 1; one card_choice $B/test_card_choice; control card_choice_error $B/test_card_choice 1
one resources $B/test_resources; control resources_error $B/test_resources 1; one card_store $B/test_card_store 0; one card_store_fails $B/test_card_store 13
for m in rules card part memory slow fail; do one homes_$m $B/test_homes $m; done; control homes_error $B/test_homes card 1
for m in fused3 split_ties allq8 no_ple; do f=$(file $m); k=$T/$m.tokens.txt; one leftovers.$m $B/test_leftovers $f; one modes.$m python3 direct_query/tests/test_modes.py $B/dq_chat $f $k; done
for m in no_ple; do one mark.$m env VOCAB=$(words $T/$m.tokens.txt) python3 direct_query/tests/test_mark.py $B/dq_chat $(file $m) $P/mark.$m; done
for p in 1,2 3,4 5,6,7,8 9,10,11,12; do mkdir -p $P/learned.$p; one learned.$p env VOCAB=$(words $T/allq8.tokens.txt) python3 direct_query/tests/run_learned.py $p $B/dq_chat $(file allq8) $P/learned.$p $(file no_ple); done
one close env VOCAB=$(words $T/allq8.tokens.txt) python3 demiurge_kit/tests/test_close.py $B/dq_chat $(file allq8) $P/close
for t in calculator math_answer tokenizer; do one $t python3 demiurge_kit/tests/test_$t.py; done
if [ -n "$KFILES" ]; then k=$KFILES/mixk; one k $B/test_k $KFILES/k.bin; one modes.mixk python3 direct_query/tests/test_modes.py $B/dq_chat $k.gguf $k.tokens.txt; one leftovers.mixk $B/test_leftovers $k.gguf
	for s in float32 decode; do one block.mixk.$s $B/test_block $k.gguf $k.tokens.txt $s; done; one mark.mixk env VOCAB=$(words $k.tokens.txt) python3 direct_query/tests/test_mark.py $B/dq_chat $k.gguf $P/mark.mixk; fi
if [ "${CARD:-0}" = 1 ]; then wait; one card_output $B/test_card_output; wait; one card_linear $B/test_card_linear bits; wait; control card_linear_error $B/test_card_linear bits bad; wait; one card_homes $B/test_homes card 0 1500 real; wait
	if [ "$CARD_BACKEND" = hip ]; then one card_rows env DEMI_ROWS_OLD=0 $B/test_card_rows; wait; one card_rows_old env DEMI_ROWS_OLD=1 $B/test_card_rows; wait; control card_rows_error env DEMI_ROWS_OLD=0 $B/test_card_rows bad; wait; fi
	one card_modes python3 direct_query/tests/test_modes.py $B/dq_chat $(file allq8) $T/allq8.tokens.txt card; wait; fi
one proof $B/test_proof demiurge_kit/circuits/*.circuit $(ls $C/*.circuit 2>/dev/null)
for t in add fire inject plugs route; do one chat_$t python3 direct_query/tests/test_chat_$t.py $B/dq_chat $T; done
for t in chat memory whole_way rules_run; do one $t python3 pulse_language/tests/test_$t.py $B $T; done; one weights python3 pulse_language/tests/test_weights.py run $B $T
for t in trace out path; do one $t python3 answer_trace/tests/test_$t.py $B $T; done; one mcp python3 answer_trace/mcp/test_server.py $B $T; one debug python3 synthetic_debugger/tests/test_debug.py $B $T; wait

echo "passed $(grep -c '^0 ' $O/tests) of $(wc -l < $O/tests)"
for n in $(grep -v '^0 ' $O/tests | cut -d' ' -f2); do echo "-- $(grep " $n " $O/tests)"; grep -m3 -E 'FAIL|rror|DIFF|usage' $O/$n.txt | cut -c1-220 || tail -2 $O/$n.txt | cut -c1-220; done
! grep -qv '^0 ' $O/built $O/tests -h
