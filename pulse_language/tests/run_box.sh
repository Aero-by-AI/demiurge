#!/bin/bash
# On a Linux with g++: builds and tests Pulse on the tiny models (made here if missing: python3 with numpy). CPU only, no real model.
# run_box.sh [mutants [NAME]]     exit 1 when a test fails
cd "$(dirname "$0")/.." || exit 2
HERE=$PWD; B=$PWD/build; T=$PWD/../direct_query/build/tiny; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
F="-std=c++20 -O2 -ffp-contract=off -mf16c -DDQ_FAST_MATVEC -fopenmp -mavx2 -mfma -mavxvnni -Wall"
file() { ls $T/$1*.gguf | head -1; }
[ -e $T/fused3.tokens.txt ] || python3 ../direct_query/tools/make_tiny.py $T < /dev/null || exit 2
turn() { while [ $(jobs -rp | wc -l) -ge 6 ]; do wait -n; done; }

if [ "$1" = mutants ]; then
	# name|file|what is there|what goes in its place. Each one has to be seen by some test.
	cat > $B/mutants.txt <<'M'
bar|src/Pulse.h|std::fabs(verdict.together) > bar|std::fabs(verdict.together) >= 0
dose|src/Pulse.h|std::fabs(verdict.doses\[0\]) > bar|std::fabs(verdict.doses[0]) >= 0
turn|src/Pulse.h|verdict.together \* verdict.doses\[1\] <= 0|false
stretch|src/Pulse.h|!(stretch <= MAX_STRETCH)|false
equalize|src/Pulse.h|strength < 1 ? -stretches\[i\] : stretches\[i\]|strength < 1 ? -1 : 1
sign|src/Pulse.h|strength < 1 ? -stretches\[i\] : stretches\[i\]|strength < 1 ? stretches[i] : stretches[i]
rest|src/Pulse.h|std::vector<Action> all = rest;|std::vector<Action> all;
rest_draw|src/Pulse.h|std::vector<Action> actions = rest;|std::vector<Action> actions;
absent|src/Pulse.h|if (needAll \&\& acting.actions.size() < proof.actions.size())|if (false)
share|src/Pulse.h|std::ceil(MIN_SHARE \* count)|std::floor(MIN_SHARE * count)
sides|src/Pulse.h|report.held = std::max(up, down);|report.held = up + down;
dispute|src/Pulse.h|if (!circuit.between.empty() \&\& std::find|if (false \&\& std::find
kept|src/Pulse.h|all = all \&\& now.changedAt < 0;|;
kept_on|src/Pulse.h|ReadKept(engine, circuit, ListActions(circuit)|ReadKept(engine, circuit, {}
two_words|src/Pulse.h|OpenText(engine, question, circuit.between, open|OpenText(engine, question, {}, open
one_text|src/Pulse.h|if (!proof.questions.empty() \&\& proof.questions.size() < MIN_QUESTIONS)|if (false)
proven|src/Pulse.h|circuit.proven = all;|circuit.proven = true;
turn_off|src/Pulse.h|TurnOff(engine);|;
size_one|src/Pulse.h|value = (float)(value / std::sqrt(size));|;
bits|src/Pulse.h|(uint32_t)digit;|(uint32_t)digit ^ 1;
loose|src/Pulse.h|if (!circuit.loose.empty())|if (false)
chance|src/Pulse.h|report.needed / (proof.draws + 1)|report.needed / proof.draws
repeat|src/Pulse.h|return IsSameGroup(drawn, other);|return false \&\& IsSameGroup(drawn, other);
energy|src/Pulse.h|std::sqrt(energy) / push|energy / push
read|src/Pulse.h|words >> action.strength;|words >> action.strength, action.strength *= 0.5f;
eject|src/PulseDemiurge.h|changed.matrix) = changed.original;|changed.matrix) = *GetMatrix(live.model->layers[changed.layer], changed.matrix);
side|src/PulseDemiurge.h|strength = -strength;|;
one_matrix|src/PulseDemiurge.h|d.matrix == MATRIX_ALL .. d.matrix == matrix|d.matrix == matrix
which|src/PulseDemiurge.h|changed.layer == d.layer \&\& changed.matrix == matrix|changed.matrix == matrix
unplug|src/PulseDemiurge.h|live.sockets.plugs.clear();|;
width|src/PulseDemiurge.h|d.read.size() != d.rank \* w->cols|false
always|src/PulseDemiurge.h|std::vector<Action> all = text.always;|std::vector<Action> all;
drawn_in|src/PulseDemiurge.h|std::none_of(text.always.begin(), text.always.end(), .*$|true)
refuse|src/PulseDemiurge.h|!circuit.proven \&\& !trial|false
position|src/PulseDemiurge.h|plug.from = from;|plug.from = 0;
scale|src/PulseDemiurge.h|plug.scale = action.strength;|plug.scale = 0;
index|src/PulseDemiurge.h|plug.index = action.piece.index;|plug.index = 0;
strength|src/PulseDemiurge.h|1 - (double)action.strength|(double)action.strength
runner|src/PulseDemiurge.h|i != text.answer \&\& logits|logits
in_use|src/PulseDemiurge.h|return action.piece == GetPiece(candidate); }))|return false; }))
stop|src/PulseDemiurge.h|token != stop|true
answer_on|src/PulseDemiurge.h|AddPlugs(actions, text.before.position, text|AddPlugs(actions, text.before.position + 1, text
between|src/PulseDemiurge.h|text.answer : (uint32_t)between\[0\]|text.answer : (uint32_t)between[1]
missing|src/PulseDemiurge.h|return draw.missing == 0;|return true;
rules_kept|tools/pulse_run.cpp|return now.changedAt < 0;|return true;
rules_proof|tools/pulse_run.cpp|(alone.proofs.empty() .. alone.proven)|true
rules_deciding|tools/pulse_run.cpp|1, \&ruled.circuit, run|1, nullptr, run
rules_out|tools/pulse_run.cpp|!Pulse::EjectRuled(engine.live, rules, circuit.name)|false
rules_after|tools/pulse_run.cpp|	Pulse::EjectRuled(engine.live, rules, ruled.circuit.name);|	;
rules_stop|compiler/pulse_front.py| or c.get('rules')|
chat_base|src/PulseChat.h|chat.sockets = base;|chat.sockets = Sockets{};
chat_always|src/PulseChat.h|chat.sockets.plugs.insert(chat.sockets.plugs.end(), .*$|;
chat_last|src/PulseChat.h|config, circuit, last,|config, circuit, last + 1,
chat_skip|src/PulseChat.h|std::fill(work.block.begin(), work.block.end(), 0.0f);|;
chat_push|src/PulseChat.h|AddPushes(rules.signals, layer, work.mixed, work.block);|;
chat_signal|src/PulseChat.h|ReadLayer(rules.signals, layers - 1, leaving);|;
chat_plugs|src/PulseChat.h|SetPlugs(rules);|;
chat_read|src/PulseChat.h|fresh.end() - 1)|fresh.end())
chat_undo|src/PulseChat.h|EjectRuled(chat.live, chat.rules, chat.names.back());|;
chat_out|src/PulseChat.h|EjectRuled(chat.live, chat.rules, each);|;
chat_hear|src/PulseChat.h|for (int32_t word : whole)|for (int32_t word : fresh)
chat_back|src/PulseChat.h|run.sockets = before;|(void)before;
chat_rules|chat/dq_chat.cpp|circuits.rules.all.list.empty() ?|true ?
chat_all|chat/dq_chat.cpp|PlugAnswer(circuits, sockets, (uint32_t)tokens.size() - 1|PlugAnswer(circuits, sockets, (uint32_t)held.size()
M
	try() {
		IFS='|' read -r n f a b <<< "$1"; d=$B/m_$n/pulse_language; mkdir -p $d; cp -r src tests tools compiler chat $d/
		ln -sfn $HERE/../direct_query $B/m_$n/direct_query; ln -sfn $HERE/../answer_trace $B/m_$n/answer_trace; ln -sfn $HERE/../direct_query_fast $B/m_$n/direct_query_fast
		o=$(<$d/$f); sed -i "s~$a~$b~" $d/$f; [ "$o" = "$(<$d/$f)" ] && { echo "NOT PLANTED $n"; return; }
		if [ $f = tools/pulse_run.cpp ] || [ $f = compiler/pulse_front.py ]; then
			mkdir -p $d/b; ln -sfn $B/dq_knock $d/b/dq_knock; ln -sfn $HERE/../../tabs.py $B/tabs.py
			g++ ${F/-O2/-O1} $d/tools/pulse_run.cpp -o $d/b/pulse_run 2> $d/e || { echo "NOT BUILT $n: $(grep -m1 error $d/e)"; return; }
			timeout 100 python3 $d/tests/test_rules_run.py $d/b $T > $d/out 2>&1 < /dev/null && timeout 100 python3 $d/tests/test_whole_way.py $d/b $T > $d/out 2>&1 < /dev/null \
				&& echo "NOT SEEN $n" || echo "seen $n: $(grep -m1 -E 'FAIL|rror' $d/out | cut -c1-80)"
		elif [ $f = src/PulseChat.h ] || [ $f = chat/dq_chat.cpp ]; then
			mkdir -p $d/b; ln -sfn $B/pulse_run $d/b/pulse_run; ln -sfn $HERE/../../tabs.py $B/tabs.py
			g++ ${F/-O2/-O1} $d/chat/dq_chat.cpp -o $d/b/dq_chat 2> $d/e || { echo "NOT BUILT $n: $(grep -m1 error $d/e)"; return; }
			timeout 60 python3 $d/tests/test_chat.py $d/b $T > $d/out 2>&1 < /dev/null && echo "NOT SEEN $n" || echo "seen $n: $(grep -m1 -E 'FAIL|rror' $d/out | cut -c1-80)"
		elif [ $f = src/Pulse.h ]; then
			g++ ${F/-O2/-O1} $d/tests/test_proof.cpp -o $d/t 2> $d/e || { echo "NOT BUILT $n: $(grep -m1 error $d/e)"; return; }
			timeout 30 $d/t $B/circuits/*.circuit > $d/out 2>&1 < /dev/null && echo "NOT SEEN $n" || echo "seen $n: $(grep -m1 FAIL $d/out)"
		else
			g++ ${F/-O2/-O1} $d/tests/test_engine.cpp -o $d/t 2> $d/e || { echo "NOT BUILT $n: $(grep -m1 error $d/e)"; return; }
			g++ ${F/-O2/-O1} $d/tests/test_live.cpp -o $d/l 2> $d/e || { echo "NOT BUILT $n: $(grep -m1 error $d/e)"; return; }
			c=0; for m in fused3 split_ties; do timeout 60 $d/l $(file $m) $T/$m.tokens.txt decode || c=$?; [ $c = 0 ] || break; timeout 60 $d/t $(file $m) $T/$m.tokens.txt decode || c=$?; done > $d/out 2>&1 < /dev/null
			[ $c != 0 ] && echo "seen $n: $(grep -m1 FAIL $d/out || tail -1 $d/out)" || echo "NOT SEEN $n"
		fi; }
	while IFS= read -r line; do [[ $line == "$2"* ]] || continue; turn; try "$line" & done < $B/mutants.txt; wait; rm -rf $B/m_*; exit 0
fi

rm -rf $B; mkdir -p $B/out
python3 tests/test_language.py $B/circuits < /dev/null > $B/out/language 2>&1; echo "$? language" >> $B/out/all
build() { turn; g++ $F $1 -o $B/$2 2> $B/$2.e || echo "FAIL build $2" & }
build tests/test_proof.cpp test_proof; build tests/test_engine.cpp test_engine; build tests/test_live.cpp test_live; build tools/pulse_run.cpp pulse_run; build chat/dq_chat.cpp dq_chat; build ../answer_trace/tools/dq_knock.cpp dq_knock; wait
grep -hE 'error|warning' $B/*.e | sort -u | head -20 | cut -c1-260
one() { n=$1; shift; turn; (timeout 170 "$@" > $B/out/$n 2>&1 < /dev/null; echo "$? $n" >> $B/out/all) & }
one proof $B/test_proof ../demiurge_kit/circuits/*.circuit $(ls $B/circuits/*.circuit 2>/dev/null)
for m in fused3 split_ties allq8 no_ple; do for s in float32 decode; do one engine.$m.$s $B/test_engine $(file $m) $T/$m.tokens.txt $s; one live.$m.$s $B/test_live $(file $m) $T/$m.tokens.txt $s; done; done; wait
# The C++ program of each page in docs/ has to write the file that the page shows.
for f in docs/*.md; do [ -e $f ] || continue; n=$(basename $f .md); python3 -c "import re, sys; t = open('$f', encoding='utf-8').read(); [open('$B/$n.' + k, 'w').write(re.search('\`\`\`' + k + r'\n(.*?)\`\`\`', t, re.S)[1]) for k in ('cpp', 'circuit')]"
	one page.$n bash -c "g++ $F -Isrc $B/$n.cpp -o $B/$n.run && [ \"\$($B/$n.run)\" = \"\$(<$B/$n.circuit)\" ] && echo same file"; done
one chat python3 tests/test_chat.py $B $T; one memory python3 tests/test_memory.py $B $T; for t in fire inject; do one memory_$t python3 ../direct_query/tests/test_chat_$t.py $B/dq_chat $T; done; one weights python3 tests/test_weights.py run $B $T; one whole_way python3 tests/test_whole_way.py $B $T; one rules_run python3 tests/test_rules_run.py $B $T; wait
# Pieces taken by chance, all the models together: enough judged, and no more than 1 in 6 held.
cat $B/out/engine.* | python3 -c "import re, sys; n = [(int(h), int(j)) for h, j in re.findall(r'chance (\d+) of (\d+) held', sys.stdin.read())]; h, j = map(sum, zip(*n)); print(h, 'of', j, 'by chance held'); sys.exit(not (j >= 400 and h * 6 <= j))" > $B/out/luck 2>&1; echo "$? luck" >> $B/out/all
echo "$(grep -c '^0 ' $B/out/all) of $(wc -l < $B/out/all) passed"
for n in $(cut -d' ' -f2 $B/out/all | sort); do echo "== $n: $(tail -1 $B/out/$n | cut -c1-200)"; done
for n in $(grep -v '^0 ' $B/out/all | cut -d' ' -f2); do echo "-- $n"; grep -m6 -E 'FAIL|rror' $B/out/$n | cut -c1-300; done
[ $(grep -vc '^0 ' $B/out/all) = 0 ]
