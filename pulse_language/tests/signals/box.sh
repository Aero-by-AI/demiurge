#!/bin/bash
# On the Linux: builds and runs. box.sh [mutants]     exit 1 when a test fails. The models: ../run_box.sh makes them.
ROOT=$PWD/../../..; B=$PWD/build; T=$ROOT/direct_query/build/tiny; mkdir -p $B; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
F="-std=c++20 -O1 -ffp-contract=off -mf16c -DDQ_FAST_MATVEC -fopenmp -mavx2 -mfma -mavxvnni -Wall"
MODELS="fused3 split_ties allq8 no_ple"
file() { ls $T/$1*.gguf | head -1; }
turn() { while [ $(jobs -rp | wc -l) -ge 6 ]; do wait -n; done; }
one() { ( timeout 100 "${@:2}" > $B/$1.out 2>&1 < /dev/null; code=$?; [ $code = 0 ] || echo $1 >> $B/failed; echo "== $1: exit $code $(tail -1 $B/$1.out)"; grep FAIL $B/$1.out | sort | uniq -c | grep -E "${ONLY:-.}" | head -${ROWS:-8} ) & turn; }
rm -f $B/failed
if [ "$1" != mutants ]; then
	for m in $MODELS; do timeout 60 python3 test_signals.py $(file $m) > $B/$m.circuit < /dev/null || { echo "FAIL no circuit for $m"; echo $m >> $B/failed; }; done
	g++ $F test_rules.cpp -o $B/test_rules & g++ $F test_engine_rules.cpp -o $B/test_engine_rules & wait
	one language python3 test_signals.py
	one rules $B/test_rules
	for m in $MODELS; do for s in float32 decode; do one $m.$s $B/test_engine_rules $(file $m) $T/$m.tokens.txt $s $B/$m.circuit; done; done; wait
fi
[ "$1" = mutants ] || { [ ! -e $B/failed ]; exit; }
# Each planted error, in a copy of its own, has to be seen by some test. NAME <tab> FILE <tab> WHAT IS THERE <tab> WHAT GOES IN ITS PLACE
M=$B/m; rm -rf $M; mkdir -p $M
python3 - $ROOT $M mutants.txt <<'P' || exit 1
import os, shutil, sys
root, folder, plan = sys.argv[1:]
for line in open(plan, encoding='utf-8').read().splitlines():
    name, path, there, put = (x.replace('\\n', '\n').replace('\\t', '\t') for x in line.split('\t'))
    top = f'{folder}/{name}'
    for part in ('src', 'compiler', 'tests/signals'):
        shutil.copytree(f'{root}/pulse_language/{part}', f'{top}/pulse_language/{part}', ignore=shutil.ignore_patterns('build', '__pycache__'))
    for other in ('direct_query', 'answer_trace', 'direct_query_fast', 'demiurge_kit'):
        os.symlink(f'{root}/{other}', f'{top}/{other}')
    text = open(f'{top}/pulse_language/{path}', encoding='utf-8').read()
    if there not in text:
        sys.exit(f'{name}: not there')
    open(f'{top}/pulse_language/{path}', 'w', encoding='utf-8').write(text.replace(there, put))
P
try() {
	cd $M/$1/pulse_language/tests/signals || return
	timeout 60 python3 test_signals.py > py.out 2>&1 < /dev/null || { echo "$1 caught language"; return; }
	case $2 in *.py) echo "$1 ESCAPED"; return;; esac
	g++ $F test_rules.cpp -o r > r.out 2>&1 || { echo "$1 DOES NOT COMPILE $(grep -m1 error r.out)"; return; }
	timeout 60 ./r > r.out 2>&1 < /dev/null || { echo "$1 caught rules"; return; }
	g++ $F test_engine_rules.cpp -o e > e.out 2>&1 || { echo "$1 DOES NOT COMPILE $(grep -m1 error e.out)"; return; }
	for w in 'fused3 float32' 'no_ple float32' 'fused3 decode'; do set -- $1 $w; m=$2; timeout 80 ./e $(file $m) $T/$m.tokens.txt $3 $B/$m.circuit > e.out 2>&1 < /dev/null || { echo "$1 caught engine: $(grep -m1 FAIL e.out | cut -c1-60)"; return; }; done
	echo "$1 ESCAPED"
}
while IFS=$'\t' read -r name path _; do try $name $path & turn; done < mutants.txt; wait
rm -rf $M
