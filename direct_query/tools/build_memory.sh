#!/bin/sh
# Inside the container: builds only what the memory trace touches, in parallel, in build_mem/, and runs the whole test table there.
# The oracle and the tiny models come from build_linux/, which stays as it is.
cd "$(dirname "$0")/.."
B=build_mem; F="-std=c++20 -O2 -ffp-contract=off -mf16c -DDQ_FAST_MATVEC -fopenmp -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma -Wall"
mkdir -p $B; cp build_linux/test_ops build_linux/test_bind build_linux/dq_inspect $B/; [ -d $B/tiny ] || cp -r build_linux/tiny $B/tiny
g++ $F -Ioracle tests/test_step.cpp build_linux/oracle/*.o -pthread -o $B/test_step 2>$B/e1 & a=$!
g++ $F tools/dq_compare.cpp -o $B/dq_compare 2>$B/e2 & b=$!
g++ $F tests/test_overlay.cpp -o $B/test_overlay 2>$B/e3 & c=$!
g++ $F tools/dq_memory.cpp -o $B/dq_memory 2>$B/e4 & d=$!
ok=0; for p in $a $b $c $d; do wait $p || ok=1; done
cat $B/e1 $B/e2 $B/e3 $B/e4 | head -40; [ $ok = 0 ] || { echo BUILD FAILED; exit 1; }
echo built; timeout 500 python3 tests/run_tests.py $B --fast > $B/tests.log 2>&1; r=$?; grep -E "^MEMORY|FAIL|ok$|DIFFERENT [1-9]" $B/tests.log | tail -30; exit $r
