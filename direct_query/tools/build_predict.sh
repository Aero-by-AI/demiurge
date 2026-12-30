#!/bin/sh
# Inside the container: builds the block and guess-and-check programs in build_predict/ and, with "tests", runs them on the tiny models.
cd "$(dirname "$0")/.."
B=build_predict; F="-std=c++20 -O3 -ffp-contract=off -mf16c -DDQ_FAST_MATVEC -fopenmp -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma $(for t in znver5 znver4; do g++ -mtune=$t -E -x c++ /dev/null >/dev/null 2>&1 && echo -mtune=$t && break; done) -Wall"
mkdir -p $B
g++ $F tests/test_block.cpp -o $B/test_block 2>$B/e1 & a=$!
g++ $F tools/dq_predict.cpp -o $B/dq_predict 2>$B/e2 & b=$!
g++ $F tools/dq_compare.cpp -o $B/dq_compare 2>$B/e3 & c=$!
g++ $F tests/test_reading.cpp -o $B/test_reading 2>$B/e4 & d=$!
ok=0; for p in $a $b $c $d; do wait $p || ok=1; done
head -40 $B/e1 $B/e2 $B/e3 $B/e4; [ $ok = 0 ] || { echo BUILD FAILED; exit 1; }
echo built; [ "$1" = tests ] || exit 0
T=build_linux/tiny; bad=0; export OMP_NUM_THREADS=4
timeout 100 $B/test_block --rounding || bad=1
for m in fused3 split_ties allq8 no_ple; do
  f=$(ls $T/$m*.gguf | head -1)
  for s in float32 decode; do timeout 200 $B/test_block $f $T/$m.tokens.txt $s || { bad=1; echo "FAIL $m $s"; }; done
  for s in float32 decode control; do
    r=/tmp/readings; rm -rf $r; mkdir -p $r; o=$s; [ $s = control ] && o="decode --control"
    timeout 200 $B/test_reading $f $T/$m.tokens.txt $r $o || { bad=1; echo "FAIL reading $m $s"; }
  done
  timeout 200 $B/test_block $f $T/$m.tokens.txt decode --control || { bad=1; echo "FAIL control $m"; }
done
[ $bad = 0 ] && echo ALL OK; exit $bad
