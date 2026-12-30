#!/bin/sh
# Inside the container: builds what runs on the card. With "tests", the tests that need no card.
cd "$(dirname "$0")/.."
B=build_device; mkdir -p $B
clr=$(echo /nix/store/*-clr-10.1); libs=$(dirname $(find /nix/store -name ocml.bc | head -1)); clang=$(ls -d /nix/store/*-rocm-toolchain/bin/clang++ | head -1)
F="-std=c++20 -O3 -ffp-contract=off -mf16c -DDQ_FAST_MATVEC -fopenmp -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma $(for t in znver5 znver4; do g++ -mtune=$t -E -x c++ /dev/null >/dev/null 2>&1 && echo -mtune=$t && break; done) -Wall"
g++ $F tests/test_device_rows.cpp -o $B/test_device_rows 2>$B/e1 & a=$!
$clang -x hip --offload-arch=gfx1151 --rocm-path=$clr --rocm-device-lib-path=$libs -std=c++20 -O3 -ffp-contract=off -Wall -c device/kernels.cpp -o $B/kernels.o 2>$B/e2 & b=$!
g++ $F -c tests/test_device.cpp -o $B/test_device.o 2>$B/e3 & c=$!
ok=0; for p in $a $b $c; do wait $p || ok=1; done
head -40 $B/e1 $B/e2 $B/e3; [ $ok = 0 ] || { echo BUILD FAILED; exit 1; }
g++ -fopenmp $B/test_device.o $B/kernels.o -L$clr/lib -Wl,-rpath,$clr/lib -lamdhip64 -o $B/test_device || { echo LINK FAILED; exit 1; }
echo built; [ "$1" = tests ] || exit 0
timeout 100 $B/test_device_rows
