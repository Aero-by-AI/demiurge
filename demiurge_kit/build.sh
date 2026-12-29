#!/bin/bash
# In a Linux with g++: compiles the Demiurge into engine/SYSTEM-CPU. build.sh linux|windows     (windows: CXX and WINDRES are those of mingw-w64)
# amd: AVX-512 (Ryzen of Zen 4 and later). intel: AVX2 with AVX-VNNI (Core of the 12th generation and later). plain: any with AVX2.
set -e; cd "$(dirname "$0")"; K=$PWD; S=$(dirname "$K"); O=$K/engine; W=$1; mkdir -p "$O"
F="-std=c++20 -O3 -ffp-contract=off -DDQ_FAST_MATVEC -fopenmp -Wall -Wno-unused-function -Wno-unknown-pragmas -s"
declare -A CPU=([amd]="-mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mtune=znver5" [intel]="-mavx2 -mfma -mf16c -mavxvnni -mtune=alderlake" [plain]="-mavx2 -mfma -mf16c")
if [ "$W" = windows ]; then python3 port/stage.py "$S" "$K/build/windows"; S=$K/build/windows; (cd port && ${WINDRES:-x86_64-w64-mingw32-windres} demiurge.rc -o "$S/manifest.o"); fi
one() {
	d=$O/$W-$1; rm -rf "$d"; mkdir -p "$d"
	if [ "$W" = windows ]; then ${CXX:-x86_64-w64-mingw32-g++} $F ${CPU[$1]} -D_WIN32_WINNT=0x0A00 -D_FILE_OFFSET_BITS=64 -include "$K/port/posix.h" "$S/pulse_language/chat/dq_chat.cpp" "$S/manifest.o" -static -o "$d/demiurge.exe"; return; fi
	${CXX:-g++} $F ${CPU[$1]} -static-libstdc++ -static-libgcc "$S/pulse_language/chat/dq_chat.cpp" -o "$d/demiurge"
	mkdir "$d/lib"; new="$d/demiurge"; while [ -n "$new" ]; do  # All that it needs, and what those need: none may come from this system.
		need=$(readelf -d $new | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort -u); new=
		for l in ld-linux-x86-64.so.2 $need; do [ -e "$d/lib/$l" ] || { cp -L "$(${CXX:-g++} -print-file-name=$l)" "$d/lib/"; new="$new $d/lib/$l"; }; done; done
	chmod -R u+w "$d"; }
bad=0; for c in amd intel plain; do one $c > "$O/$W-$c.log" 2>&1 & p[${#p[@]}]=$!; done; for x in "${p[@]}"; do wait $x || bad=1; done
grep -hE 'error|warning' "$O/$W"-*.log | sort -u | head -20 || true; [ $bad = 0 ] && rm -f "$O/$W"-*.log; du -sh "$O/$W"-* ; exit $bad
