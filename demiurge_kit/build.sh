#!/bin/bash
# In a Linux with g++: compiles the Demiurge into engine/SYSTEM-CPU. build.sh [linux|windows]     (windows: CXX and WINDRES are those of mingw-w64)
# amd: AVX-512 (Ryzen of Zen 4 and later). intel: AVX2 with AVX-VNNI (Core of the 12th generation and later). plain: any with AVX2.
set -e; cd "$(dirname "$0")"; K=$PWD; S=$(dirname "$K"); O=$K/engine; W=${1:-linux}; case $W in linux|windows) ;; *) echo "build.sh [linux|windows]"; exit 2;; esac; mkdir -p "$O"
tune() { for t in "$@"; do ${G:-g++} -mtune=$t -E -x c++ /dev/null >/dev/null 2>&1 && { echo "-mtune=$t"; return; }; done; true; }  # The first that this g++ knows; it does not change a result.
G=${CXX:-g++}; [ $W = windows ] && G=${CXX:-x86_64-w64-mingw32-g++}
F="-std=c++20 -O3 -ffp-contract=off -DDQ_FAST_MATVEC -fopenmp -Wall -Wno-unused-function -Wno-unknown-pragmas -s"
declare -A CPU=([amd]="-mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni $(tune znver5 znver4)" [intel]="-mavx2 -mfma -mf16c -mavxvnni $(tune alderlake)" [plain]="-mavx2 -mfma -mf16c")
if [ "$W" = windows ]; then python3 port/stage.py "$S" "$K/build/windows"; S=$K/build/windows; (cd port && ${WINDRES:-x86_64-w64-mingw32-windres} demiurge.rc -o "$S/manifest.o"); fi
one() {
	last=$O/$W-$1; d=$O/.$W-$1.new; rm -rf "$d"; mkdir -p "$d"  # The one that is there leaves only when the new one is ready.
	if [ "$W" = windows ]; then ${CXX:-x86_64-w64-mingw32-g++} $F ${CPU[$1]} -D_WIN32_WINNT=0x0A00 -D_FILE_OFFSET_BITS=64 -include "$K/port/posix.h" "$S/pulse_language/chat/dq_chat.cpp" "$S/manifest.o" -static -o "$d/demiurge.exe"; rm -rf "$last"; mv "$d" "$last"; return; fi
	${CXX:-g++} $F ${CPU[$1]} -static-libstdc++ -static-libgcc "$S/pulse_language/chat/dq_chat.cpp" -o "$d/demiurge" -ldl
	mkdir "$d/lib"; new=demiurge; while [ -n "$new" ]; do  # All that it needs, and what those need: none may come from this system.
		need=$(cd "$d"; readelf -d $new | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort -u); new=
		for l in ld-linux-x86-64.so.2 $need; do [ -e "$d/lib/$l" ] || { cp -L "$(${CXX:-g++} -print-file-name=$l)" "$d/lib/"; new="$new lib/$l"; }; done; done
	chmod -R u+w "$d"; rm -rf "$last"; mv "$d" "$last"; }
bad=0; for c in amd intel plain; do one $c > "$O/$W-$c.log" 2>&1 & p[${#p[@]}]=$!; done; for x in "${p[@]}"; do wait $x || bad=1; done
grep -hE 'error|warning' "$O/$W"-*.log | sort -u | head -20 || true; [ $bad = 0 ] && rm -f "$O/$W"-*.log; rm -rf "$O"/."$W"-*.new; du -sh "$O/$W"-* ; exit $bad
