"""A copy of the sources ready for Windows: stage.py FROM TO. The sources of the engine are never changed."""
import pathlib, shutil, sys
FROM, TO = map(pathlib.Path, sys.argv[1:3]); shutil.rmtree(TO, ignore_errors=True)
for part in ("direct_query/src", "direct_query_fast", "answer_trace/src", "pulse_language/src", "pulse_language/chat"): shutil.copytree(FROM / part, TO / part, ignore=lambda d, names: [n for n in names if not n.endswith((".h", ".cpp")) and not (pathlib.Path(d) / n).is_dir()])
def edit(name, *pairs):
    p = TO / name; s = p.read_text("utf-8")
    for old, new, count in pairs:
        if s.count(old) != count: raise SystemExit(f"{name}: {s.count(old)} times, not {count}: {old}")
        s = s.replace(old, new)
    p.write_text(s, "utf-8", newline="\n")
BOTH = "#if defined(__linux__) || defined(_WIN32)"
s = (TO / "direct_query/src/Block.h").read_text("utf-8").replace("#ifdef __linux__\n#include <sys/mman.h>", "#ifdef __linux__ //\n#include <sys/mman.h>"); (TO / "direct_query/src/Block.h").write_text(s, "utf-8", newline="\n")
edit("direct_query/src/Block.h", ("#ifdef __linux__\n", BOTH + "\n", 2))
edit("direct_query/src/ExpertCache.h", ("#ifdef __linux__\n", BOTH + "\n", 2))
edit("direct_query/src/ExpertStream.h", ("#ifdef __linux__\n", BOTH + "\n", 1), ("\t\tfree(buffer);", "\t\t_aligned_free(buffer);", 2))
edit("direct_query/src/GgufRead.h", ("\tCloseHandle(handle);\n\tfile.size = (uint64_t)size.QuadPart;\n", "\tCloseHandle(handle);\n\tfile.size = (uint64_t)size.QuadPart;\n\tif (file.data)\n\t\tfile.direct = OpenDirect(widePath.c_str());\n", 1), ("\t\tUnmapViewOfFile(file.data);\n", "\t\tUnmapViewOfFile(file.data);\n\t\tif (file.direct >= 0)\n\t\t\t_close(file.direct);\n", 1))
edit("pulse_language/chat/dq_chat.cpp", ("signal(SIGUSR1, [](int) { g_stop = true; });", "WaitForStop([](int) { g_stop = true; });", 1))
