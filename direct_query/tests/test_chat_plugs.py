"""The chat engine with plugs, on the tiny models: a plug changes the answer, the same as in a run that had it from the start of these words;
taken away, the answer is again the one of an engine that never had any. test_chat_plugs.py DQ_CHAT TINY_DIR"""
import json, os, pathlib, subprocess, sys
bad = 0
for m in ("fused3", "split_ties", "allq8", "no_ple"):
    T = pathlib.Path(sys.argv[2]); f = sorted(p for p in T.glob(m + "*.gguf"))[0]; ids = (T / f"{m}.tokens.txt").read_text().split()[:30]
    for gb in ("0", "0.05"):
        class Engine:
            def __init__(s, *more):
                s.p = subprocess.Popen([sys.argv[1], str(f), "2000", "--any-shape", *more], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, OMP_NUM_THREADS="2", CACHE_GB=gb, NO_HOLD="1")); s.ready = json.loads(s.p.stdout.readline())
            def order(s, text): s.p.stdin.write(text + "\n"); s.p.stdin.flush(); return json.loads(s.p.stdout.readline())
            def ask(s, ids, n=16):
                s.p.stdin.write(f"ask {n} -1 {' '.join(map(str, ids))}\n"); s.p.stdin.flush(); made = []
                for l in s.p.stdout:
                    x = json.loads(l)
                    if x["event"] == "start": held = x["held"]
                    if x["event"] == "tokens": made += x["ids"]
                    if x["event"] in ("end", "error"): return made, held
            def close(s): s.p.stdin.close(); s.p.wait(10)
        plain, chat = Engine(), Engine(); first, _ = plain.ask(ids); same, _ = chat.ask(ids); more = ids + [str(x) for x in first] + ids[:4]
        want, _ = plain.ask(more); plugs = ["shared 1 -2", "expert 0 1 0", "head 0 1 3"]
        for p in plugs: told = chat.order("plug " + p)
        moved, held = chat.ask(more)
        file = pathlib.Path(f"/tmp/plugs-{os.getpid()}"); at = len(more) - 5
        file.write_text("\n".join(p + f" {held}" for p in plugs)); late = Engine("--plugs", str(file)); fresh, _ = late.ask(more); file.unlink()
        refused = chat.order("plug head 999 0 0")["event"] == "error"; empty = chat.order("unplug"); back, zero = chat.ask(more)
        good = [same == first, told["plugs"] == plugs, held > 0, moved != want, moved == fresh, refused, empty["plugs"] == [] and not empty["touched"], back == want, zero == 0]
        bad += not all(good); print(m, gb, good)
        for e in (plain, chat, late): e.close()
print("bad", bad); sys.exit(bad > 0)
