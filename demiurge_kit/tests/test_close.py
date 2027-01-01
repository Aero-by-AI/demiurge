"""Closing the engine right after an answer keeps what it learned (engine.close), 20 times. test_close.py ENGINE MODEL WORK. A tiny model."""
import json, os, pathlib, random, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "panel")); import engine
E, M, W = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]); os.environ.update(CARD="0", LEARN_FREE_GB="0"); bad = {True: 0, False: 0}; rng = random.Random(3); VOCAB = int(os.environ["VOCAB"])
def ask(p, ids):
    p.stdin.write(f"ask 5 -1 {' '.join(map(str, ids))}\n"); p.stdin.flush(); got = {}; made = []
    while got.get("event") != "end":
        got = json.loads(p.stdout.readline()); assert got["event"] != "error", got
        made += got["ids"] if got["event"] == "tokens" else []
    return got["reused"], made
for calm in (True, False):
    for n in range(20):
        shutil.rmtree(W, ignore_errors=True); os.environ["LEARN_DIR"] = str(W); ids = [rng.randrange(3, VOCAB) for _ in range(1500)]
        # start() takes the shape from the file: the tiny ones need --any-shape, so it goes with the context.
        def begin(): p = engine.subprocess.Popen([E, M, "2048", "--any-shape"], stdin=-1, stdout=-1, stderr=-3, text=True, env=dict(os.environ, CACHE_GB="0.03", OMP_NUM_THREADS="2")); p.stdout.readline(); return p
        p = begin(); made = ask(p, ids)[1]
        if calm: engine.close(p)
        else: p.kill(); p.wait()
        p = begin(); bad[calm] += ask(p, ids + made + [5])[0] < 1500; engine.close(p)
print("lost when closed calmly:", bad[True], "of 20; when killed, as before:", bad[False], "of 20"); sys.exit(bad[True] > 0)
