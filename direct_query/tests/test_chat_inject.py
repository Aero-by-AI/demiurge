"""Context injection in the chat engine, on the tiny models: what is held becomes a circuit; an empty engine with it gives what the solve said it would;
out of it, every bit is as before. test_chat_inject.py DQ_CHAT TINY_DIR"""
import json, os, pathlib, queue, struct, subprocess, sys, tempfile, threading, time
WAIT = 120; T = pathlib.Path(sys.argv[2]); bad = 0; engines = []

class Engine:
    def __init__(s, model):
        s.p = subprocess.Popen([sys.argv[1], str(model), "3000", "--any-shape"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, OMP_NUM_THREADS="2", CACHE_GB="0"))
        engines.append(s); s.lines = queue.Queue(); threading.Thread(target=s.read, daemon=True).start(); s.until("start", "ready")
    def read(s):
        for l in s.p.stdout: s.lines.put(l)
        s.lines.put(None)
    def until(s, order, *last):
        end = time.time() + WAIT; seen = []
        while True:
            try: l = s.lines.get(timeout=max(0.01, end - time.time()))
            except queue.Empty: raise RuntimeError(f"no answer: {order[:60]}")
            if l is None: raise RuntimeError(f"the engine died ({s.p.wait(10)}): {order[:60]}")
            seen.append(json.loads(l))
            if seen[-1]["event"] in (*last, "error"): return seen
    def send(s, text, last): s.p.stdin.write(text + "\n"); s.p.stdin.flush(); return s.until(text, last)
    def order(s, text, last=None): return s.send(text, last or text.split()[0])[-1]
    def ask(s, ids, n=12): return [i for x in s.send(f"ask {n} -1 {' '.join(map(str, ids))}", "end") if x["event"] == "tokens" for i in x["ids"]]
    def state(s): x = s.order("state"); return x["hash"], x["position"]

text = lambda ids: " ".join(map(str, ids))
near = lambda a, b, e: abs(a - b) <= e * max(abs(a), abs(b), 1e-9)

def check_case(name, folder):
    model = sorted(T.glob(name + "*.gguf"))[0]; ids = [int(x) for x in (T / f"{name}.tokens.txt").read_text().split()]
    some = lambda at, n: [ids[(at + k * (1 + at % 3)) % len(ids)] for k in range(n)]
    good = {}; notes = []; refused = lambda x: x["event"] == "error"; f = folder / "a.inj"
    L = Engine(model); talk = some(3, 40); first = L.ask(talk); held = L.order("held")["ids"]; state = L.state()
    def probes(E, checks=True):
        E.order("probes")
        for fact in range(3):
            for fold in range(4): E.order(f"probe fit {fold} 2 5 {text(some(100 + fact * 31 + fold * 7, 12))}")
        for k in range(4): E.order(f"probe guard {k} 0 5 {text(some(400 + k * 13, 11))}")
        if checks:
            for fact in range(3): E.order(f"probe check 0 2 5 {text(some(100 + fact * 31, 12))}") # The same words as a fit.
        return some(700, 14)
    leak = probes(L); L.order(f"probe leak 0 0 0 {text(leak)}")
    # 1. The solve leaves what is held as it was, and says where it falls short.
    made = L.order(f"compact {f} rank=8 first=1 places=attn,ssm,shared")
    if refused(made): raise RuntimeError(made["error"])
    good["left_alone"] = L.state() == state and L.order("held")["ids"] == held; good["bytes"] = made["bytes"] == f.stat().st_size
    good["helps"] = made["kl_circuit"] < 0.95 * made["kl_empty"]; good["factors"] = all(s["cut"] < 5e-3 for s in made["solves"]); good["three_pieces"] = {s["piece"] for s in made["solves"]} >= {"attn", "shared"}
    # 2. Without folds, the whole rank and almost no ridge, each place gives what the math asks: the row with its wish, if there are more columns than rows.
    exact = L.order(f"compact {folder / 'x.inj'} rank=4096 first=1 places=attn target=heads cross=0 ridge=1e-7 weights=flat guard=1e-6"); notes.append("exact fit " + " ".join(str(s["fit"]) for s in exact["solves"]) + f" rows {exact['solves'][0]['rows']}")
    good["exact"] = all(s["fit"] > (0.98 if s["rows"] < 100 else 0.5) for s in exact["solves"])
    L.order("probes"); L.order(f"probe fit 0 0 3 {text(some(100, 9))}"); one = L.order(f"compact {folder / 'y.inj'} rank=64 first=1 places=attn target=heads cross=0 ridge=1e-7 weights=flat"); good["one_probe_exact"] = all(s["fit"] > 0.999 for s in one["solves"]); notes.append("one probe " + " ".join(str(s["fit"]) for s in one["solves"]))
    # 3. An empty engine with the file: the scores move just as much as the solve said for the unrelated text, whose words it never saw.
    W = Engine(model); file_weights = W.order("weights")["weights"]; clean = W.state(); alone = W.ask(some(50, 20)); alone_state = W.state(); good["measure_zero"] = W.order(f"measure {text(leak)}")["kl"] == 0
    put = W.order(f"inject {f}"); good["empties"] = put.get("freed") == len(some(50, 20)) + 11 and W.state() == clean
    # The solve adds to what the matrix gives, the Pulse to the matrix, which leaves its 8 bits: near, not equal.
    seen = W.order(f"measure {text(leak[:-1])}"); notes.append(f"unrelated {seen['kl']} said {made['kl_unrelated']}")
    good["sleep_refused"] = refused(W.order(f"sleep {folder / 's.route'}")); good["changed"] = W.order("weights")["weights"] != file_weights
    # 4. Controls: nothing added (only the matrices in 32 bits), half, drawn directions, the other sign.
    kl = {}
    for way in ("zero=1", "dose=0.5", "draw=7", "draw=8"): W.order(f"inject {f} {way}"); kl[way] = W.order(f"measure {text(leak[:-1])}")["kl"]
    good["zero"] = kl["zero=1"] < 0.25 * seen["kl"]; good["as_said"] = abs(seen["kl"] - made["kl_unrelated"]) <= kl["zero=1"] + 1e-3 * seen["kl"] and seen["kl"] > 0; # As far as the 32 bits alone move it.
    good["dose"] = kl["zero=1"] < kl["dose=0.5"] < seen["kl"]; good["draw"] = len({seen["kl"], kl["draw=7"], kl["draw=8"]}) == 3; notes.append("kl " + str(kl))
    # A plug of the chat acts with the circuit in, and after it is out, as it did before it came.
    q = some(50, 20); W.order("eject"); W.order("plug head 1 0 0", "plugs"); alone_plug = W.ask(q), W.state(); W.order(f"inject {f}"); both = W.ask(q), W.state(); W.order("unplug", "plugs"); W.order(f"inject {f}"); only = W.ask(q), W.state(); W.order("eject"); W.order("plug head 1 0 0", "plugs"); after = W.ask(q), W.state(); W.order("unplug", "plugs")
    good["plug_with_circuit"] = both[1] != only[1] and alone_plug[1] != alone_state; good["plug_after"] = after == alone_plug
    # 5. Out: every bit as before.
    W.order("eject"); good["eject"] = W.order("weights")["weights"] == file_weights and W.state() == clean and W.ask(some(50, 20)) == alone and W.state() == alone_state
    # 6. The file: no words in it, and one changed byte is refused.
    body = f.read_bytes(); words = held + [t for k in range(3) for t in some(100 + k * 31, 12)]
    good["no_words"] = not any(text(words[i:i + 4]).encode() in body for i in range(len(words) - 3)) and not any(struct.pack("<4i", *words[i:i + 4]) in body for i in range(len(words) - 3) if len(set(words[i:i + 4])) > 2)
    spoilt = bytearray(body); spoilt[len(body) // 2] ^= 1; (folder / "b.inj").write_bytes(spoilt); good["flip_refused"] = refused(W.order(f"inject {folder / 'b.inj'}")) and W.state() == alone_state
    good["cut_refused"] = (folder / "c.inj").write_bytes(body[:-12]) > 0 and refused(W.order(f"inject {folder / 'c.inj'}"))
    # 7. A mark: what is said after it goes away, bit by bit.
    M = Engine(model); M.ask(talk); before = M.state(); M.order("mark"); M.ask(M.order("held")["ids"] + some(9, 15)); moved = M.state(); M.order("back"); good["mark"] = moved != before and M.state() == before and M.order("held")["ids"] == held
    good["mark_goes_on"] = M.ask(held + some(9, 15)) and M.state() == moved
    # 8. The teacher is who holds the talk: its own answers are what it says, all of them. With a circuit in, no other is made.
    good["one_at_a_time"] = refused((W.order(f"inject {f}"), W.ask(talk), probes(W), W.order(f"compact {folder / 'z.inj'}"))[-1])
    for on in (False,):
        E = Engine(model)
        E.ask(talk); h = E.order("held")["ids"]; E.order("mark"); q = some(210, 7); said = E.ask(h + q, 10); E.order("back"); E.order("probes")
        E.order(f"probe fit 0 0 6 {text(q + said)}"); E.order(f"probe fit 1 0 6 {text(q + said)}"); E.order(f"probe guard 2 0 5 {text(some(400, 11))}"); E.order(f"probe check 0 0 6 {text(q + said)}")
        x = E.order(f"compact {folder / 'd.inj'} rank=8 first=1"); good["teacher_with_circuit" if on else "teacher"] = x.get("right_context") == 1; notes.append(f"teacher {x.get('right_context')} empty {x.get('right_empty')} circuit {x.get('right_circuit')}")
    return good, notes + [f"kl {made['kl_empty']} -> {made['kl_circuit']}, {made['bytes']} bytes, {made['seconds']} s"]

for name in ("fused3", "split_ties", "allq8", "no_ple"):
    with tempfile.TemporaryDirectory() as folder:
        try: good, notes = check_case(name, pathlib.Path(folder))
        except Exception as e: good, notes = {"ran": False}, [repr(e)]
        for e in engines: e.p.kill(); e.p.wait(10)
        engines.clear()
    wrong = [k for k, v in good.items() if not v]; bad += len(wrong)
    print(name, "WRONG: " + " ".join(wrong) if wrong else f"ok {len(good)} checks", "|", "; ".join(notes))
print("FAIL" if bad else "PASS", bad); sys.exit(bad != 0)
