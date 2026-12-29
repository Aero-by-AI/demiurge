"""The circuit that fires once, in the chat engine, on the tiny models. test_chat_fire.py DQ_CHAT TINY_DIR"""
import pathlib, sys, tempfile
exec(pathlib.Path(__file__).with_name("test_chat_inject.py").read_text(encoding="utf-8").split("def check_case")[0])

def check_fire(name, folder):
    model = sorted(T.glob(name + "*.gguf"))[0]; ids = [int(x) for x in (T / f"{name}.tokens.txt").read_text().split()]
    some = lambda at, n: [ids[(at + k * (1 + at % 3)) % len(ids)] for k in range(n)]; refused = lambda x: x["event"] == "error"
    good = {}; f = folder / "a.fire"; talk = some(3, 40); L = Engine(model); weights = L.order("weights")["weights"]; L.ask(talk); held = L.order("held")["ids"]; state = L.state()
    def probes(E, facts):
        E.order("probes clear", "probes")
        for a in range(facts): E.order(f"probe fit {a % 4} 2 5 {text(some(100 + a * 31, 12))}")
        E.order(f"probe check 0 2 5 {text(some(100, 12))}") # The same words as a fit: it has to come out near.
    probes(L, 6); made = L.order(f"kindle {f} slots=16 symbol=1")
    if refused(made): raise RuntimeError(made["error"])
    good["left_alone"] = L.state() == state and L.order("held")["ids"] == held and L.order("weights")["weights"] == weights; good["bytes"] = made["bytes"] == f.stat().st_size
    good["solves"] = all(l[2] > max(l[1], 0) for l in made["layers"])
    # Writing on the side, with the conversation away: it comes back with every bit, and goes on as if nothing had been.
    L.order("aside"); empty = L.state()[1] == 0; L.ask(some(60, 25)); refusal = refused(L.order("aside")); L.order("aside end", "aside"); good["aside"] = empty and refusal and L.state() == state and L.order("held")["ids"] == held and refused(L.order("aside end", "aside"))
    told = L.order("probes score 0 1 6", "probes")["scores"]; good["score"] = len(told) == 3 and all(s < 0 for s in told) and told[0] == told[2] and L.state() == state
    P = Engine(model); P.ask(talk); more = held + some(9, 15); good["goes_on"] = P.ask(more) == L.ask(more) and P.state() == L.state(); L.order("eject"); L.ask(talk)
    # Few words asked and many symbols: almost all of what the conversation gave.
    probes(L, 1); one = L.order(f"kindle {folder / 'b.fire'} slots=16 symbol=1 steps=60 turns=60"); good["one_probe"] = all(l[2] > 0.9 for l in one["layers"])
    # Solved after a system turn: what is left is still only the symbols, and it is another circuit.
    probes(L, 6); L.order(f"between {text(some(20, 30))}"); far = L.order(f"kindle {folder / 'c.fire'} slots=16 symbol=1"); L.order("between"); good["between"] = all(l[2] > max(l[1], 0.5) for l in far["layers"]) and far["left"] != made["left"] and L.order(f"kindle {folder / 'd.fire'} slots=16 symbol=1")["left"] == made["left"]
    good["same_circuit"] = (folder / "d.fire").read_bytes() == f.read_bytes()
    # An empty engine: the circuit fires, and what is left is the very state the solve had; then the weights are those of the file.
    W = Engine(model); clean = W.state(); q = some(50, 20); alone = W.ask(q); alone_state = W.state(); mine = W.order("weights")["weights"]
    x = W.order(f"fire {f}"); good["as_made"] = x.get("left") == made["left"] == W.state()[0]; good["weights_same"] = x.get("weights_same") is True and W.order("weights")["weights"] == mine
    symbols = W.order("held")["ids"]; good["few_positions"] = W.state()[1] == 16 == len(symbols) and x["freed"] == len(q) + 11
    W.ask(symbols + q); after = W.state(); N = Engine(model); N.ask(symbols + q); plain = N.state(); good["not_the_symbols"] = plain != after
    # Controls: nothing added, drawn pushes. Then out: every bit as before.
    z = W.order(f"fire {f} zero=1"); d = W.order(f"fire {f} draw=3"); good["controls"] = len({x["left"], z["left"], d["left"]}) == 3
    W.order("eject"); good["eject"] = W.state() == clean and W.ask(q) == alone and W.state() == alone_state
    body = f.read_bytes(); good["no_words"] = not any(text(held[i:i + 3]).encode() in body for i in range(len(held) - 2)); spoilt = bytearray(body); spoilt[len(body) // 2] ^= 1; (folder / "x.fire").write_bytes(spoilt); good["flip_refused"] = refused(W.order(f"fire {folder / 'x.fire'}"))
    good["not_to_inject"] = refused(W.order(f"inject {f}")); W.order("plug head 1 0 0", "plugs"); good["plugged_refused"] = refused(W.order(f"fire {f}"))
    return good, ["layers " + str(made["layers"]), "after a system turn " + str(far["layers"]), "one " + str(one["layers"]), f"{made['bytes']} bytes, {made['seconds']} s"]

for name in ("fused3", "split_ties", "allq8", "no_ple"):
    with tempfile.TemporaryDirectory() as folder:
        try: good, notes = check_fire(name, pathlib.Path(folder))
        except Exception as e: good, notes = {"ran": False}, [repr(e)]
        for e in engines: e.p.kill(); e.p.wait(10)
        engines.clear()
    wrong = [k for k, v in good.items() if not v]; bad += len(wrong)
    print(name, "WRONG: " + " ".join(wrong) if wrong else f"ok {len(good)} checks", "|", "; ".join(notes))
print("FAIL" if bad else "PASS", bad); sys.exit(bad != 0)
