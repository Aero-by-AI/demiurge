"""A second memory beside the conversation (`add`) and the linear memories kept and put back (`ssm`), in the chat engine, on the tiny models. test_chat_add.py DQ_CHAT TINY_DIR"""
import pathlib, sys, tempfile
exec(pathlib.Path(__file__).with_name("test_chat_inject.py").read_text(encoding="utf-8").split("def check_case")[0])

def check_add(name, folder):
    model = sorted(T.glob(name + "*.gguf"))[0]; ids = [int(x) for x in (T / f"{name}.tokens.txt").read_text().split()]
    some = lambda at, n: [ids[(at + k * (1 + at % 3)) % len(ids)] for k in range(n)]; refused = lambda x: x["event"] == "error"; good = {}; symbols = list(range(1, 17))
    L = Engine(model); good["nothing_held"] = refused(L.order(f"add {folder / 'x.fire'}")) and refused(L.order("ssm keep")) and refused(L.order("ssm put"))
    for k in range(2):
        L.order("eject"); L.ask(some(3 + 50 * k, 40)); L.order("probes clear", "probes")
        for a in range(6): L.order(f"probe fit {a % 4} 2 5 {text(some(100 + 200 * k + a * 31, 12))}")
        made = L.order(f"kindle {folder / f'{k}.fire'} slots=16 symbol=1")
        if refused(made): raise RuntimeError(made["error"])
    a, b = folder / "0.fire", folder / "1.fire"; weights = L.order("weights")["weights"]
    def both(E): E.order(f"fire {a}"); talk = E.order("held")["ids"] + some(7, 9); E.ask(talk, 1); return talk, E.state(), E.order(f"add {b}")
    talk, before, x = both(L); state = L.state()
    good["place"] = x["at"] == 25 == before[1] and state[1] == 41 and L.order("held")["ids"] == talk + symbols; good["weights_same"] = x["weights_same"] is True and L.order("weights")["weights"] == weights; good["left"] = x["left"] == state[0] != before[0]
    F = Engine(model); good["the_same_again"] = both(F)[2]["left"] == x["left"]
    # The linear memories do not move: the ones of before, put back, change nothing. And the ones of another conversation do.
    F.order("eject"); F.order(f"fire {a}"); F.ask(talk, 1); F.order("ssm keep"); F.order(f"add {b}"); good["linear_stays"] = F.state() == state and F.order("ssm put")["event"] == "ssm" and F.state() == state
    F.order("eject"); F.ask(some(60, 25), 1); F.order("ssm keep"); both(F); F.order("ssm put"); other = F.state(); good["linear_put"] = other[0] != state[0] and other[1] == state[1] and F.order("held")["ids"] == talk + symbols
    # What came is what the circuit left, and not what its symbols say when they are read as words, nor a drawn one.
    more = L.order("held")["ids"] + some(20, 7); N = Engine(model); N.order(f"fire {a}"); N.ask(talk + symbols, 1); plain = N.state(); N.order("eject"); N.order(f"fire {a}"); N.ask(talk, 1); z = N.order(f"add {b} zero=1"); N.order("eject"); N.order(f"fire {a}"); N.ask(talk, 1); d = N.order(f"add {b} draw=3"); good["controls"] = len({state[0], plain[0], z["left"], d["left"]}) == 4
    # Where it stands is part of it: on another place it is turned to that place.
    N.order("eject"); N.order(f"fire {a}"); N.order("ssm keep"); y = N.order(f"add {b}"); good["right_after"] = y["at"] == 16 and N.order("held")["ids"] == symbols * 2
    # The conversation goes on, comes back to a mark, and a refusal leaves it as it was.
    L.order("mark"); said = L.ask(more, 10); L.order("back"); good["back"] = L.state() == state; good["goes_on"] = L.ask(more, 10) == said and L.order("held")["ids"][:len(more)] == more; L.order("back")
    good["bad_file"] = refused(L.order(f"add {folder / 'no.fire'}")) and L.state() == state; L.order("aside"); good["aside_refused"] = refused(L.order(f"add {b}")); L.order("aside end", "aside"); good["aside_back"] = L.state() == state
    L.order("plug head 1 0 0", "plugs"); good["plugged_refused"] = refused(L.order(f"add {b}")) and L.state() == state; L.order("plug head 1 0 1", "plugs")
    big = Engine(model); big.order(f"fire {a}"); big.ask(symbols + [ids[k % len(ids)] for k in range(2975)], 1); full = big.state(); good["no_room"] = refused(big.order(f"add {b}")) and big.state() == full
    L.order("eject"); good["eject"] = L.order("weights")["weights"] == weights and L.state()[1] == 0
    return good

for name in ("fused3", "split_ties", "allq8", "no_ple"):
    with tempfile.TemporaryDirectory() as folder:
        try: good = check_add(name, pathlib.Path(folder))
        except Exception as e: good = {repr(e): False}
        for e in engines: e.p.kill(); e.p.wait(10)
        engines.clear()
    wrong = [k for k, v in good.items() if not v]; bad += len(wrong)
    print(name, "WRONG: " + " ".join(wrong) if wrong else f"ok {len(good)} checks", flush=True)
print("FAIL" if bad else "PASS", bad); sys.exit(bad != 0)
