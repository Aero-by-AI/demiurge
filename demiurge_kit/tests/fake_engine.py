"""Answers like the engine, with no model, and holds the panel to its rules. It writes where the linear memory in use came from. fake_engine.py MODEL CONTEXT, with FAKE=folder"""
import json, os, pathlib, sys
D = pathlib.Path(os.environ["FAKE"]); held, ssm, kept, away, mark = [], "empty", None, None, None; SYMBOLS = list(range(32, 64)); inside = []
def say(**k): print(json.dumps(k), flush=True)
def log(*a): open(D / "orders.txt", "a").write(" ".join(map(str, a)) + "\n")
say(event="ready")
for line in sys.stdin:
    w = line.split(); o = w[0]
    if o == "ask":
        ids = list(map(int, w[3:]))
        if len(held) >= len(ids) or held != ids[:len(held)]: held, ssm = [], "empty"  # As the engine does, also when it is the same.
        if not held and ids[:32] == SYMBOLS: log("WRONG symbols read as words")
        ssm = f"read {len(ids)}" if ssm == "empty" else ssm; log("ask", w[1], "held", len(held), "of", len(ids), "ssm", ssm)
        made = [900, int(w[2])][:int(w[1])]; say(event="start", held=len(held), new=len(ids) - len(held)); held = ids + made[:-1]
        say(event="tokens", ids=made, read_seconds=1, seconds=1); say(event="resources"); say(event="homes", card=1); say(event="card_choice"); say(event="end", reason="stop" if len(made) > 1 else "limit")
    elif o == "fire": log("fire", pathlib.Path(w[1]).stem); held, ssm = list(SYMBOLS), "symbols"; say(event="fire", weights_same=True, seconds=8)
    elif o in ("add", "ssm") and (not held or (D / "refuse").exists() or w[1] == "put" and not kept): log(o, "refused"); say(event="error", error=o + " refused")
    elif o == "add": log("add", pathlib.Path(w[1]).stem, "at", len(held), "ssm", ssm); say(event="add", at=len(held), slots=32, weights_same=True, seconds=8); held = held + SYMBOLS
    elif o == "ssm":
        if w[1] == "keep": kept = f"end {len(held)}"
        else: ssm = kept
        log("ssm", w[1], ssm); say(event="ssm")
    elif o == "eject": held, ssm = [], "empty"; log("eject"); say(event="eject")
    elif o == "held": say(event="held", ids=held)
    elif o == "mark": mark = (list(held), ssm); say(event="mark")
    elif o == "back": held, ssm = list(mark[0]), mark[1]; say(event="back")
    elif o == "aside":
        if len(w) > 1: held, ssm = away
        else: away = (held, ssm); held, ssm = [], "empty"
        say(event="aside")
    elif o == "kindle": open(w[1], "w").write("PSM\nx\n# fires 32 32\n"); log("kindle"); say(event="kindle", bytes=1)
    elif o == "probe": say(event="probe")
    elif o == "probes": say(event="probes", scores=[-1.0] * (len(w) - 2))
    elif o == "stamp": log(*w); say(event="stamp", model="fake", added="old" in w[1])
    elif o in ("pulse", "unpulse", "circuits"):  # What FILE holds is what the engine says of the circuit.
        if o == "pulse": inside.append(dict(name=pathlib.Path(w[1]).stem, weights=1, always=0, last_word=0, rules=0, **json.loads((D / w[1]).read_text())))
        if o == "unpulse": inside = [c for c in inside if c["name"] != w[1]]
        say(event="circuits", circuits=inside)
    elif o == "learned": log(*w); say(event="learned", on=True, model="fake", places=3, paths=1200, bytes=2e6, reused=500, saved_seconds_estimate=4, right=10, guesses=20)
    elif o == "expert_device": device = w[1] if len(w) > 1 else "cpu"; say(event="expert_device", available=True, enabled=device == "gpu")
    else: say(event="error", error="order " + o)
    (D / "state.json").write_text(json.dumps(dict(held=held, ssm=ssm)))
