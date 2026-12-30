"""Speaks like dq_crew, without a model: each agent writes its first id + 1, + 2... An inserted memory adds 1000.
An agent that starts at 660000 has no room for a memory; one that starts at 770000 loses its conversation when a memory enters."""
import json, queue, sys, threading, time
lines, talks, held, known, most = queue.Queue(), {}, False, set(), int(sys.argv[sys.argv.index("--agents") + 1])
def say(**e): print(json.dumps(e), flush=True)
def read():
    for l in sys.stdin: lines.put(l.strip())
    lines.put("quit")
threading.Thread(target=read, daemon=True).start(); say(event="ready"); print("a library that prints in the same place", flush=True)
while True:
    busy = not held and any(t["left"] for t in talks.values())
    while not lines.empty() or not busy:
        l = lines.get(); w = l.split(); what = w[0]; o = dict(x.split("=", 1) for x in w if "=" in x); name = w[1] if len(w) > 1 and "=" not in w[1] else ""; bad = None
        if what == "quit": sys.exit()
        if what in ("hold", "resume"): held = what == "hold"
        elif what == "note": bad = "taken" if name in known else known.add(name)
        elif what == "forget": bad = None if name in known and not known.remove(name) else "unknown"
        elif what == "memory": bad = "taken" if name in known else known.add(name)
        elif what == "open":
            if len(talks) >= most: bad = "every seat is taken"
            else: talks[name] = dict(at=int(o["ids"].split(",")[0]) + 1000 * ("from" in o), left=0, made=0, later=[])
        elif name not in talks: bad = "no such agent"
        elif what == "go": talks[name]["left"] = int(o["generate"])
        elif what == "stop": del talks[name]
        elif what == "say": pass
        elif what == "insert" and "at" not in o and talks[name]["at"] // 10000 == 66: bad = f"{w[2]} does not fit in the context of {name}"
        elif what == "insert": talks[name]["later"].append((int(o.get("at", 0)), w[2]))
        if bad: say(event="error", order=l[:80], error=bad)
        else: say(event=what, name=name, seconds=0.0)
        busy = not held and any(t["left"] for t in talks.values())
    time.sleep(0.01)
    for n, t in talks.items():
        if not t["left"]: continue
        for x in [x for x in t["later"] if x[0] <= t["made"]]:
            t["later"].remove(x)
            if t["at"] // 10000 == 66 or x[1] not in known: say(event="dropped", agent=n, memory=x[1], error='no "room"'); continue
            if t["at"] // 10000 == 77: t["left"] = 0; say(event="error", agent=n, error='the "card" failed'); continue
            t["at"] += 1000; say(event="inserted", agent=n, memory=x[1], made=t["made"], ms=1)
        if not t["left"]: continue
        t["at"] += 1; t["made"] += 1; t["left"] -= 1; end = {} if t["left"] else dict(end="length")
        say(event="made", agent=n, ids=[t["at"]], **end)
