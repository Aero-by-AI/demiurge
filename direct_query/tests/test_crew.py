"""dq_crew with an engine that has no model: what goes wrong with one agent must not reach the others. test_crew.py DQ_CREW FAKE_PLUGIN.so"""
import json, pathlib, struct, subprocess, sys, tempfile
CREW, PLUGIN = (str(pathlib.Path(x).resolve()) for x in sys.argv[1:3]); bad = 0
def check(what, yes, more=""):
    global bad; bad += not yes; print("ok  " if yes else "FAIL", what, "" if yes else str(more)[:400])
class Crew:
    def __init__(s, context=200, extra="-"): s.p = subprocess.Popen(["timeout", "30", CREW, "model", PLUGIN, extra, str(context), "4"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); s.first = s.line(); s.seen = []
    def line(s): return json.loads(s.p.stdout.readline())  # A line that is not JSON ends the test here.
    def order(s, text):
        s.p.stdin.write(text + "\n"); s.p.stdin.flush()
        while (e := s.line())["event"] != text.split()[0] and not (e["event"] == "error" and "order" in e): s.seen.append(e)
        return e
    def write(s, **how):  # name=how many. What each one wrote, how it ended, and all the events.
        s.seen = []; s.order("hold"); [s.order(f"go {n} generate={k}") for n, k in how.items()]; s.order("resume"); left = set(how); out = {n: [] for n in how}; ends = {}; todo = s.seen; s.seen = []; seen = []
        while left:
            e = todo.pop(0) if todo else s.line(); seen.append(e); n = e.get("agent")
            if e["event"] == "made": out[n] += e["ids"]
            if "end" in e or (e["event"] == "error"): ends[n] = e.get("end", "error"); left -= {n} if n else left
        return out, ends, seen
    def close(s): s.p.stdin.close(); return [json.loads(l) for l in s.p.stdout][-1]["event"], s.p.wait(10)
run = lambda first, n: list(range(first + 1, first + n + 1)); ids = lambda first, n: ",".join(str(first)  for _ in range(n))
c = Crew(extra="refuse"); check("an error with quotes, a bar and a new line is still one JSON line", c.first["event"] == "error" and '"card"' in c.first["error"] and "\\nowhere\n" in c.first["error"], c.first); c.p.wait(10)
c = Crew(); [c.order(f"open a{i} ids={ids(i * 10000, 5)}") for i in range(1, 5)]
o, e, _ = c.write(a1=30, a2=30, a3=30, a4=30); check("four write", all(o[f"a{i}"] == run(i * 10000, 30) for i in range(1, 5)) and set(e.values()) == {"length"}, o)
check("a wrong order is one JSON line", c.order('open "a\\b" ids=x')["event"] == "error")
c.order("note n ids=" + ids(5, 10)); c.order("insert a1 n at=10"); c.order("insert a2 n at=10"); c.order("forget n")
o, e, s = c.write(a1=20, a2=20, a3=20, a4=20); lost = [x for x in s if x["event"] == "dropped"]
check("a note forgotten before its time: nobody stops", all(len(o[a]) == 20 for a in o) and [x["agent"] for x in lost] == ["a1", "a2"] and o["a1"] == run(10030, 20), (e, lost))
c.order("note n ids=" + ids(5, 10)); c.order("insert a1 n at=5"); c.order("forget n"); c.order("note n ids=" + ids(6, 10))
o, e, s = c.write(a1=10, a2=10); check("the note made again with the same name enters", o["a1"] == run(10050, 5) + run(11055, 5) and o["a2"] == run(20050, 10), o)
c.order("note big ids=" + ids(5, 150)); r = c.order("insert a3 big"); check("a note bigger than the room: refused", r["event"] == "error" and "does not fit" in r["error"], r)
c.order("insert a3 big at=3"); o, e, s = c.write(a3=20, a4=20); check("the same, when its time comes: the agent writes on without it", len(o["a3"]) == len(o["a4"]) == 20 and [x["event"] for x in s].count("dropped") == 1, e)
c.order("note mid ids=" + ids(5, 110)); c.order("insert a3 mid at=5")  # 75 in use, 5 more, 110: 10 left of 200.
o, e, s = c.write(a3=60, a4=60); check("a note near the end of the context: that agent ends there, the other goes on", len(o["a3"]) == 15 and e == dict(a3="length", a4="length") and len(o["a4"]) == 60, (len(o["a3"]), e))
check("with no room left, go is refused", "full" in c.order("go a3 generate=5").get("error", "")); check("and so is more text", "fit" in c.order("say a3 ids=1").get("error", ""))
c.order("note broken ids=7,7"); c.order("insert a1 broken at=2"); o, e, s = c.write(a1=10, a2=10); check("a conversation lost by the engine: only that agent stops", e == dict(a1="error", a2="length") and len(o["a2"]) == 10, e)
r = c.order("insert a2 broken"); check("the same, asked now", r["event"] == "error" and '"card"' in r["error"], r)
o, e, s = c.write(a4=5); check("the others still write", len(o["a4"]) == 5, e)
with tempfile.TemporaryDirectory() as f:
    bits = lambda *v: "".join(struct.pack(">f", x).hex() for x in v); file = pathlib.Path(f) / "m.fire"
    file.write_text(f"# fires 4 9\npulse 1\ncircuit M\nadd 0 shared 1 1 {bits(1, 2)} {bits(3, 4)}\nend\n"); r = c.order(f"memory m {file}")
    if r["event"] == "error": check("a trained memory is read", False, r)
    else: a = c.order("forget m"); b = c.order(f"memory m {file}"); check("a trained memory leaves whole: its name can be used again", a["event"] == "forget" and b["event"] == "memory", b)
    c.order("stop a1"); check("and it opens an agent", c.order("open a1 from=m ids=1,2")["event"] == "open")
check("it closes", c.close() == ("closed", 0)); print("bad:", bad); sys.exit(bad > 0)
