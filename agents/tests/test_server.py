"""The door with the fake engine: no model, no card."""
import json, os, pathlib, sys, threading, time, urllib.error, urllib.request
from unittest import mock  # jinja2 only writes the chat template, which is not tested here.
j = mock.MagicMock(); j.ext.Extension = object; j.TemplateError = type("TemplateError", (Exception,), {})
if not __import__("importlib.util").util.find_spec("jinja2"): sys.modules.update({"jinja2": j, "jinja2.ext": j.ext, "jinja2.sandbox": j.sandbox})
H = pathlib.Path(__file__).resolve().parent; P = 18214
import tempfile; MARK = os.path.join(tempfile.mkdtemp(), "mark"); open(MARK, "w").close(); FOLDER = pathlib.Path(tempfile.mkdtemp()); [(FOLDER / f"{n}.fire").touch() for n in ("boat", "school")]
os.environ.update(MEMORIES=str(FOLDER), WEIGHTS_MARK=MARK, MODEL="fake.gguf", PLUGIN="x", PORT=str(P), AGENTS="4", ENGINE="fake"); sys.path.insert(0, str(H.parent)); import server_crew as sc
s = sc.server; s.ENGINE = [sys.executable, str(H / "fake_crew.py")]
class Tok:
    ids = {"<|im_start|>": 7}
    def encode(self, t): return [8]
    def get_bytes(self, i): return b"%d " % i
s.Writer = type("W", (), dict(__init__=lambda self, t: None, add=lambda self, i: f"{i} ", end=lambda self: ""))
def opened(): e = s.engine; e.tokenizer, e.special, e.cut, e.stops = Tok(), {}, None, [9]; e.start()
s.engine.open = opened
s.signal.signal = lambda *a: None; threading.Thread(target=sc.serve, daemon=True).start()
def ask(path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{P}{path}", None if body is None else json.dumps(body).encode())
    try: return 200, json.load(urllib.request.urlopen(r, timeout=20))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def check(what, yes, more=""):
    print("ok  " if yes else "FAIL", what, more); global bad; bad += not yes
bad = 0
for _ in range(50):
    try:
        if ask("/health")[0] == 200: break
    except OSError: pass
    time.sleep(.1)
def many(n, k, **more):
    out = {}; ts = [threading.Thread(target=lambda i=i: out.__setitem__(i, ask("/completion", dict(prompt=[i * 10000], n_predict=k, temperature=0, agent=f"x{i}", **more)))) for i in range(1, n + 1)]
    [t.start() for t in ts]; return out, ts
right = lambda out, i, k: out[i][0] == 200 and out[i][1]["tokens"] == [i * 10000 + j for j in range(1, k + 1)]
out, ts = many(6, 60); time.sleep(.3); a = ask("/agents")[1]; [t.join() for t in ts]
check("6 asked, 4 write together, each gets its own", all(right(out, i, 60) for i in out) and sum(x["writing"] for x in a["agents"]) == 4, [x["writing"] for x in a["agents"]])
out, ts = many(4, 150); time.sleep(.4); check("insert", ask("/insert", dict(agent="x2", memory="boat"))[0] == 200)
check("no such memory refused", ask("/insert", dict(agent="x2", memory="none"))[0] == 400); check("path refused", ask("/insert", dict(agent="x2", memory="../x"))[0] == 400)
ask("/hold", dict(seconds=10)); time.sleep(.1); one = ask("/agents")[1]; time.sleep(.3); two = ask("/agents")[1]; check("held: nobody writes", one == two)
ask("/resume", {}); [t.join() for t in ts]; got = out[2][1]["tokens"]
check("the memory only in x2", all(right(out, i, 150) for i in (1, 3, 4)) and got[0] == 20001 and got[-1] == 21150)
one = lambda who, ids: ask("/completion", dict(prompt=ids, n_predict=3, temperature=0, agent=who))[1].get("tokens")
check("the next answer of x2 has it again, x3 does not", one("x2", [50, 51, 7, 8, 52]) == [1051, 1052, 1053] and one("x3", [50, 51, 7, 8, 52]) == [51, 52, 53])
check("no turn before: opens from the memory", one("x2", [50]) == [1051, 1052, 1053]); check("twice refused", ask("/insert", dict(agent="x2", memory="boat"))[0] == 400)
r = ask("/insert", dict(agent="new", memory="school"))[1]; check("put before talking", r["when"] == "next answer" and one("new", [50]) == [1051, 1052, 1053], r)
ask("/forget", dict(agent="x2")); check("forgotten", one("x2", [50]) == [51, 52, 53])
out, ts = many(4, 150); time.sleep(.4); r = ask("/note", dict(text="found it", **{"from": "x4"}))[1]; [t.join() for t in ts]
check("the judge gives a note to the other three", set(r["given"]) == {"x1", "x2", "x3"} and set(r["given"].values()) == {"now"} and all(out[i][1]["tokens"][-1] == i * 10000 + 1150 for i in (1, 2, 3)) and right(out, 4, 150), r)
orders = []; real = s.engine.order; s.engine.order = lambda l: orders.append(l.split()[0]) or real(l); os.utime(MARK, ns=(1, 1)); again = one("x1", [50, 51, 7, 8, 52]); first = list(orders); one("x1", [50, 51, 7, 8, 52]); s.engine.order = real
check("a weight changed: the note is read again, once", again == [1051, 1052, 1053] and first[:2] == ["forget", "note"] and orders.count("note") == 1, orders)
check("it stays in the next answer", one("x1", [50, 51, 7, 8, 52]) == [1051, 1052, 1053]); check("empty note refused", ask("/note", dict(text=" "))[0] == 400); check("nobody to give it to", ask("/note", dict(text="a"))[0] == 400)
[ask("/forget", dict(agent=a)) for a in ("x1", "x2", "x3")]; check("a note nobody has leaves the engine", not s.engine.notes and one("x1", [50, 51, 7, 8, 52]) == [51, 52, 53])
def three(**middle):  # x1 and x2 write as always, `odd` starts elsewhere.
    out = {}; put = lambda n, first: out.__setitem__(n, ask("/completion", dict(prompt=[first], n_predict=150, temperature=0, agent=n)))
    ts = [threading.Thread(target=put, args=a) for a in (("x1", 10000), ("x2", 20000), ("odd", middle["first"]))]; [t.start() for t in ts]; time.sleep(.4); r = ask("/insert", dict(agent="odd", memory="boat", **({"at": middle["at"]} if "at" in middle else {}))); [t.join() for t in ts]
    return out, r
calm = lambda out: all(out[n][0] == 200 and out[n][1]["tokens"][-1] == i * 10000 + 150 for i, n in ((1, "x1"), (2, "x2")))
out, r = three(first=660000); check("no room for the memory: refused, and nobody stops", r[0] == 400 and calm(out) and out["odd"][1]["tokens"][-1] == 660150 and not s.engine.kept.get("odd"), r)
out, r = three(first=660000, at=100); check("no room when its time comes: dropped, and nobody stops", r[0] == 200 and calm(out) and out["odd"][1]["tokens"][-1] == 660150 and not s.engine.kept.get("odd"), r)
out, r = three(first=770000); check("one conversation lost: only that agent stops", calm(out) and out["odd"][0] != 200, out["odd"]); ask("/forget", dict(agent="odd"))
out, ts = many(1, 80); time.sleep(.1); ask("/hold", dict(seconds=.5)); [t.join() for t in ts]; check("hold ends by itself", right(out, 1, 80))
check("temperature refused", ask("/completion", dict(prompt=[1], temperature=1))[0] == 400); check("logprobs refused", ask("/completion", dict(prompt=[1], n_probs=3, temperature=0))[0] == 400)
import http.client; c = http.client.HTTPConnection("127.0.0.1", P); c.request("POST", "/completion", json.dumps(dict(prompt=[5], n_predict=5000, temperature=0, stream=True, agent="left"))); c.getresponse().read(20); c.sock and c.sock.close(); c.close()
time.sleep(1.5); check("who left frees the seat", ask("/agents")[1]["agents"] == [], ask("/agents")[1]["agents"])
s.engine.process.kill(); s.engine.process.wait(); print("bad:", bad); sys.stdout.flush(); os._exit(bad)
