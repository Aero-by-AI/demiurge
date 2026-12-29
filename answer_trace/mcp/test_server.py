"""The MCP on the tiny models, by its own protocol, against dq_trace and dq_knock. usage: test_server.py BUILD_DIR TINY_DIR [--planted NAME]"""
import fcntl, json, os, pathlib, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
BUILD, TINY = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); HERE = pathlib.Path(__file__).resolve().parent
ENV = dict(os.environ, OMP_NUM_THREADS="2")
class Client:
    def __init__(self, lock, *command): self.p = subprocess.Popen([str(c) for c in command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(ENV, TRACE_LOCK=lock)); self.n = 0
    def raw(self, line): self.p.stdin.write(line + b"\n"); self.p.stdin.flush(); return json.loads(self.p.stdout.readline())
    def send(self, method, **params): self.n += 1; x = self.raw(json.dumps(dict(jsonrpc="2.0", id=self.n, method=method, params=params)).encode()); assert x["id"] == self.n, x; return x
    def call(self, name, **a): r = self.send("tools/call", name=name, arguments=a)["result"]; return json.loads(r["content"][0]["text"]), r["isError"]
    def close(self): self.p.stdin.close(); return self.p.wait(10)
def lines(*c): return [json.loads(l) for l in subprocess.run([str(x) for x in c], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=ENV, timeout=60).stdout.splitlines()]
def is_near(x, y): return abs(x - y) <= 1e-8 * max(1, abs(x), abs(y))
def model(name):
    f = sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0]; ids = list(map(int, (TINY / f"{name}.tokens.txt").read_text().split())); wrong = []
    lock = f"{tempfile.gettempdir()}/trace-test-{name}.lock"; s = Client(lock, sys.executable, HERE / "server.py", BUILD / "dq_serve", f, "--any-shape", "--no-tokenizer", "--idle", "2")
    def expect(what, good): None if good else wrong.append(what)
    expect("protocol", s.send("initialize", protocolVersion="2025-06-18")["result"]["protocolVersion"] == "2025-06-18"); s.p.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
    expect("list", len(s.send("tools/list")["result"]["tools"]) == 4); expect("bad line", "error" in s.raw(b"{nonsense")); expect("bad method", "error" in s.send("nothing")); expect("bad tool", "error" in s.send("tools/call", name="x", arguments={}))
    expect("order", s.call("trace_word")[1] and s.call("trace_test", pieces=["shared:0:0"])[1])
    for a in (dict(), dict(text="x", ids=[1]), dict(text="x"), dict(ids=[]), dict(ids=[10 ** 9]), dict(ids=["1"]), dict(ids=[True]), dict(other=1)): expect(f"refusal {a}", s.call("trace_read", **a)[1])
    for take in (1, 17, 40, len(ids)):
        text = ids[:take]; r, bad = s.call("trace_read", ids=text); expect("read", not bad and r["words"] == take); expect("again", s.call("trace_read", ids=text)[0]["already_read"])
        (BUILD / f"mcp_{name}.txt").write_text(" ".join(map(str, text)))
        old = lines(BUILD / "dq_trace", f, BUILD / f"mcp_{name}.txt", "--any-shape", "--mode", "fast", "--path", "--top", 0); w, bad = s.call("trace_word", top=400)
        one = {(p["kind"], p["layer"], p["index"]): p for p in old if p["event"] == "piece"}; two = [p for p in old if p["event"] == "path_piece"][:400]
        expect("trace", not bad and w["sum_closed"] and w["distance"] == old[-1]["margin"] and (w["a"]["id"], w["b"]["id"]) == (old[-1]["a"], old[-1]["b"]) and len(w["pieces"]) == len(two))
        for x, y in zip(w["pieces"], two):
            at = take - 1 if x["at"] == "last word" else x["at"]["position"]; d = one.get((y["kind"], y["layer"], y["index"]))
            expect("piece", x["piece"] == f"{y['kind']}:{y['layer']}:{y['index']}" and at == y["word"] and x["path"] == y["credit"] and (at != take - 1 or x["direct"] == d["credit"]))
        ks = lines(BUILD / "dq_knock", f, BUILD / f"mcp_{name}.txt", "--any-shape", "--mode", "fast", "--seed", 7, "--least", 0); asked = next(x for x in ks if x["event"] == "list" and x["list"] == "direct")["pieces"]
        if asked:
            t, bad = s.call("trace_test", pieces=[f"{p[0]}:{p[1]}:{p[2]}" for p in asked], seed=7); k = [x for x in ks if x["event"] == "knock" and x["list"] == "direct"]; m = lambda n: [x["margin"] for x in k if x["test"] == n]
            expect("test", not bad and t["unchanged_when_nothing_is_taken"] and [t["together"]["distance"]] == m("together") and [x["distance"] for x in t["alone"]] == m("alone"))
            expect("test, equal push", all(is_near(x["distance"], y) for x, y in zip(t["alone_with_the_push_of_all"], m("equal_push")))); expect("fall", is_near(t["together"]["fall"], t["distance"] - t["together"]["distance"]) and len(t["draws"]) == 5)
            if take > 1: expect("draws of the same seed", [x["distance"] for x in t["draws"]] == [x["distance"] for x in s.call("trace_test", pieces=[f"{p[0]}:{p[1]}:{p[2]}" for p in asked], seed=7)[0]["draws"]])
        a, b = r["next_words"][2]["id"], r["next_words"][5]["id"]; w, bad = s.call("trace_word", a=a, b=b, only_last=True, top=400)
        expect("chosen words", not bad and w["a"]["id"] == a and is_near(w["distance"], r["next_words"][2]["score"] - r["next_words"][5]["score"]) or abs(w["distance"] - (r["next_words"][2]["score"] - r["next_words"][5]["score"])) < 1e-6)
        expect("only the last word", all(x["at"] == "last word" for x in w["pieces"]))
    for bad_call in (dict(a=3), dict(a=3, b=3), dict(a=3, b=10 ** 6), dict(top=0), dict(kind="x"), dict(a=" word", b=2)): expect(f"refusal {bad_call}", s.call("trace_word", **bad_call)[1])
    for bad_call in (dict(), dict(pieces=[]), dict(pieces=["expert:0:9999"]), dict(pieces=["shared:0:0", "shared:0:0"]), dict(pieces=["shared:0:0\nread 1"]), dict(pieces=["shared"])): expect(f"refusal {bad_call}", s.call("trace_test", **bad_call)[1])
    expect("still works", not s.call("trace_test", pieces=["shared:0:0"])[1]); before = s.call("trace_word")[0]["pieces"]
    with open(lock, "w") as other:
        fcntl.flock(other, fcntl.LOCK_EX); expect("waits its turn", "another session" in str(s.call("trace_test", pieces=["shared:0:0"])[0].get("error")))
    expect("works after the other", not s.call("trace_test", pieces=["shared:0:0"])[1])
    time.sleep(3.2); expect("idle", s.call("trace_status")[0]["engine"] == "closed"); expect("opens again alone", s.call("trace_word")[0]["pieces"] == before)
    expect("close", s.call("trace_status", close=True)[0]["engine"] == "closed"); s.call("trace_word"); expect("exit", s.close() == 0); time.sleep(.3)
    left = [p for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline") and b"dq_serve" in open(f"/proc/{p}/cmdline", "rb").read() and str(f).encode() in open(f"/proc/{p}/cmdline", "rb").read()]; expect(f"engine left open {left}", not left)
    return name, wrong
with ThreadPoolExecutor(4) as pool: done = list(pool.map(model, ("fused3", "split_ties", "allq8", "no_ple")))
for name, wrong in done: print(name, "ok" if not wrong else sorted(set(wrong))[:8])
sys.exit(any(w for _, w in done))
