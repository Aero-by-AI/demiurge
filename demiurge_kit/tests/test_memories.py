"""The memories of the panel, with an engine that only pretends: no model is needed. test_memories.py [PORT]     PORT: leaves the page open there for 4 minutes, to look at it."""
import json, os, pathlib, re, shutil, sys, tempfile, threading, time
sys.dont_write_bytecode = True; H = pathlib.Path(__file__).resolve().parent; T = pathlib.Path(tempfile.mkdtemp(prefix="demiurge-memories-")); M = T / "memory"; M.mkdir(); (T / "circuits").mkdir(); sys.path.insert(0, str(H.parent / "panel"))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 0; sys.argv = ["server.py", str(PORT or 8210)]; os.environ.update(FAKE=str(T), CONTEXT="8192", TAIL="512", MOST_MEMORIES="2", WARM="1")
import engine, server
class Words:
    ids = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
    def __init__(self, *_): pass
    def encode(self, s): return [1000 + ord(c) for c in s]
    def decode(self, ids): return "1|What is the blue boat called?|What is the name of the boat?|Which name has the boat?|Aurora." if 900 in ids else ""
class Plain:
    def __init__(self, *_): pass
    def add(self, i): return "x"
    def end(self): return ""
server.Tokenizer, server.Writer, server.Chat.cutter = Words, Plain, Words(); server.ROOT = engine.ROOT = T; server.SAVED, server.MEMORIES, server.CIRCUITS = T / "conversation.json", M, T / "circuits"
FIRE = "PSM\nx\n# fires 32 32\n"; talk = list(range(5000, 6000)); S = list(range(32, 64)); bad = []; good = 0; shown = []
def check(what, ok):
    global good; good += bool(ok); bad.extend([] if ok else [what]); print("ok   " if ok else "FAIL ", what, flush=True)
def ready(c):
    for _ in range(300):
        if c.state == "ready": return
        time.sleep(.05)
    raise SystemExit("FAIL: never ready")
def orders(): f = T / "orders.txt"; t = f.read_text() if f.exists() else ""; f.unlink(missing_ok=True); return t.splitlines()
def real(): return json.loads((T / "state.json").read_text())
def do(c, text): p = c.send(text); ready(c); shown.extend([p or "", c.messages[-1]["text"] if c.messages else ""]); return p, orders()
def new(): c = server.Chat(); c.model, c.program = "none", [sys.executable, "-B", str(H / "fake_engine.py")]; c.open(); return c
def end(c): c.engine.kill(); c.engine.wait()
def keep(name, **note): (M / f"{name}.fire").write_text(FIRE); note and (M / f"{name}.json").write_text(json.dumps(note))
clean = lambda o: not any("WRONG" in x for x in o); fact = dict(asks=["a", "b", "c", "d"], answer="of the boat"); last = lambda c: c.messages[-1]
def look():
    """Only the page, with some memories."""
    from http.server import ThreadingHTTPServer
    for n in ("boat", "school", "bakery", "sleep/1229-005930"): (M / "sleep").mkdir(exist_ok=True); keep(n)
    server.chat = new(); h = ThreadingHTTPServer(("127.0.0.1", PORT), server.Handler); h.daemon_threads = True; threading.Timer(240, h.shutdown).start(); print("open", flush=True); h.serve_forever(); end(server.chat)

def run():
    c = new(); first = c.first; n = len(first); keep("person", system=True, tail=talk); keep("text")
    # ---- The end of the conversation, for the linear memory
    p, o = do(c, "/remember person"); check("the end is read, kept, the circuit fires, the system turn, and the kept one is put", o == ["eject", "eject", f"ask 1 held 0 of {n + 512} ssm read {n + 512}", f"ssm keep read {n + 512}", "fire person", f"ask 1 held 32 of {n + 32} ssm symbols", f"ssm put end {n + 512}"])
    check("the context has only the symbols and the system turn", c.ids == S + first == real()["held"]); check("only the last 512 tokens", c.memory["tail"] == talk[-512:]); check("the page does not get them", "tail" not in c.show()["memory"]); check("the notice tells", "linear memory" in last(c)["text"])
    p, o = do(c, "who are you?"); check("a question does not fire again", len(o) == 1 and f"held {n + 32}" in o[0] and "ssm end" in o[0])
    end(c); p, o = do(c, "and now?"); check("the engine closed: all is made again", o[-2].startswith("ssm put") and f"held {n + 32} of" in o[-1] and clean(o) and not last(c).get("error"))
    end(c); c = new(); o = orders(); check("opened again in the middle", "fire person" in o and real()["ssm"].startswith("end") and real()["held"] == c.ids and clean(o))
    do(c, "/remember person"); end(c); c = new(); o = orders(); check("opened again right after: the symbols are not read as words", clean(o) and real()["ssm"].startswith("end") and real()["held"] == c.ids)
    was = list(c.ids); (T / "refuse").touch(); do(c, "/remember person"); check("the engine refuses: told, and what was there stays", last(c)["wrong"] and c.ids == was and c.inside() == ["person"]); (T / "refuse").unlink()
    p, o = do(c, "/remember text"); check("a memory of a text: the circuit alone", o == ["eject", "fire text"] and c.ids == S); do(c, "/forget"); check("no memory", c.memory is None and not c.ids)
    for q in ("hi, the boat is called Aurora", "keep that"): do(c, q)
    said = c.ids[n:]; p, o = do(c, "sleep"); name = c.asleep["name"]; check("asleep", c.asleep and not c.ids and "kindle" in o)
    p, o = do(c, "wake up"); check("awake, with the end of the conversation", c.memory["tail"] == said[-512:] and real() == dict(held=S, ssm=f"end {n + len(said)}") and not c.asleep and not last(c)["wrong"])
    end(c); c = new(); o = orders(); check("opened again right after waking up", real()["held"] == c.ids == S and real()["ssm"].startswith("end") and clean(o))
    do(c, "and the boat?"); more = c.ids[32:]; time.sleep(1.1); do(c, "sleep"); do(c, "wake up"); check("a second sleep joins the two ends", c.memory["tail"] == (said + more)[-512:]); do(c, "/remember " + name); check("an older sleep, by name", c.memory["tail"] == said[-512:])
    # ---- A second memory
    keep("boat", facts=[fact]); keep("other"); do(c, "/forget"); check("add with none: refused", "no memory" in do(c, "/add boat")[0]); do(c, "/remember text"); do(c, "hi, all well?"); talked, count = list(c.ids), len(c.messages); at = len(talked)
    p, o = do(c, "/add boat"); check("it goes in at the end; nothing is fired or read again", p is None and not any(x.startswith("fire") for x in o) and f"add boat at {at} " in o[-1] and c.ids == talked + S == real()["held"] and clean(o)); check("the conversation stays on the page", len(c.messages) == count + 1 and not last(c)["wrong"])
    check("the page gets both and the limit", c.inside() == ["text", "boat"] and [m["name"] for m in c.show()["memory"]["added"]] == ["boat"] and c.show()["most"] == 2); check("its facts go to the next sleep", c.facts == [fact])
    check("twice, and a third: refused", "already in" in do(c, "/add boat")[0] and "already has 2" in do(c, "/add other")[0]); check("only one kind has to be the first", c.starts("person") and not c.starts("boat"))
    p, o = do(c, "and the boat?"); check("the question goes on", len(o) == 1 and f"held {at + 32} of" in o[0]); full = list(c.ids)
    end(c); p, o = do(c, "and now?"); check("the engine closed: both again, each in its place", clean(o) and [x.split()[0] for x in o] == ["fire", "ask", "add", "ask"] and f"add boat at {at} " in o[2] and real()["held"][:len(full)] == full and not last(c).get("error"))
    end(c); c = new(); o = orders(); check("opened again with both", clean(o) and real()["held"] == c.ids and any(f"add boat at {at} " in x for x in o))
    want = c.ids[32:at] + c.ids[at + 32:]; time.sleep(1.1); do(c, "sleep"); check("asleep with both", c.asleep and not last(c)["wrong"] and len(c.facts) == 2); p, o = do(c, "wake up"); check("the end has no symbols of either", clean(o) and c.memory["tail"] == want[-512:] and not set(c.memory["tail"]) & set(S))
    p, o = do(c, "/add other"); check("added right after waking up", clean(o) and c.ids == S + S == real()["held"] and real()["ssm"].startswith("end")); end(c); c = new(); o = orders(); check("opened again right after adding", clean(o) and real()["held"] == c.ids == S + S and real()["ssm"].startswith("end"))
    do(c, "/remember person"); p, o = do(c, "/somar boat"); check("after a system turn; the linear memory of the first stays; the older word works", clean(o) and c.ids == S + first + S == real()["held"] and "ssm end" in o[-1]); do(c, "/remember text"); check("that one as the second: refused", "only be the first" in do(c, "/add person")[0])
    do(c, "hi"); was = list(c.ids); (T / "refuse").touch(); do(c, "/add boat"); check("the engine refuses: told, and the conversation goes on", last(c)["wrong"] and c.ids == was and not c.memory.get("added")); (T / "refuse").unlink(); p, o = do(c, "go on?"); check("it goes on", clean(o) and not last(c).get("error"))
    do(c, "/add boat"); c.messages.append(dict(role="user", text="x")); end(c); c.restart(); orders(); time.sleep(1.1); p, o = do(c, "sleep"); check("the engine closed, then sleep right after adding", clean(o) and any(x.startswith("add boat") for x in o) and c.asleep); check("add while asleep: refused", "asleep" in do(c, "/add boat")[0])
    do(c, "/remember text"); do(c, "/add boat"); do(c, "/remember other"); check("remember starts again with one", c.inside() == ["other"] and c.ids == S); do(c, "/forget"); check("forget takes both", not c.inside() and not c.ids)
    server.TAIL = 0; p, o = do(c, "/remember person"); check("TAIL=0: the circuit alone", o == ["eject", "fire person"] and c.ids == S + first); end(c)
    check("nothing but English on the page", not re.search(r"[ãõçáéíóúâêô]|\b(não|ela|pesos|memoria|conversa|somar)\b", " ".join(shown)))

try: look() if PORT else run()
finally: shutil.rmtree(T, ignore_errors=True)
print("FAIL" if bad else "PASS", f"{good} of {good + len(bad)}"); sys.exit(bool(bad))
