"""The calculator, what the engine learned and the choice of the card inside the panel, with an engine that only pretends. test_calculator.py [PORT]     PORT: leaves the page open there for 4 minutes, to look at it."""
import json, os, pathlib, sys, tempfile, threading, time
sys.dont_write_bytecode = True; H = pathlib.Path(__file__).resolve().parent; T = pathlib.Path(tempfile.mkdtemp(prefix="demiurge-calculator-")); [(T / d).mkdir() for d in ("memory", "circuits")]; sys.path.insert(0, str(H.parent / "panel"))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 0; sys.argv = ["server.py", str(PORT or 8210)]; os.environ.update(FAKE=str(T), CONTEXT="4096", WARM="1", CACHE_GB="2")
import engine, server
class Words:
    ids = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
    def __init__(self, *_): pass
    def encode(self, s): return [1000 + ord(c) for c in s]
class Plain:
    def __init__(self, *_): pass
    def add(self, i): return "an answer that only pretends"
    def end(self): return ""
server.Tokenizer, server.Writer = Words, Plain; server.ROOT = engine.ROOT = T; server.SAVED, server.MEMORIES, server.CIRCUITS, server.SETTINGS = T / "conversation.json", T / "memory", T / "circuits", T / "settings.json"; PORT and setattr(server, "CALCULATOR", "2")
bad = 0; read = lambda ids: "".join(chr(i - 1000) if i >= 1000 else f"<{i}>" for i in ids if i != 900)
def check(what, ok, got=""):
    global bad; bad += not ok; print("ok   " if ok else "FAIL ", what, "" if ok else repr(got), flush=True)
def orders(): f = T / "orders.txt"; t = f.read_text() if f.exists() else ""; f.unlink(missing_ok=True); return t.splitlines()
def ready(c):
    for _ in range(200):
        if c.state == "ready": return
        time.sleep(.02)
    raise SystemExit("FAIL: never ready")
def do(c, text): p = c.send(text); ready(c); return p, orders()
def new(): c = server.Chat(); c.model, c.program = "none", [sys.executable, "-B", str(H / "fake_engine.py")]; c.open(); return c
def end(c): c.engine.kill(); c.engine.wait()
def look():
    from http.server import ThreadingHTTPServer
    server.chat = c = new(); [do(c, q) for q in ("Quanto é 13 x 17?", "Comprei 13 * 17 parafusos e perdi 21. Quantos sobraram?", "Nos vemos dia 31/12", "quanto é 10 dividido por 3?")]; h = ThreadingHTTPServer(("127.0.0.1", PORT), server.Handler); h.daemon_threads = True; threading.Timer(240, h.shutdown).start(); print("open", flush=True); h.serve_forever(); end(c)
def run():
    c = new(); orders(); first = len(c.first)
    p, o = do(c, "Quanto é 13 x 17?"); check("only a calculation: answered, and the engine gets no order", p is None and o == [] and c.messages[-1] == dict(role="assistant", text="221", source="math_calculator"))
    check("the talk keeps the question and the answer, as the model would have written it", read(c.ids[first:]) == "<1>user\nQuanto é 13 x 17?<2>\n<1>assistant\n<3><4>221<2>\n", read(c.ids[first:]))
    p, o = do(c, "e o dobro disso?"); check("the next message goes to the model with the calculation before it", len(o) == 1 and o[0].startswith("ask") and "221<2>" in read(c.ids) and c.messages[-1]["text"].startswith("an answer"))
    p, o = do(c, "A sala tem 12 vezes 8 lugares. Escreva um convite."); check("as it is installed: a longer message goes as it was written", len(o) == 1 and "calculated" not in c.messages[-2] and "Calculator" not in read(c.ids)); server.CALCULATOR = "2"
    p, o = do(c, "Comprei 13 * 17 parafusos e perdi 21. Quantos sobraram?"); m = c.messages[-2]; check("with more context: the model answers, with the result attached", len(o) == 1 and "sobraram?\n\n[Calculator: 13 * 17 = 221]<2>" in read(c.ids)); check("the page shows what the person wrote, and what was attached apart", m["text"].endswith("sobraram?") and m["calculated"] == "13 * 17 = 221")
    p, o = do(c, "Nos vemos dia 31/12"); check("in doubt: the model answers, nothing attached", len(o) == 1 and "calculated" not in c.messages[-2] and "31/12<2>" in read(c.ids))
    was = list(c.ids); end(c); c = new(); o = orders(); check("opened again: the same talk", c.ids == was and c.messages[1]["source"] == "math_calculator" and len(o) == 1)
    server.CALCULATOR = "0"; p, o = do(c, "Quanto é 13 x 17?"); check("CALCULATOR=0: all goes to the model, as before", len(o) == 1 and "source" not in c.messages[-1] and "Calculator" not in read(c.ids[len(was):])); server.CALCULATOR = "1"
    c.ids = [5000] * (4096 - 30); p = c.send("2 + 2"); check("no room: told, as before", "does not fit" in p);
    do(c, "/forget"); p, o = do(c, "/learned"); check("what was learned: told", p is None and o == ["learned"] and "3 places" in c.messages[-1]["text"], (p, o))
    p, o = do(c, "13 x 17 ="); check("then a calculation, with no order to the engine", o == [] and c.messages[-1]["text"] == "221", o)
    p, o = do(c, "/learned forget"); check("erasing goes to the engine", o == ["learned forget"], o); p, o = do(c, "/aprendizado apagar"); check("the older words work", o == ["learned forget"], o)
    (T / "circuits" / "old.circuit").write_text("pulse 1\n"); (T / "memory" / "kept.fire").write_text("PSM\n")
    p, o = do(c, "/stamp circuits/old.circuit"); check("a circuit gets the mark of this model", p is None and o == ["stamp circuits/old.circuit"] and "now says" in c.messages[-1]["text"], (p, o))
    p, o = do(c, "/stamp kept"); check("a memory too", o == ["stamp memory/kept.fire"] and "already said" in c.messages[-1]["text"], (p, o)); p, o = do(c, "/stamp ../x"); check("nothing outside the folders", "no circuit" in p and o == [], (p, o))
    for name, says in (("good", dict(doubt="", sharing=[])), ("doubtful", dict(doubt="never proved", sharing=["good"])), ("older", {})): (T / "circuits" / f"{name}.circuit").write_text(json.dumps(says))
    do(c, "/inject good"); text = c.messages[-1]["text"]; check("a circuit proved here goes in with nothing more to say", "Injected: good" in text and "proof" not in text and "undo" not in text, text)
    do(c, "/inject doubtful"); text = c.messages[-1]["text"]; check("one never proved goes in too, and the panel says it", "Injected: doubtful" in text and "No proof counts for it in this model (doubtful: never proved)." in text and "same layers as good:" in text, text)
    do(c, "/inject older"); text = c.messages[-1]["text"]; check("an engine from before says nothing of proofs", "Injected: older" in text and "proof" not in text, text); do(c, "/remove"); check("all out", "Removed: good, doubtful, older." in c.messages[-1]["text"], c.messages[-1]["text"])
    check("the experts go to the card", c.show()["expert_device"]["enabled"] is False and c.choose_device("gpu") is None and c.show()["expert_device"]["enabled"] is True and "Choose" in c.choose_device("x"))
    engine.close(c.engine); check("closed calmly", c.engine.poll() is not None); p, o = do(c, "5 + 5"); check("a calculation with the engine closed", c.messages[-1]["text"] == "10", o)
    p, o = do(c, "and now?"); check("the panel opens the engine again, with the same choice", c.messages[-1]["text"].startswith("an answer") and "10<2>" in read(c.ids) and c.show()["expert_device"]["enabled"] is True, (p, o)); end(c); print("FAILS:", bad); return bad
look() if PORT else sys.exit(bool(run()))
