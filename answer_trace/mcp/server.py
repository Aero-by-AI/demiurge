"""MCP over stdio for the answer trace: which pieces of the model chose a word, and what happens without them.
Runs on the machine that has the model, next to dq_serve. Disk and CPU only; the model file is only read.

server.py ENGINE MODEL.gguf [--any-shape] [--no-tokenizer] [--idle SECONDS]
The engine opens with the first reading and closes after a time without orders: its memory is not held for nothing.
One order at a time in the whole machine (the file TRACE_LOCK): each session of Claude has a server of its own."""
import fcntl, json, os, pathlib, queue, subprocess, sys, threading, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
sys.path.append(str(HERE.parents[1] / "demiurge_kit" / "panel"))  # The tokenizer shipped with the panel; last, so that nothing of the panel hides a module of ours.
args = sys.argv[1:]; IDLE = float(args[args.index("--idle") + 1]) if "--idle" in args else 600
ENGINE, MODEL = args[0], args[1]; PLAIN = "--no-tokenizer" in args; EXTRA = ["--any-shape"] if "--any-shape" in args else []
LOCK = os.environ.get("TRACE_LOCK", "/tmp/answer-trace.lock")
KINDS = ["linear_head", "attention_head", "expert", "shared", "ple"]
PIECE = {"type": "string", "description": "KIND:LAYER:INDEX, as in expert:31:77. Kinds: linear_head, attention_head, expert, shared (index 0)."}
WORD = {"type": ["integer", "string"], "description": "A token id, or the text of exactly one token (a leading space counts)."}

TOOLS = [
    dict(name="trace_read", description="Reads a text and gives the 10 likeliest next words. Call first: the other tools work on the last text read. The same text again costs nothing.",
         inputSchema=dict(type="object", properties=dict(
             text=dict(type="string", description="The question, or the plain text when chat is false."),
             answer=dict(type="string", description="With chat: the beginning of the answer, already said. The next word comes after it."),
             chat=dict(type="boolean", description="Default true: puts the text in the model's conversation format, with thinking off."),
             ids=dict(type="array", items=dict(type="integer"), description="Token ids, in place of text."))), annotations=dict(readOnlyHint=True)),
    dict(name="trace_word", description="Which pieces made word A beat word B at the end of the text read. 'direct' is the push of the piece's own write (last word only); 'path' counts what passed through later pieces. Pushes are credits with every gate, route and attention weight held as it was: they pick suspects, they do not prove a cause. Pieces of different layers must not be added together. Test the suspects with trace_test.",
         inputSchema=dict(type="object", properties=dict(a=WORD, b=WORD, top=dict(type="integer", minimum=1, maximum=400, description="Pieces listed, the largest pushes first. Default 20."),
             only_last=dict(type="boolean", description="Only pieces of the last word: the ones trace_test can take out. Default false."), kind=dict(type="string", enum=KINDS))), annotations=dict(readOnlyHint=True)),
    dict(name="trace_test", description="Takes pieces out of the last word, with everything after them free to react: all together, each alone, each alone with the push of all of them, and 5 draws of pieces of the same kind, near layers and near size. A piece matters when the distance falls more than in the draws. Nothing is written to the model.",
         inputSchema=dict(type="object", required=["pieces"], properties=dict(pieces=dict(type="array", items=PIECE, minItems=1, maxItems=64), a=WORD, b=WORD, seed=dict(type="integer", minimum=0, description="Of the draws. Default 1."))), annotations=dict(readOnlyHint=True)),
    dict(name="trace_status", description="The model, whether the engine is open, the text read, the free memory and the load of the machine. close=true closes the engine and gives its memory back.",
         inputSchema=dict(type="object", properties=dict(close=dict(type="boolean"))), annotations=dict(readOnlyHint=True)),
]

class Problem(Exception): pass

def get_free():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"): return int(line.split()[1]) * 1024
    return 0

class Engine:
    def __init__(self): self.process = None; self.ready = {}; self.used = 0; self.lock = threading.RLock()
    def is_open(self): return self.process is not None and self.process.poll() is None
    def close(self):
        with self.lock:
            if self.process:
                self.process.kill(); self.process.wait()
                for pipe in (self.process.stdin, self.process.stdout):
                    try: pipe.close()
                    except OSError: pass
            self.process = None
    def open(self):
        self.close()
        cores = os.environ.get("OMP_NUM_THREADS") or str(len(os.sched_getaffinity(0)))
        self.process = subprocess.Popen(["nice", "-n", "10", ENGINE, MODEL, *EXTRA], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, "OMP_NUM_THREADS": cores, "GOMP_SPINCOUNT": "2000"})
        self.lines = queue.Queue(); threading.Thread(target=self.listen, args=(self.process, self.lines), daemon=True).start()
        self.ready = self.next(60)
        if self.ready["event"] != "ready": self.close(); raise Problem(self.ready.get("error", "the engine did not open"))
    def listen(self, process, lines):
        try:
            for line in process.stdout: lines.put(line)
        except (OSError, ValueError): pass
        lines.put(None)
    def next(self, seconds):
        try: line = self.lines.get(timeout=max(.01, seconds))
        except queue.Empty: self.close(); raise Problem("the engine took too long and was closed; read the text again")
        if line is None: self.close(); raise Problem("the engine closed in the middle (memory is the usual cause); read the text again")
        return json.loads(line)
    def ask(self, order, seconds):
        with self.lock, open(LOCK, "w") as turn:
            try: fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: raise Problem("another session is using the trace on this machine now; try again in a minute")
            self.used = time.time(); self.process.stdin.write(order + "\n"); self.process.stdin.flush(); end, out = time.time() + seconds, []
            while True:
                x = self.next(end - time.time())
                if x["event"] == "error": raise Problem(x["error"])
                self.used = time.time()
                if x["event"] == "done": return out
                out.append(x)
    def watch(self):
        while True:
            time.sleep(min(5, IDLE / 4))
            if self.is_open() and self.lock.acquire(blocking=False):
                try:
                    if time.time() - self.used > IDLE: self.close()
                finally: self.lock.release()

engine, tokenizer, reading = Engine(), None, {}

def get_tokenizer():
    global tokenizer
    if PLAIN: return None
    if tokenizer is None:
        from tokenizer import Tokenizer
        tokenizer = Tokenizer(MODEL)
    return tokenizer

def show(token):
    t = get_tokenizer()
    return None if t is None else t.get_bytes(token).decode("utf-8", "replace")

def pick(word, name):
    if word is None: return -1
    if isinstance(word, int) and not isinstance(word, bool): return word
    t = get_tokenizer()
    if t is None: raise Problem(f"{name}: this model has no tokenizer here; give the token id")
    ids = t.encode(str(word))
    if len(ids) != 1: raise Problem(f"{name}: {word!r} is {len(ids)} tokens, {[show(i) for i in ids]}; one is needed. Often it is the one with a leading space")
    return ids[0]

def pick_pair(a, b):
    a, b = pick(a, "a"), pick(b, "b")
    if (a < 0) != (b < 0): raise Problem("give both a and b, or neither (then: the first choice against the second)")
    if a >= 0 and a == b: raise Problem("a and b are the same word")
    return a, b

def need_text():
    if not reading: raise Problem("no text read: call trace_read first")
    if not engine.is_open(): read_ids(reading["ids"])  # It closed for being idle.

def read_ids(ids):
    if not engine.is_open(): engine.open()
    r = engine.ready; size = len(ids) * (r["word_bytes"] + len(ids) * r["word_bytes_by_word"] // 2)
    held = len(reading.get("ids", [])) * r["word_bytes"]
    if reading.get("ids") != ids and size > .6 * (get_free() + held): raise Problem(f"{len(ids)} words need {size / 1e9:.1f} GB of notes and {get_free() / 1e9:.1f} GB are free; use a shorter text")
    reading.clear(); out = engine.ask("read " + " ".join(map(str, ids)), 900)[0]; reading["ids"] = ids
    return out

def trace_read(text=None, answer="", chat=True, ids=None):
    if (text is None) == (ids is None): raise Problem("give text or ids, one of them")
    if ids is None:
        t = get_tokenizer()
        if t is None: raise Problem("this model has no tokenizer here; give ids")
        if chat:
            mark = [t.ids[x] for x in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")]; line = t.encode("\n")
            ids = [mark[0], *t.encode("system\nReasoning effort is set to off."), mark[1], *line, mark[0], *t.encode("user\n" + text), mark[1], *line, mark[0], *t.encode("assistant\n"), mark[2], mark[3], *t.encode(answer)]
        elif answer: raise Problem("answer goes with chat; without it, put everything in text")
        else: ids = t.encode(text)
    if not ids or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids): raise Problem("the text is empty, or ids are not whole numbers")
    x = read_ids(list(ids))
    return dict(words=x["words"], seconds=x["seconds"], already_read=x["again"], notes_mb=x["record_mb"], next_words=[dict(id=i, word=show(i), score=s, chance=p) for i, s, p in x["choices"]])

def name_word(position): return dict(position=position, id=reading["ids"][position], word=show(reading["ids"][position]))

def trace_word(a=None, b=None, top=20, only_last=False, kind=None):
    pair = pick_pair(a, b); need_text(); *pieces, end = engine.ask("trace %d %d %d" % (*pair, 0 if only_last or kind else top), 900); last = len(reading["ids"]) - 1
    if only_last: pieces = [p for p in pieces if p["word"] == last and p["kind"] != "ple"]
    if kind: pieces = [p for p in pieces if p["kind"] == kind]
    total = sum(end["strength"]) or 1; order = sorted(range(last + 1), key=lambda i: -end["strength"][i])
    listed = []
    for p in pieces[:top]:
        x = dict(piece=f"{p['kind']}:{p['layer']}:{p['index']}", path=p["path"])
        if p["word"] == last: x.update(direct=p.get("direct"), size=p.get("size"), at="last word")
        else: x.update(at=name_word(p["word"]))
        listed.append(x)
    return dict(a=dict(id=end["a"], word=show(end["a"])), b=dict(id=end["b"], word=show(end["b"])), distance=end["margin"], sum_closed=end["closed"],
        gaps=dict(direct=end["direct_gap"], direct_allowed=end["direct_allowed"], path=end["path_gap"], path_allowed=end["path_allowed"]), seconds=end["seconds"], pieces_in_all=end["pieces"], pieces=listed,
        strength_by_word=[dict(name_word(i), share=round(end["strength"][i] / total, 4)) for i in order[:10]],
        note=None if end["closed"] else "THE SUM DID NOT CLOSE: do not use these numbers")

def trace_test(pieces, a=None, b=None, seed=1):
    pair = pick_pair(a, b); need_text()
    if any(c.isspace() for p in pieces for c in p): raise Problem("a piece is written KIND:LAYER:INDEX, without spaces")
    lines = engine.ask("test %d %d %d %s" % (*pair, seed, " ".join(pieces)), 900); end = lines[-1]; knocks = [x for x in lines if x["event"] == "knock"]; before = end["margin"]
    def tell(k): return dict(distance=k["margin"], fall=before - k["margin"], word_now=dict(id=k["winner"], word=show(k["winner"])), route_changes=k["route_changes"], **({"left_out_by_the_new_route": k["absent"]} if k["absent"] else {}))
    get = lambda test: [k for k in knocks if k["test"] == test]
    draws = [dict(tell(k), pieces=[f"{p[0]}:{p[1]}:{p[2]}" for p in d["pieces"]], far_in_size=d["far_sizes"], without_a_pair=d["missing"]) for d, k in zip([x for x in lines if x["event"] == "draw"], get("draw"))]
    falls = sorted(d["fall"] for d in draws); together = tell(get("together")[0]); same = get("zero")[0]["margin"] == before
    return dict(a=dict(id=end["a"], word=show(end["a"])), b=dict(id=end["b"], word=show(end["b"])), distance=before, unchanged_when_nothing_is_taken=same, together=together,
        draws=draws, middle_draw_fall=falls[len(falls) // 2], more_than_every_draw=together["fall"] > falls[-1],
        alone=[dict(piece=p, **tell(k)) for p, k in zip(pieces, get("alone"))],
        alone_with_the_push_of_all=[dict(piece=p, times=k["amount"], inverted=k["amount"] > 1, **tell(k)) for p, k in zip(pieces, get("equal_push"))], seconds=end["seconds"],
        note="Taking a piece out more than once turns it around: that measures push, not absence. Above 4 times it says little.")

def trace_status(close=False):
    if close: engine.close()
    return dict(model=pathlib.Path(MODEL).name, engine="open" if engine.is_open() else "closed", words_read=len(reading.get("ids", [])), free_gb=round(get_free() / 1e9, 1), load=os.getloadavg()[0], cores=os.cpu_count(), closes_after_idle_seconds=IDLE)

CALLS = dict(trace_read=trace_read, trace_word=trace_word, trace_test=trace_test, trace_status=trace_status)

def check(schema, given):
    """The part of JSON Schema the tools use."""
    if not isinstance(given, dict): raise Problem("arguments must be an object")
    types = dict(string=str, integer=int, boolean=bool, array=list)
    def fits(value, s, name):
        kinds = [s["type"]] if isinstance(s.get("type"), str) else s.get("type", [])
        if not any(isinstance(value, types[k]) and (k == "boolean" or not isinstance(value, bool)) for k in kinds): raise Problem(f"{name} must be {' or '.join(kinds)}")
        if "enum" in s and value not in s["enum"]: raise Problem(f"{name} must be one of {s['enum']}")
        if isinstance(value, int) and not isinstance(value, bool) and not s.get("minimum", -1 << 62) <= value <= s.get("maximum", 1 << 62): raise Problem(f"{name} is out of range")
        if isinstance(value, list):
            if not s.get("minItems", 0) <= len(value) <= s.get("maxItems", 1 << 30): raise Problem(f"{name} has too few or too many items")
            for v in value: fits(v, s["items"], name)
    for name in schema.get("required", []):
        if name not in given: raise Problem(f"{name} is missing")
    for name, value in given.items():
        if name not in schema["properties"]: raise Problem(f"unknown argument {name}")
        fits(value, schema["properties"][name], name)

def answer(message):
    method, given = message.get("method"), message.get("params") or {}
    if method == "initialize":
        return dict(protocolVersion=given.get("protocolVersion", "2025-06-18"), capabilities=dict(tools={}), serverInfo=dict(name="answer-trace", version="0.1.0"),
            instructions="Finds which pieces of the model chose a word. Order: trace_read, trace_word (suspects), trace_test (against draws). A push is not a cause: only trace_test takes the piece out, and only from the last word. A new text takes the whole processor and the disk for seconds to minutes: first see in trace_status that the load is low, and that no other session is measuring time on that machine.")
    if method == "ping": return {}
    if method == "tools/list": return dict(tools=TOOLS)
    if method == "tools/call":
        name = given.get("name"); tool = next((t for t in TOOLS if t["name"] == name), None)
        if tool is None: return None
        try: given = given.get("arguments") or {}; check(tool["inputSchema"], given); out, bad = CALLS[name](**given), False
        except Problem as e: out, bad = dict(error=str(e)), True
        except Exception as e: engine.close(); out, bad = dict(error=f"{type(e).__name__}: {e}"), True
        return dict(content=[dict(type="text", text=json.dumps(out, ensure_ascii=False))], isError=bad)
    return None

def main():
    threading.Thread(target=engine.watch, daemon=True).start()
    for line in sys.stdin.buffer:
        if not line.strip(): continue
        try: message = json.loads(line)
        except ValueError: reply = dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="not JSON"))
        else:
            if not isinstance(message, dict): reply = dict(jsonrpc="2.0", id=None, error=dict(code=-32600, message="not a request"))
            elif "id" not in message: continue
            else:
                out = answer(message); reply = dict(jsonrpc="2.0", id=message["id"], **(dict(result=out) if out is not None else dict(error=dict(code=-32601, message="unknown method or tool"))))
        sys.stdout.write(json.dumps(reply) + "\n"); sys.stdout.flush()

try: main()
finally: engine.close()
