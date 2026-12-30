"""The routes that server_crew.py stands on, in the format of OpenAI and llama.cpp: chat, completions, tokenize, the template of the model.
Run server_crew.py, not this."""
import atexit, json, os, pathlib, random, re, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2, jinja2.ext, jinja2.sandbox
from tokenizer import Tokenizer, Writer, read_keys

HERE = pathlib.Path(__file__).resolve().parent
MODEL, PORT = os.environ.get("MODEL", ""), int(os.environ.get("PORT", 8212))
CONTEXT, THREADS = int(os.environ.get("CONTEXT", 32768)), os.environ.get("THREADS", "16")
ENGINE = os.environ.get("ENGINE", str(HERE / "demiurge")).split()
EXTRA = os.environ.get("ENGINE_ARGS", "").split()
MARK = os.environ.get("WEIGHTS_MARK", "")
NAME = os.environ.get("NAME") or re.sub(r"(-Q\d\w*)?(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(MODEL)).lower() + "-demiurge"
EFFORTS = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}

class Refused(Exception): pass

class Generation(jinja2.ext.Extension):
    """{% generation %} only marks what is trained on: here it is its own body."""
    tags = {"generation"}
    def parse(self, parser):
        next(parser.stream); return parser.parse_statements(["name:endgeneration"], drop_needle=True)

class Engine:
    def __init__(self):
        self.lock, self.state, self.error = threading.Lock(), "loading", ""
        self.process = None

    def open(self):
        keys = read_keys(MODEL); self.tokenizer = t = Tokenizer(MODEL)
        self.special = {x: i for i, x in enumerate(t.tokens) if t.kinds[i] in (3, 4)}
        self.cut = re.compile("(" + "|".join(re.escape(x) for x in sorted(self.special, key=len, reverse=True)) + ")") if self.special else None
        self.stops = sorted({t.ids[x] for x in ("<|im_end|>", "<|endoftext|>") if x in t.ids} | {int(keys[k]) for k in ("tokenizer.ggml.eos_token_id",) if k in keys})
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
        def fail(text): raise Refused(text)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(keys["tokenizer.chat_template"]) if "tokenizer.chat_template" in keys else None
        self.start()

    def start(self):
        env = {**os.environ, "OMP_NUM_THREADS": THREADS, "GOMP_SPINCOUNT": "2000"}
        self.process = subprocess.Popen([*ENGINE, "serve", "--port", str(PORT), "--model", MODEL, "--context", str(CONTEXT), *EXTRA], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        first = json.loads(self.process.stdout.readline() or '{"event":"error","error":"the engine closed"}')
        if first["event"] != "ready": raise RuntimeError(first.get("error"))
        self.state = "ready"

    def encode(self, text):
        """Text with the control tokens of the model written in it."""
        out = []
        for part in self.cut.split(text) if self.cut else [text]:
            if part in self.special: out.append(self.special[part])
            elif part: out += self.tokenizer.encode(part)
        return out

    def guard(self, value):
        """A control token written by a person stays text: the bar of its name is swapped, and comes back in `encode_chat`."""
        if isinstance(value, str): return self.cut.sub(lambda m: "\ue000" + "\ue001".join(m[0]) + "\ue000", value) if self.cut else value
        if isinstance(value, list): return [self.guard(x) for x in value]
        if isinstance(value, dict): return {k: self.guard(v) for k, v in value.items()}
        return value

    def render(self, q):
        if self.template is None: raise Refused("this model has no chat template")
        messages = json.loads(json.dumps(q.get("messages") or []))
        if not messages: raise Refused("messages is empty")
        for m in messages:
            for call in m.get("tool_calls") or []:
                f = call.get("function") or {}
                if isinstance(f.get("arguments"), str): f["arguments"] = json.loads(f["arguments"] or "{}")
        how = dict(q.get("chat_template_kwargs") or {})
        if "enable_thinking" in how: effort = EFFORTS.get(str(how.get("reasoning_effort", "high")), "high") if how["enable_thinking"] else "off"
        else:
            asked = str(q.get("reasoning_effort") or how.get("reasoning_effort") or "high")
            if asked not in EFFORTS: raise Refused("reasoning_effort must be none, minimal, low, medium, high, xhigh or max")
            effort = EFFORTS[asked]
        text = self.template.render(messages=self.guard(messages), tools=self.guard(q.get("tools")) if q.get("tool_choice") != "none" else None, reasoning_effort=effort, add_generation_prompt=True)
        return text, effort != "off"

    def encode_chat(self, text):
        """The guarded names go through the tokenizer as plain text."""
        out, clean = [], lambda s: re.sub("\ue000(.*?)\ue000", lambda m: m[1].replace("\ue001", ""), s, flags=re.S)
        for part in self.cut.split(text) if self.cut else [text]:
            if part in self.special: out.append(self.special[part])
            elif part: out += self.tokenizer.encode(clean(part))
        return out

    def reuse(self, ids, q):
        """The words that turn on the reuse. The place worth keeping is where the last thing said by the person starts: what comes before is shared."""
        if not MARK or q.get("cache_prompt") is False: return ""
        try: mark = os.stat(MARK).st_mtime_ns
        except OSError: return ""
        start = self.tokenizer.ids.get("<|im_start|>"); user = self.tokenizer.encode("user")[:1]
        cut = next((i for i in range(len(ids) - 2, 0, -1) if ids[i] == start and ids[i + 1:i + 2] == user), 0)
        return f" reuse=1 mark={mark} cut={cut}"

    def run(self, ids, q, limit, top):
        """Yields the events of one answer. The lock is held until the end: closing the generator stops the engine."""
        if self.state != "ready": raise Refused("the model is still loading")
        if len(ids) + 1 > CONTEXT: raise Refused(f"the question has {len(ids)} tokens and the context is {CONTEXT}")
        limit = min(limit, CONTEXT - len(ids)); temp = float(q.get("temperature") if q.get("temperature") is not None else 1)
        seed = q.get("seed"); seed = int(seed) & (1 << 63) - 1 if seed is not None and int(seed) >= 0 else random.getrandbits(63)
        line = f"run generate={max(1, limit)} top={top} temp={temp} top_p={float(q.get('top_p') or 1)} top_k={max(0, int(q.get('top_k') or 0))} min_p={float(q.get('min_p') or 0)} seed={seed} routes={int(bool(q.get('expert_map')))} keep={int(q.get('cache_prompt') is True)}"
        with self.lock:
            done = False; line += self.reuse(ids, q)  # Looked at with the lock: an edit made while this one waited counts.
            try:
                if self.process.poll() is not None: raise OSError("the engine closed: the edits of its memory are gone")
                self.process.stdin.write(f"{line} stops={','.join(map(str, self.stops))} ids={','.join(map(str, ids))}\n"); self.process.stdin.flush()
                for text in self.process.stdout:
                    e = json.loads(text); done = e["event"] in ("end", "error")
                    if e["event"] == "error": raise RuntimeError(e["error"])
                    yield e
                    if done: return
                raise OSError("the engine closed in the middle of the answer")
            except OSError as e:
                done = True; self.broken(e); raise
            finally:
                if not done:  # Whoever asked left.
                    self.process.send_signal(signal.SIGUSR1)
                    for text in self.process.stdout:
                        if json.loads(text)["event"] in ("end", "error"): break

    def broken(self, e):
        """The edits died with the process: the whole service ends, systemd starts it again, and the panel sees a new load."""
        self.state, self.error = "broken", str(e); print("engine:", e, flush=True); threading.Timer(1, lambda: os._exit(1)).start()

engine = Engine()

class Split:
    """The tokens of an answer, into what was thought and what was said."""
    def __init__(self, thinking):
        t = engine.tokenizer; self.writer, self.thinking, self.end = Writer(t), thinking, t.ids.get("</think>"); self.thought = self.said = ""; self.reasoned = 0; self.fresh = True
    def add(self, token):
        """(kind, text) of what this token adds."""
        if token in engine.stops: return None, self.close()
        if self.thinking:
            self.reasoned += 1
            if token == self.end: rest = self.writer.end(); self.thinking = False; self.thought += rest; self.writer = Writer(engine.tokenizer); return "reasoning_content", rest
            text = self.writer.add(token); self.thought += text; return "reasoning_content", text
        text = self.writer.add(token)
        if self.fresh and self.reasoned: text = text.lstrip("\n")
        self.fresh = self.fresh and not text; self.said += text; return "content", text
    def close(self):
        rest = self.writer.end()
        if self.thinking: self.thought += rest
        else: self.said += rest
        return rest

def piece(token):
    b = engine.tokenizer.get_bytes(token); return b.decode("utf-8", "replace"), list(b)

def chance(event):
    def one(token, lp): text, b = piece(token); return dict(token=text, logprob=lp, bytes=b)
    return dict(one(event["id"], event["lp"]), top_logprobs=[one(i, lp) for i, lp in event["top"]])

def find_calls(text, tools):
    """The calls written in the answer, in the format of the template. A value is JSON unless the tool says it is text."""
    kinds = {(t.get("function") or t).get("name"): ((t.get("function") or t).get("parameters") or {}).get("properties") or {} for t in tools or []}; calls = []
    for body in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        f = re.search(r"<function=([^>\n]+)>(.*?)</function>", body, re.S)
        if not f: continue
        args = {}
        for name, value in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", f[2], re.S):
            args[name] = value
            if (kinds.get(f[1], {}).get(name) or {}).get("type", "string") != "string":
                try: args[name] = json.loads(value)
                except ValueError: pass
        calls.append(dict(id=f"call_{random.getrandbits(48):012x}", type="function", function=dict(name=f[1], arguments=json.dumps(args, ensure_ascii=False))))
    return calls, re.sub(r"\s*<tool_call>.*?</tool_call>", "", text, flags=re.S) if calls else text

def waiting(text, stops):
    """How many characters at the end of `text` may be the start of a stop sequence: they are not sent yet."""
    return max((n for s in stops for n in range(1, min(len(s), len(text) + 1)) if text.endswith(s[:n])), default=0)

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def reply(self, body, status=200):
        body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def fail(self, status, text): self.reply(dict(error=dict(message=text, code=status)), status)

    def ours(self):
        """A page of some site cannot use the browser of this computer to talk to the engine."""
        good = self.headers.get("Origin") is None and (self.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")
        if not good: self.close_connection = True; self.fail(403, "only this computer")
        return good

    def do_GET(self):
        if not self.ours(): return
        if self.path == "/health": self.reply(dict(status="ok") if engine.state == "ready" else dict(status=engine.state, error=engine.error), dict(ready=200, loading=503).get(engine.state, 500))
        elif self.path == "/v1/models": self.reply(dict(object="list", data=[dict(id=NAME, object="model", created=BORN, owned_by="demiurge", context_length=CONTEXT)]))
        else: self.fail(404, "no such route")

    def do_POST(self):
        if not self.ours(): return
        routes = {"/v1/chat/completions": self.chat, "/v1/completions": self.complete, "/completion": self.completion, "/tokenize": self.tokenize, "/apply-template": self.apply}
        size = int(self.headers.get("Content-Length") or 0)
        if size > 32 << 20: self.close_connection = True; return self.fail(413, "too large")
        body = self.rfile.read(size); self.begun = False
        if self.path not in routes: return self.fail(404, "no such route")
        if engine.state != "ready": return self.fail(503 if engine.state == "loading" else 500, "the model is still loading" if engine.state == "loading" else engine.error)
        try: routes[self.path](json.loads(body or b"{}"))
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
        except (Refused, ValueError, TypeError, KeyError, jinja2.TemplateError) as e: self.stumble(400, str(e))
        except Exception as e: self.stumble(500, f"{type(e).__name__}: {e}")

    def stumble(self, status, text):
        if not self.begun: return self.fail(status, text)
        self.close_connection = True; self.send(dict(error=dict(message=text, code=status)))  # The head already went out: the error goes as an event.

    def send(self, value):
        data = b"data: " + (value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()) + b"\n\n"
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n"); self.wfile.flush()

    def tokenize(self, q):
        ids = engine.encode(str(q.get("content") or ""))
        self.reply(dict(tokens=[dict(id=i, piece=piece(i)[0]) for i in ids] if q.get("with_pieces") else ids))

    def apply(self, q):
        text, _ = engine.render(q); self.reply(dict(prompt=re.sub("\ue000(.*?)\ue000", lambda m: m[1].replace("\ue001", ""), text, flags=re.S)))

    def usage(self, ids, made, end, split=None, held=0):
        rate = lambda n, s: n / s if s else 0.0
        return dict(prompt_tokens=len(ids), completion_tokens=made, total_tokens=len(ids) + made, completion_tokens_details=dict(reasoning_tokens=split.reasoned if split else 0),
                    prompt_tokens_details=dict(cached_tokens=held), prompt_tokens_per_second=rate(len(ids) - held, end["read_seconds"]), completion_tokens_per_second=rate(made, end["seconds"]))

    def chat(self, q):
        text, thinking = engine.render(q); ids = engine.encode_chat(text)
        if q.get("logprobs") and int(q.get("top_logprobs") or 0) > 1000: raise Refused("top_logprobs goes up to 1000")
        top = max(1, int(q.get("top_logprobs") or 0)) if q.get("logprobs") else 0
        limit = int(q.get("max_completion_tokens") or q.get("max_tokens") or CONTEXT); stops = q.get("stop") or []; stops = [stops] if isinstance(stops, str) else stops
        split, made, chances, told, routes, end, held = Split(thinking), 0, [], 0, None, None, 0  # chances: (where the token begins in what was said, its numbers).
        head = dict(id=f"chatcmpl-{random.getrandbits(64):016x}", created=int(time.time()), model=NAME); stream = bool(q.get("stream"))
        part = lambda delta, why=None, **more: self.send(dict(head, object="chat.completion.chunk", choices=[dict(index=0, delta=delta, finish_reason=why, **more)]))
        events = engine.run(ids, q, limit, top); hidden = bool(q.get("tools")) and q.get("tool_choice") != "none"; stopped, sent = False, 0
        try:
            for e in events:
                if e["event"] == "start": held = e.get("held", 0)
                if e["event"] == "start" and stream:
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); self.begun = True; part(dict(role="assistant"))
                elif e["event"] == "routes": routes = {k: e[k] for k in ("tokens", "k", "experts", "layers", "map")}
                elif e["event"] == "token":
                    last = e["id"] in engine.stops; made += not last; was = split.thinking; at = len(split.said); kind, new = split.add(e["id"]); due = []
                    if top and not was and not (stream and last): chances.append((at, chance(e)))
                    cut = min((split.said.find(s) for s in stops if s and s in split.said), default=-1)
                    if cut >= 0: split.said = split.said[:cut]; stopped = True; chances = [c for c in chances if c[0] < cut]  # A token that begins after the cut was not said.
                    if kind == "content":  # The numbers of a token go out with its text: while the text may be a stop sequence, they wait too.
                        upto = len(split.said) - (0 if stopped else waiting(split.said, stops)); new = split.said[sent:upto]; sent = max(sent, upto)
                        due = [] if hidden else [c[1] for c in chances[told:] if c[0] < upto]; told += len(due)  # With tools all waits for the end, the numbers too.
                    if stream and (kind == "reasoning_content" or kind and not hidden) and (new or due): part({kind: new}, **(dict(logprobs=dict(content=due)) if due else {}))
                    if stopped: break
                elif e["event"] == "end": end = e
        finally: events.close()
        if not stopped and end["reason"] != "stop": split.close()
        end = end or dict(reason="stop", read_seconds=0, seconds=0); why = "stop" if stopped or end["reason"] == "stop" else "length"
        calls, said = find_calls(split.said, q.get("tools")) if hidden else ([], split.said); usage = self.usage(ids, made, end, split, held)
        if calls: why = "tool_calls"
        if stream:
            rest = said if hidden else said[sent:]  # With tools the text waits for the end; without them, only what could still be a stop sequence.
            left = [c[1] for c in chances[told:]]
            if rest or left: part(dict(content=rest), **(dict(logprobs=dict(content=left)) if left else {}))
            for i, call in enumerate(calls): part(dict(tool_calls=[dict(call, index=i)]))
            part({}, why)
            if (q.get("stream_options") or {}).get("include_usage"): self.send(dict(head, object="chat.completion.chunk", choices=[], usage=usage))
            self.send(b"[DONE]"); self.wfile.write(b"0\r\n\r\n"); return
        message = dict(role="assistant", **(dict(reasoning_content=split.thought.strip()) if thinking else {}), content=said, **(dict(tool_calls=calls) if calls else {}))
        choice = dict(index=0, **(dict(logprobs=dict(content=[c[1] for c in chances])) if top else {}), message=message, finish_reason=why)
        self.reply(dict(head, object="chat.completion", choices=[choice], usage=usage, **(dict(expert_map=routes) if routes else {})))

    def plain(self, q, limit, top):
        """A text that goes on: (ids, tokens made, text, end)."""
        if q.get("stream"): raise Refused("this route does not stream: use /v1/chat/completions")
        prompt = q.get("prompt"); ids = [int(i) for i in prompt] if isinstance(prompt, list) else engine.encode(str(prompt or ""))
        if not ids: raise Refused("prompt is empty")
        events = [e for e in engine.run(ids, q, limit, top)]; tokens, writer = [e for e in events if e["event"] == "token"], Writer(engine.tokenizer)
        said = [e for e in tokens if e["id"] not in engine.stops]; self.held = next((e.get("held", 0) for e in events if e["event"] == "start"), 0)
        return ids, tokens, said, "".join(writer.add(e["id"]) for e in said) + writer.end(), events[-1]

    def complete(self, q):
        top = int(q.get("logprobs") or 0); ids, tokens, said, text, end = self.plain(q, int(q.get("max_tokens") or 16), top); offsets, at, writer = [], 0, Writer(engine.tokenizer)
        for e in tokens: offsets.append(at); at += 0 if e["id"] in engine.stops else len(writer.add(e["id"]))  # Counted in the text that goes out: half a character adds nothing until the rest comes.
        def best(e):
            out = {}
            for i, lp in e["top"]: out.setdefault(piece(i)[0], lp)  # Two tokens may be the same text (half a character): the likelier stays.
            return out
        lp = dict(tokens=[piece(e["id"])[0] for e in tokens], token_logprobs=[e["lp"] for e in tokens], top_logprobs=[best(e) for e in tokens], text_offset=offsets) if top else None
        self.reply(dict(id=f"cmpl-{random.getrandbits(48):012x}", object="text_completion", created=int(time.time()), model=NAME, choices=[dict(text=text, index=0, logprobs=lp, finish_reason="stop" if end["reason"] == "stop" else "length")], usage=self.usage(ids, len(said), end, held=self.held)))

    def tokens_out(self, q):
        """/completion with `stream`: the tokens as they are made. The first event says how many were already read."""
        prompt = q.get("prompt"); ids = [int(i) for i in prompt] if isinstance(prompt, list) else engine.encode(str(prompt or ""))
        if not ids: raise Refused("prompt is empty")
        limit = int(q.get("n_predict") or 128); events = engine.run(ids, q, limit if limit > 0 else CONTEXT, 0); writer, held = Writer(engine.tokenizer), 0
        try:
            for e in events:
                if e["event"] == "start":
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); self.begun = True
                    held = e.get("held", 0); self.send(dict(content="", tokens=[], stop=False, held=held))
                elif e["event"] == "token" and e["id"] not in engine.stops: self.send(dict(content=writer.add(e["id"]), tokens=[e["id"]], stop=False))
                elif e["event"] == "end": self.send(dict(content=writer.end(), tokens=[], stop=True, stopped_eos=e["reason"] == "stop", stopped_limit=e["reason"] != "stop", tokens_cached=held))
        finally: events.close()
        self.wfile.write(b"0\r\n\r\n")

    def completion(self, q):
        if q.get("stream"): return self.tokens_out(q)
        top, limit = int(q.get("n_probs") or 0), int(q.get("n_predict") or 128); ids, tokens, said, text, end = self.plain(q, limit if limit > 0 else CONTEXT, top); eos = end["reason"] == "stop"
        def one(i, lp): t, b = piece(i); return dict(id=i, token=t, bytes=b, logprob=lp)
        more = dict(completion_probabilities=[dict(one(e["id"], e["lp"]), top_logprobs=[one(*x) for x in e["top"]]) for e in tokens]) if top else {}
        self.reply(dict(content=text, tokens=[e["id"] for e in said], stop=True, stop_type="eos" if eos else "limit", stopped_eos=eos, stopped_limit=not eos, tokens_predicted=len(said), tokens_evaluated=len(ids), tokens_cached=self.held, **more))
