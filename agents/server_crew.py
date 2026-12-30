"""The HTTP door of the Demiurge with several agents at once: chat and completion as OpenAI and llama.cpp speak them (server.py),
and up to AGENTS answers are written together. Only this computer reaches it. Needs jinja2.

MODEL=file.gguf PLUGIN=libdemiurge_gufo.so [PLUGIN_EXTRA=mtp=...,agents=4] [ENGINE=./dq_crew] [AGENTS=4] [MEMORIES=folder] [WEIGHTS_MARK=file] [PORT=8214] python server_crew.py

More than AGENTS: the others wait for a seat. A question may carry "agent": "name"; that name is what the routes below act on. The memories of a
named agent stay with it: each new question reads the text again, and they enter again just before the last thing said by the person.
  GET  /agents                               who is writing, and how much each made
  POST /insert {agent, memory, at}           the memory (MEMORIES/NAME.fire) enters that conversation; nothing is written in it. at: after so many tokens.
                                             An agent that is not writing now gets it in its next answer
  POST /note {text, agents, from, lang}      what one agent found goes into the others while they write: the text is read aside and what it leaves in the
                                             attention enters each of them. agents: default, all who write now but `from`. Nothing is trained
  POST /forget {agent, memory}               from the next answer on. No memory: all of them
  POST /hold {seconds}                       returns with no pass being made: the moment to change a weight (with live-weights). Goes on by itself after `seconds` (at most 30)
  POST /resume
Whoever writes in the weights changes the time of WEIGHTS_MARK: the notes are then read again with the new weights before they are used. A trained memory
(.fire) is not: it was made for the weights it knew.
What this engine does not do yet is refused, never ignored: temperature, logprobs, expert_map."""
import itertools, json, os, pathlib, queue, re, subprocess, sys, threading, time
from http.server import ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "demiurge_kit" / "panel")]  # tokenizer.py is the one of the panel.
os.environ.setdefault("PORT", "8214"); os.environ.setdefault("CONTEXT", "8192"); os.environ.setdefault("ENGINE", str(HERE / "dq_crew"))
import server
from server import Refused

PLUGIN, EXTRA, AGENTS = os.environ.get("PLUGIN", ""), os.environ.get("PLUGIN_EXTRA", ""), int(os.environ.get("AGENTS", 4))
MEMORIES = pathlib.Path(os.environ.get("MEMORIES", HERE / "circuits")); SLOTS, NOTE_MOST = 32, 400; GOOD = re.compile(r"[A-Za-z0-9_-]{1,40}")

FRAMES = dict(pt=("\n[Nota conferida pelo juiz: ", "]\n"), en=("\n[Note checked by the judge: ", "]\n"))

def read_mark():
    try: return os.stat(server.MARK).st_mtime_ns if server.MARK else 0
    except OSError: return 0

def check_name(name):
    if not isinstance(name, str) or not GOOD.fullmatch(name): raise Refused("a name has letters, digits, - and _, up to 40")
    return name

class CrewEngine(server.Engine):
    def __init__(self):
        super().__init__(); self.acks, self.writing, self.seats = queue.Queue(), {}, threading.Semaphore(AGENTS)
        self.guarding, self.notes, self.learned, self.kept, self.count, self.timer, self.hold_number = threading.Lock(), {}, set(), {}, itertools.count(1), None, 0; self.mark = read_mark()

    def start(self):
        self.process = subprocess.Popen([*server.ENGINE, "serve", "--port", str(server.PORT), "--model", server.MODEL, "--context", str(server.CONTEXT), "--engine", "gufo", "--agents", str(AGENTS), "--plugin", f"gufo={PLUGIN}" + (f",{EXTRA}" if EXTRA else "")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        first = json.loads(self.process.stdout.readline() or '{"event":"error","error":"the engine closed"}')
        if first["event"] != "ready": raise RuntimeError(first.get("error"))
        threading.Thread(target=self.listen, daemon=True).start(); self.state = "ready"

    def listen(self):
        """Takes each line of the engine to who waits for it: the order that was given, or the answer being written."""
        for text in self.process.stdout:
            try: e = json.loads(text); kind = e["event"]
            except (ValueError, KeyError, TypeError): print("not a line of the engine:", text[:200].rstrip(), file=sys.stderr); continue  # The libraries of the card may print there too.
            if kind == "dropped":  # A memory that did not go in: the agent writes on, and does not have it in the next answer.
                with self.guarding:
                    if e["memory"] in self.kept.get(e["agent"], []): self.kept[e["agent"]].remove(e["memory"])
                continue
            if kind in ("made", "inserted"):
                with self.guarding: one = self.writing.get(e["agent"])
                if one: one["events"].put(e)
            elif kind == "error" and "agent" in e:  # Its conversation was lost; the others write on.
                with self.guarding: one = self.writing.get(e["agent"])
                if one: one["events"].put(e)
            elif kind == "error" and "order" not in e: self.tell_all(e)  # A pass failed: everyone who was writing stopped.
            else: self.acks.put(e)
        e = dict(event="error", error="the engine closed: the edits of its memory are gone"); self.broken(e["error"]); self.tell_all(e); self.acks.put(e)

    def tell_all(self, e):
        with self.guarding: all = list(self.writing.values())
        for one in all: one["events"].put(e)

    def order(self, line):
        """One order at a time: the engine answers in the order they were given."""
        with self.lock:
            if self.state != "ready": raise RuntimeError(self.error or "the model is still loading")
            self.process.stdin.write(line + "\n"); self.process.stdin.flush(); e = self.acks.get()
        if e["event"] == "error": raise RuntimeError(e["error"])
        return e

    def learn(self, memory):
        if memory in self.notes: return
        file = MEMORIES / f"{memory}.fire"
        if not file.is_file(): raise Refused(f"there is no memory called {memory}")
        with LEARNING:
            if memory not in self.learned: self.order(f"memory {memory} {file.as_posix()}"); self.learned.add(memory)

    def refresh(self):
        """A weight changed: what a note leaves in the attention was made by the old ones. With NOTING held."""
        mark = read_mark()
        if mark == self.mark: return
        for name, ids in self.notes.items(): self.order(f"forget {name}"); self.order(f"note {name} ids={','.join(map(str, ids))}")
        self.mark = mark

    def find_turn(self, ids):
        """Where the last thing said by the person starts. 0: there is no such place."""
        start = self.tokenizer.ids.get("<|im_start|>"); user = self.tokenizer.encode("user")[:1]
        return next((i for i in range(len(ids) - 2, 0, -1) if ids[i] == start and ids[i + 1:i + 2] == user), 0)

    def read(self, name, ids, memories):
        """The text goes in; the memories enter before the last turn, which is where they were measured."""
        csv = lambda x: ",".join(map(str, x)); cut = self.find_turn(ids) if memories else 0
        if not memories: return self.order(f"open {name} ids={csv(ids)}")
        if cut: self.order(f"open {name} ids={csv(ids[:cut])}")
        elif memories[0] in self.notes: self.order(f"open {name} ids={csv(self.notes[memories[0]] + ids)}")  # Nothing before it: the note is just read first.
        else: self.order(f"open {name} from={memories[0]} ids={csv(ids)}")
        for m in memories[0 if cut else 1:]: self.order(f"insert {name} {m} way=aside")
        if cut: self.order(f"say {name} ids={csv(ids[cut:])}")

    def run(self, ids, q, limit, top):
        """The events of one answer, as in server.py. Several of these go on at the same time, one per thread."""
        if self.state != "ready": raise Refused("the model is still loading")
        if top or q.get("expert_map"): raise Refused("with several agents there are no logprobs nor expert_map yet")
        if float(q.get("temperature") or 0) > 0: raise Refused("with several agents only temperature 0 for now")
        if len(ids) + 1 > server.CONTEXT: raise Refused(f"the question has {len(ids)} tokens and the context is {server.CONTEXT}")
        name = check_name(q.get("agent") or f"agent-{next(self.count)}")
        with self.guarding:
            if name in self.writing: raise Refused(f"{name} is already writing")
            one = self.writing[name] = dict(events=queue.Queue(), made=0, open=False)
        seated = opened = False
        try:
            self.seats.acquire(); seated = True; began = time.time()
            with NOTING:  # From here to the end of the reading, no note leaves and none is made again.
                self.refresh()
                with self.guarding: memories = list(self.kept.get(name, []))
                room = server.CONTEXT - len(ids) - sum(len(self.notes.get(m, range(SLOTS))) for m in memories)
                if room < 1: raise Refused("the question and the memories do not fit in the context")
                opened = True; self.read(name, ids, memories)
            read = time.time() - began
            yield dict(event="start", held=0); began = time.time(); self.order(f"go {name} generate={max(1, min(limit, room))}"); one["open"] = True
            while True:
                e = one["events"].get()
                if e["event"] == "error": raise RuntimeError(e["error"])
                if e["event"] == "inserted": continue
                for i in e["ids"]: one["made"] += 1; yield dict(event="token", id=i)
                if "end" in e:
                    if e["end"] == "stop" and (not e["ids"] or e["ids"][-1] not in self.stops): yield dict(event="token", id=self.stops[0])
                    yield dict(event="end", reason=e["end"], read_seconds=read, seconds=time.time() - began); return
        finally:
            one["open"] = False
            if opened and self.state == "ready":
                try: self.order(f"stop {name}")
                except RuntimeError: pass  # It never opened.
            with self.guarding: del self.writing[name]
            if seated: self.seats.release()

    def insert(self, q):
        name, memory, at = check_name(q.get("agent")), check_name(q.get("memory")), q.get("at"); self.learn(memory)
        with self.guarding:
            one = self.writing.get(name); kept = self.kept.setdefault(name, [])
            if memory in kept: raise Refused(f"{name} already has {memory}")
            if one and not one["open"]: raise Refused(f"{name} is still reading")
            kept.append(memory)  # Before the order: the engine may answer that it did not go in.
            if not one: return dict(seconds=0, when="next answer")
        try: e = self.order(f"insert {name} {memory} way=aside" + (f" at={int(at)}" if at is not None else ""))
        except RuntimeError as x:
            with self.guarding:
                if memory in kept: kept.remove(memory)
            if "does not fit" in str(x): raise Refused(str(x))
            raise
        return dict(e, when="now")

    def note(self, q):
        text, lang, giver = q.get("text"), q.get("lang", "en"), q.get("from")
        if not isinstance(text, str) or not text.strip(): raise Refused("text is empty")
        if lang not in FRAMES: raise Refused("lang is pt or en")
        with self.guarding: agents = q.get("agents") or [n for n, a in self.writing.items() if a["open"] and n != giver]
        if not isinstance(agents, list) or not agents: raise Refused("nobody to give it to")
        for n in agents: check_name(n)
        ids = [i for part in (FRAMES[lang][0], text.strip(), FRAMES[lang][1]) for i in self.tokenizer.encode(part)]
        if len(ids) > NOTE_MOST: raise Refused(f"a note goes up to {NOTE_MOST} tokens and this one has {len(ids)}")
        self.refresh(); name = f"note-{next(self.count)}"; e = self.order(f"note {name} ids={','.join(map(str, ids))}"); self.notes[name] = ids; given = {}
        for n in agents:
            try: given[n] = self.insert(dict(agent=n, memory=name))["when"]
            except (Refused, RuntimeError) as x: given[n] = f"no: {x}"
        self.sweep(); return dict(seconds=e["seconds"], note=name, tokens=len(ids), given=given)

    def sweep(self):
        """A note that no agent has any more leaves the engine."""
        with self.guarding: gone = [n for n in self.notes if not any(n in m for m in self.kept.values())]
        for n in gone:
            if self.notes.pop(n, None): self.order(f"forget {n}")

    def forget(self, q):
        name, memory = check_name(q.get("agent")), q.get("memory")
        with self.guarding:
            if memory not in (None, *self.kept.get(name, [])): raise Refused(f"{name} does not have {memory}")
            left = [m for m in self.kept.pop(name, []) if memory is not None and m != memory]
            if left: self.kept[name] = left
        self.sweep()

    def hold(self, seconds):
        """The answer of the engine means the last pass ended. A panel that dies while holding does not stop the agents for good."""
        with HOLDING:
            if self.timer: self.timer.cancel()
            self.hold_number += 1; number = self.hold_number; self.order("hold")
            self.timer = threading.Timer(min(30.0, max(0.1, seconds)), self.resume, [number]); self.timer.daemon = True; self.timer.start()

    def resume(self, number=None):
        with HOLDING:
            if number is not None and number != self.hold_number: return  # An old timer: someone else holds now.
            if self.timer: self.timer.cancel(); self.timer = None
            try: self.order("resume")
            except RuntimeError:
                if number is None: raise

LEARNING, HOLDING, NOTING = threading.Lock(), threading.Lock(), threading.Lock()  # NOTING: a note on its way to the agents is not swept.

def alone(act):
    def one(q):
        with NOTING: return act(q)
    return one

class Handler(server.Handler):
    def do_GET(self):
        if self.path != "/agents": return super().do_GET()
        if not self.ours(): return
        with server.engine.guarding: agents = [dict(name=n, writing=a["open"], made=a["made"], memories=server.engine.kept.get(n, [])) for n, a in server.engine.writing.items()]; kept = {n: list(m) for n, m in server.engine.kept.items()}
        self.reply(dict(most=AGENTS, agents=agents, memories=kept))

    def do_POST(self):
        mine = {"/insert": lambda q: server.engine.insert(q), "/note": alone(server.engine.note), "/forget": alone(server.engine.forget), "/hold": lambda q: server.engine.hold(float(q.get("seconds") or 10)), "/resume": lambda q: server.engine.resume()}
        if self.path not in mine: return super().do_POST()
        if not self.ours(): return
        size = int(self.headers.get("Content-Length") or 0)
        if size > 1 << 20: self.close_connection = True; return self.fail(413, "too large")
        try: e = mine[self.path](json.loads(self.rfile.read(size) or b"{}")); self.reply(dict(ok=True, **({k: e[k] for k in ("seconds", "when", "note", "tokens", "given") if k in e} if e else {})))
        except (Refused, ValueError, TypeError) as e: self.fail(400, str(e))
        except Exception as e: self.fail(500, f"{type(e).__name__}: {e}")

server.engine = CrewEngine()

def serve():
    server.BORN = int(time.time()); door = ThreadingHTTPServer(("127.0.0.1", server.PORT), Handler); door.daemon_threads = True
    server.signal.signal(server.signal.SIGTERM, lambda *a: sys.exit(0)); server.atexit.register(lambda: server.engine.process and server.engine.process.kill())
    def open_engine():
        try: server.engine.open()
        except Exception as e: server.engine.broken(e)
    threading.Thread(target=open_engine, daemon=True).start(); print(f"Demiurge, {AGENTS} agents: http://127.0.0.1:{server.PORT}  {server.NAME}", flush=True); door.serve_forever()

if __name__ == "__main__":
    if not server.MODEL or not PLUGIN: sys.exit(__doc__)
    serve()
