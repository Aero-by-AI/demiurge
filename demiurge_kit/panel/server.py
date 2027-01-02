"""The panel of the Demiurge: opens the engine, puts circuits in and out of the weights, and keeps the memories. server.py [PORT]"""
import atexit, json, os, pathlib, re, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import engine
from math_answer import math_answer, math_notes, write_notes
from tokenizer import Tokenizer, Writer

HERE, ROOT = pathlib.Path(__file__).resolve().parent, engine.ROOT
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8210
BIND, HOSTS = os.environ.get("BIND", "127.0.0.1"), os.environ.get("HOSTS", "").split()  # To serve other computers of the house: BIND=0.0.0.0 and HOSTS with the names they type.
CONTEXT, ANSWER = int(os.environ.get("CONTEXT", 32768)), 2048  # Tokens of the whole conversation, and of one answer at most.
TAIL = int(os.environ.get("TAIL", 512))  # Tokens of the end of a slept conversation read before its circuit fires: only what they leave in the linear memory stays. 0: the circuit alone.
MOST = int(os.environ.get("MOST_MEMORIES", 2))  # Memories in one conversation. Measured: two are used well, four are mixed up.
CALCULATOR = os.environ.get("CALCULATOR", "1")  # 1: a message that is only a calculation is answered here. 2: the calculations inside a longer one also go to the model done. 0: all goes to the model.
ELSEWHERE = " It was made with another file of this model (another compression, or a fine-tune with the same name)."  # The engine tells it (ModelMark.h); one of another model it refuses.
SAVED, SETTINGS = ROOT / "conversation.json", ROOT / "settings.json"  # SETTINGS: the path of the model.
CIRCUITS, MEMORIES = ROOT / "circuits", ROOT / "memory"  # NAME.circuit stays in the weights until it is taken out; NAME.fire is a memory, which fires once.

def read_settings():
    try: return json.loads(SETTINGS.read_text("utf-8"))
    except (OSError, ValueError): return {}

def read_shape(name):
    """How many symbols a memory fires with, and the first of them: "# fires 32 32" in the head of its file."""
    with open(MEMORIES / f"{name}.fire", encoding="utf-8") as f:
        for _ in range(4):
            words = f.readline().split()
            if words[:2] == ["#", "fires"]: return dict(slots=int(words[2]), symbol=int(words[3]))
    raise ValueError("this file is not a memory")

def hold_read_ahead(model):
    """128 KB while we run, if we may: with a larger one each miss pushes out what the next token needs."""
    if engine.WINDOWS: return
    d = os.stat(model).st_dev; path = f"/sys/dev/block/{os.major(d)}:{os.minor(d)}/queue/read_ahead_kb"
    try:
        old = open(path).read().strip()
        if old == "128": return
        open(path, "w").write("128"); atexit.register(lambda: open(path, "w").write(old))
    except OSError as e: print("read-ahead left as it is:", e, flush=True)

class Chat:
    def __init__(self):
        self.change = threading.Condition(); self.version = 1
        self.state, self.reading, self.messages, self.ids = "opening", 0, [], []
        self.engine = None; self.cancelled = False; self.model = ""; self.problem = ""; self.plugs = []; self.memory = None; self.asleep = None; self.slept = 0; self.facts = []; self.circuits = {}; self.device, self.wanted_device = {}, None  # device: where the experts are multiplied. circuits: file that is in -> the names of its circuits.

    def tell(self, **values):
        with self.change:
            for k, v in values.items(): setattr(self, k, v)
            self.version += 1; self.change.notify_all()

    def show(self): return dict(version=self.version, expert_device=self.device, state=self.state, reading=self.reading, messages=self.messages, used=len(self.ids), context=CONTEXT, problem=self.problem, model=self.model, plugs=self.plugs, circuits=list(self.circuits), files=sorted(p.stem for p in CIRCUITS.glob('*.circuit')), memory=self.memory and {k: v for k, v in self.memory.items() if k != 'tail'}, kept=self.names(), first=[k for k in self.names() if self.starts(k)], most=MOST, asleep=bool(self.asleep))

    def wait(self, version):
        with self.change:
            self.change.wait_for(lambda: self.version != version, 20)
            return json.dumps(self.show(), ensure_ascii=False).encode()

    def save(self):
        part = SAVED.with_suffix(".part"); part.write_text(json.dumps(dict(messages=self.messages, ids=self.ids, memory=self.memory, asleep=self.asleep, slept=self.slept, facts=self.facts), ensure_ascii=False), "utf-8"); part.replace(SAVED)

    def save_and_finish(self):
        try:
            self.save()
        except OSError as error:
            self.messages.append(dict(role="tool", name="", args={}, wrong=True,
                                      text=f"The conversation is in memory, but saving it failed: {error}"))
        finally:
            self.tell(state="ready")

    def choose(self, path):
        """The first time, the page asks where the model is. It is not part of the tool."""
        path = path.strip().strip('"')
        with self.change:
            if self.state not in ("nomodel", "broken"): return "The model is already open."
            if not os.path.isfile(path): return "File not found."
            with open(path, "rb") as f:
                if f.read(4) != b"GGUF": return "This file is not a GGUF."
            previous = self.state, self.problem; self.state, self.problem = "opening", ""
        try: SETTINGS.write_text(json.dumps(dict(read_settings(), model=path), ensure_ascii=False), "utf-8")
        except OSError as e: self.tell(state=previous[0], problem=previous[1]); return f"Could not save the path of the model in {SETTINGS}: {e}"  # Back to where it was: the page asks again.
        self.tell(); threading.Thread(target=self.begin, args=(path,), daemon=True).start()

    def begin(self, chosen=""):
        places = [chosen, os.environ.get("MODEL"), read_settings().get("model")]  # What the page has just given, then MODEL, then the choice kept in settings.json.
        self.model = next((p for p in places if p and os.path.isfile(p)), "")  # One that points to no file is passed over: a wrong MODEL does not hide the kept choice.
        if places[1] and not os.path.isfile(places[1]): print("MODEL points to no file and was passed over:", places[1], flush=True)
        if not self.model: return self.tell(state="nomodel")
        try: self.program = engine.pick(); hold_read_ahead(self.model); self.open()
        except Exception as e: print("engine:", e, flush=True); self.tell(state="broken", problem=str(e) or type(e).__name__)

    def open(self):
        self.tokenizer = t = Tokenizer(self.model)
        start, end, think, thought = (t.ids[x] for x in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")); line = t.encode("\n")
        self.end = end
        # The template of the model, with thinking off.
        head = "system\nReasoning effort is set to off."; self.first = [start, *t.encode(head), end, *line]
        self.turn = lambda text: [start, *t.encode("user\n" + text), end, *line, start, *t.encode("assistant\n"), think, thought]
        self.after = [end, *line]
        if SAVED.exists():
            try: kept = json.loads(SAVED.read_text("utf-8")); self.messages, self.ids, self.memory = kept["messages"], kept["ids"], kept.get("memory"); self.asleep, self.slept, self.facts = kept.get("asleep"), kept.get("slept", 0), kept.get("facts", [])
            except (ValueError, KeyError): pass
        self.start_engine()
        if self.ids and os.environ.get("WARM", "1") != "0": self.warm()
        self.tell(state="ready")

    def symbols(self): return list(range(self.memory["symbol"], self.memory["symbol"] + self.memory["slots"]))

    def remember(self, ids):
        """The memory fires when what the engine holds is not the beginning of `ids`: at the opening, after a restart, after an answer that failed. Without it the engine would read the symbols as words."""
        if not self.memory or ids[:self.memory["slots"]] != self.symbols(): return
        held = self.order("held")["ids"]
        if held and held == ids[:len(held)]: return
        self.fire()
        for m in self.memory.get("added", []): self.reach(ids[:m["at"]]); self.join(m)

    def reach(self, ids):
        """The engine holds exactly `ids`. What it holds is the beginning of them; asked for just what it already holds, it would forget all and read the symbols as words."""
        if self.demand("held")["ids"] != ids: self.write_all(ids, 1)

    def join(self, m):
        """Another memory after what is held: its circuit fires beside the conversation, and only what its symbols left in the attention comes."""
        got = self.demand(f"add memory/{m['name']}.fire")
        if not got["weights_same"]: raise ValueError("the weights did not come back the same after firing")
        if got["at"] != m["at"]: raise ValueError("the memory went in at the wrong place")

    known = {}
    def starts(self, name):
        """Solved to be followed by the system turn: it can only be the first memory."""
        note = MEMORIES / f"{name}.json"; when = note.stat().st_mtime if note.exists() else 0
        if self.known.get(name, (None,))[0] != when: self.known[name] = when, bool(when and json.loads(note.read_text("utf-8")).get("system"))
        return self.known[name][1]

    def inside(self): return [self.memory["name"], *(m["name"] for m in self.memory.get("added", []))] if self.memory else []

    def ending(self, talk):
        """The end of a slept conversation, for the linear memory: its own words, without the symbols and the system turn. When it was short, the end of the one before it comes first."""
        if talk.get("tail"): return talk["tail"][-TAIL:] if TAIL else []
        ids, old = talk.get("ids") or [], talk.get("memory") or {}
        for m in reversed(old.get("added", [])): ids = ids[:m["at"]] + ids[m["at"] + m["slots"]:]
        ids = ids[old.get("slots", 0):]
        if ids[:len(self.first)] == self.first: ids = ids[len(self.first):]
        return ((old.get("tail") or []) + ids)[-TAIL:] if TAIL else []

    def fire(self):
        """The circuit fires once. With a `tail`, the end of the conversation is read first, only its linear memory is kept, and it takes the place of the one the symbols left."""
        tail = self.memory.get("tail")
        if not tail: return self.fire_circuit()
        try:
            self.demand("eject"); began = time.time(); self.write_all(self.first + tail, 1); self.demand("ssm keep"); self.memory["tail_seconds"] = round(time.time() - began, 1)
            self.fire_circuit(); base = self.symbols() + (self.first if self.memory.get("system") else [])
            if self.memory.get("system"): self.write_all(base, 1)
            self.demand("ssm put")
            if self.demand("held")["ids"] != base: raise ValueError("the context did not end with only the circuit")
        except Exception: self.order("eject"); raise  # Never the circuit with half of it: the next message tries again from nothing.

    def tail_note(self):
        n = len(self.memory.get("tail") or []); return f" The end of the conversation ({n} tokens) was read in {self.memory['tail_seconds']} s and dropped: only what it left in the linear memory stays." if n else ""

    def fire_circuit(self):
        got = self.order(f"fire memory/{self.memory['name']}.fire")
        if got["event"] != "fire": raise ValueError("the memory did not go in: " + str(got.get("error")))
        if not got["weights_same"]: raise ValueError("the weights did not come back the same after firing")
        self.memory["seconds"] = got["seconds"]; self.memory["elsewhere"] = bool(got.get("told"))

    def warm(self):
        """Reads the kept conversation now, so that the first message does not wait for it. The one token it makes is thrown away."""
        try:
            self.tell(state="loading", reading=0); self.remember(self.ids)
            if self.memory and self.order("held")["ids"] == self.ids: return  # Asked for exactly what it holds, the engine forgets it and reads the symbols as words.
            self.engine.stdin.write(f"ask 1 {self.end} {' '.join(map(str, self.ids))}\n"); self.engine.stdin.flush()
            for line in self.engine.stdout:
                e = json.loads(line)
                if e["event"] == "reading": self.tell(reading=round(100 * e["done"] / e["of"]))
                elif e["event"] in ("end", "error"): break
        except Exception as e: print("warm:", e, flush=True)

    def start_engine(self):
        self.engine = engine.start(self.program, self.model, CONTEXT, os.environ.get("THREADS") or engine.cores(), os.environ.get("CACHE_GB", "2.2"))
        first = json.loads(self.engine.stdout.readline() or '{"event":"error","error":"the engine closed"}')
        if first["event"] != "ready": raise RuntimeError(first.get("error"))
        device = self.order("expert_device")
        if device.get("available") and self.wanted_device: device = self.order("expert_device " + self.wanted_device)  # A new engine: the choice goes back.
        self.device = device if device["event"] == "expert_device" else {}
        for p in self.plugs: self.order("plug " + p)  # A new engine: what was plugged goes back.
        for name in list(self.circuits):
            got = self.order(f"pulse circuits/{name}.circuit")
            if got["event"] != "circuits": del self.circuits[name]; print("circuit", name, got.get("error"), flush=True)

    def order(self, text):
        """An order to the engine that is answered in one line."""
        self.engine.stdin.write(text + "\n"); self.engine.stdin.flush()
        return json.loads(self.engine.stdout.readline() or '{"event":"error","error":"the engine closed"}')

    KINDS = {"cabeca": "head", "cabeça": "head", "especialista": "expert", "comum": "shared"}  # The Portuguese words of the first version still work.
    OLD = {"/peca": "/plug", "/injetar": "/inject", "/remover": "/remove", "/lembrar": "/remember", "/somar": "/add", "/esquecer": "/forget", "/gravar": "/record", "/aprendizado": "/learned"}
    def learned(self, text):
        """`/learned`, typed by the user: what the engine keeps of this model, and what it saved. `/learned forget` erases it."""
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            self.state = "tool"
        try:
            got = self.order("learned forget" if text.split()[1:] in (["forget"], ["apagar"]) else "learned")
            if not got.get("on"): return "This engine is not learning: it has no folder (LEARN_DIR), or another Demiurge already uses the folder of this model."
            self.messages.append(dict(role="tool", name="", args={}, wrong=False, text=f"Learned with {got['model']}: {got['places']} places of conversations and {got['paths']:,} paths of words, in {got['bytes'] / 1e6:.0f} MB. It took up {got['reused']:,} tokens without reading them again, about {got['saved_seconds_estimate']:.0f} s saved. Right guesses: {got['right']:,} of {got['guesses']:,}. To erase what was learned with this model: /learned forget")); self.save()
        except (OSError, ValueError, KeyError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def stamp(self, text):
        """`/stamp NAME`, typed by the user: writes in a circuit or a memory that it is good for the model that is open. One with no mark, or of another model, is refused until then."""
        name = text.partition(" ")[2].strip().removeprefix("circuits/").removeprefix("memory/").removesuffix(".circuit").removesuffix(".fire")
        file = next((f for f in [f"circuits/{p.name}" for p in CIRCUITS.glob("*.circuit") if p.stem == name] + [f"memory/{k}.fire" for k in self.names() if k == name]), None)
        if not file: return f"There is no circuit and no memory called {name}." if name else "Use: /stamp NAME, of a circuit or of a memory that was made for this model."
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            self.state = "tool"
        try:
            got = self.order("stamp " + file)
            if got["event"] != "stamp": return str(got.get("error"))
            self.messages.append(dict(role="tool", name="", args={}, wrong=False, text=f"{name} " + ("now says" if got["added"] else "already said") + f" that it is good for {got['model']}.")); self.save()
        except (OSError, ValueError, KeyError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def choose_device(self, target):
        """Where the experts are multiplied: cpu, or gpu when the engine opened a card that can."""
        if target not in ("cpu", "gpu"): return "Choose CPU or GPU."
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            self.state = "tool"
        try:
            got = self.order("expert_device " + target)
            if got["event"] != "expert_device": return str(got.get("error"))
            self.device, self.wanted_device = got, target
        except (OSError, ValueError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def plug(self, text):
        """`/plug`, typed by the user: strength of a head or of an expert, straight in the engine. The model is not told."""
        words = text.split()[1:]
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            self.state = "tool"
        try:
            if not words: got = self.order("plugs")
            elif words in (["off"], ["tirar"]): got = self.order("unplug")
            else: got = self.order("plug " + " ".join([self.KINDS.get(words[0], words[0]), *words[1:]]).replace(",", "."))
            if got["event"] != "plugs": return "Use: /plug head LAYER NUMBER STRENGTH, /plug expert LAYER NUMBER STRENGTH, /plug shared LAYER STRENGTH, /plug off, or /plug. (" + str(got.get("error")) + ")"
            self.plugs = got["plugs"]
            said = "Plugged: " + "; ".join(self.plugs) + ". In effect from the next words on." if self.plugs else "No piece is changed. If one was, the conversation is read again from the start at the next message."
            self.messages.append(dict(role="tool", name="", args={}, text=said, wrong=False)); self.save()
        except (OSError, ValueError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def names(self): return sorted(p.relative_to(MEMORIES).with_suffix("").as_posix() for p in MEMORIES.rglob("*.fire"))  # With the ones made by sleeping: sleep/MMDD-HHMMSS (sono/ in the first version).

    def tell_doubts(self, new):
        """What the engine says of circuits that came in: no proof that counts here, and others that change the same layers. An older engine says nothing."""
        doubts = [f"{c['name']}: {c['doubt']}" for c in new if c.get("doubt")]; names = {c["name"] for c in new}; others = sorted({o for c in new for o in c.get("sharing") or () if o not in names})
        return (f" No proof counts for it in this model ({'; '.join(doubts)})." if doubts else "") + (f" It changes the same layers as {', '.join(others)}: one may undo part of the other." if others else "")

    def put_circuit(self, text):
        """`/inject NAME` and `/remove [NAME]`, typed by the user: a circuit of Pulse goes into the model that is running, or comes out. The model is not told."""
        order, *rest = text.split(maxsplit=1); name = rest[0].strip().removesuffix(".circuit") if rest else ""; puts = order == "/inject"
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            self.state = "tool"
        try:
            kept = sorted(p.stem for p in CIRCUITS.glob("*.circuit")); found = next((k for k in (kept if puts else self.circuits) if k.casefold() == name.casefold()), None)
            inside = "In the model now: " + (", ".join(self.circuits) or "none") + "."
            if puts and not name: said = "Circuits kept: " + (", ".join(kept) or "none") + ". " + inside + " Use /inject NAME and /remove NAME."
            elif puts and not found: return f"There is no circuit called {name}. Kept: " + (", ".join(kept) or "none") + "."
            elif puts and found in self.circuits: return f"{found} is already in."
            elif not puts and not self.circuits: return "No circuit is in."
            elif not puts and name and not found: return f"{name} is not in. " + inside
            elif puts:
                before = [c["name"] for c in self.order("circuits")["circuits"]]; got = self.order(f"pulse circuits/{found}.circuit")
                if got["event"] != "circuits": return f"{found} did not go in: {got.get('error')}"
                new = [c for c in got["circuits"] if c["name"] not in before]; self.circuits[found] = [c["name"] for c in new]
                does = [(sum(c[k] for c in new), what) for k, what in (("weights", "changes in the weights"), ("always", "pieces with another strength"), ("last_word", "pieces changed only on the last word of the question"), ("rules", "rules during the answer"))]
                said = f"Injected: {found} ({', '.join(f'{what}: {n}' for n, what in does if n)}). In effect from the next words on, until /remove {found}." + (ELSEWHERE if got.get("told") else "") + self.tell_doubts(new)
            else:
                gone = [found] if name else list(self.circuits)
                for g in gone:
                    for c in self.circuits.pop(g):
                        got = self.order("unpulse " + c)
                        if got["event"] != "circuits": raise ValueError(got.get("error"))
                said = "Removed: " + ", ".join(gone) + "." + (" The weights are back to the original." if not self.circuits else " Still in: " + ", ".join(self.circuits) + ".") + " What the conversation has already read with it stays read."
            self.messages.append(dict(role="tool", name="", args={}, text=said, wrong=False)); self.save()
        except (OSError, ValueError, KeyError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def circuit(self, text):
        """`/remember NAME`: a new conversation that starts with a memory: it goes in, fires once and goes out. `/add NAME`: one more memory in the conversation that goes on. `/forget`: a new conversation with none. `/record NAME TEXT`: a text becomes a memory."""
        order, _, rest = text.partition(" "); rest = rest.strip(); name, _, body = rest.partition(" "); body = " ".join(body.split())
        if order == "/remember" and name not in self.names(): return "Memories kept: " + (", ".join(self.names()) or "none") + ". Use /remember NAME."
        if order == "/add":
            if name not in self.names(): return "Memories kept: " + (", ".join(self.names()) or "none") + ". Use /add NAME."
            if self.asleep: return "It is asleep. Press Wake up."
            if not self.memory: return "There is no memory in this conversation yet. Use /remember NAME first."
            if name in self.inside(): return f"The memory {name} is already in this conversation."
            if len(self.inside()) >= MOST: return f"This conversation already has {MOST} memories. With more than that the model mixes the facts."
            if self.starts(name): return "This memory can only be the first. Use /remember NAME."
        if order == "/record" and (not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or len(body) < 20): return "Use: /record NAME TEXT. The name has only letters and numbers, and the text has the facts."
        if order == "/record" and name in self.names(): return f"There is already a memory called {name}. Choose another name."
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            self.state = "tool"
        self.tell(state="tool"); threading.Thread(target=self.add_memory if order == "/add" else self.change_memory, args=(name,) if order == "/add" else (order, name, body), daemon=True).start()

    def add_memory(self, name):
        """Nothing said is lost: the symbols of the memory come after what is held."""
        note = dict(role="tool", name="", args={}, text=f"Adding {name}…", wrong=False); self.messages.append(note); self.tell(); began = time.time()
        try:
            if self.engine.poll() is not None: self.restart()
            m = dict(name=name, **read_shape(name), at=len(self.ids)); talk = MEMORIES / f"{name}.json"; facts = json.loads(talk.read_text("utf-8")).get("facts", []) if talk.exists() else []
            if m["at"] + m["slots"] + 16 > CONTEXT: raise ValueError("it does not fit in this conversation")
            self.remember(self.ids); self.reach(self.ids); self.join(m)
            self.memory = dict(self.memory, added=[*self.memory.get("added", []), m]); self.ids = self.ids + list(range(m["symbol"], m["symbol"] + m["slots"])); self.facts = self.facts + facts
            note["text"] = f"Memory {name} added in {time.time() - began:.0f} s; the conversation goes on. It now has {len(self.inside())} memories: {', '.join(self.inside())}. The weights are the same as before. The context has {len(self.ids)} positions."
        except Exception as e:
            note.update(wrong=True, text=f"{name} was not added: {e}. The conversation is as it was.")
            if self.engine.poll() is not None or not isinstance(e, ValueError): self.restart()
        self.save_and_finish()

    def change_memory(self, order, name, body):
        note = dict(role="tool", name="", args={}, text="", wrong=False)
        def tell(text): note["text"] = text; self.tell()
        previous = self.messages, self.ids, self.memory, self.asleep, self.slept, self.facts
        try:
            self.messages, self.ids, self.memory = [note], [], None; self.asleep, self.slept, self.facts = None, 0, []
            if order == "/record": tell(f"Recording {name}…"); self.record(name, body, tell)
            if order == "/forget": self.order("eject"); tell("No memory. The context is empty.")
            else:
                said = note["text"] + " " if order == "/record" else ""; tell(said + f"Firing {name}…"); self.order("eject")
                talk = MEMORIES / f"{name}.json"; told = json.loads(talk.read_text("utf-8")) if talk.exists() else {}; self.facts = told.get("facts", [])  # A slept talk brings its facts, for the next sleep.
                self.memory = dict(name=name, **read_shape(name), system=bool(told.get("system")), tail=self.ending(told)); began = time.time(); self.fire()
                self.ids = self.symbols() + (self.first if self.memory["system"] else [])  # system: solved to be followed by the system turn.
                tell(said + f"Memory {name}: the circuit went into the weights, fired once and came out in {time.time() - began:.0f} s. The weights are the same as before. The context has {len(self.ids)} positions and not one word of the text.{self.tail_note()}" + (ELSEWHERE if self.memory["elsewhere"] else ""))
            self.save()
        except Exception as e:
            self.messages, self.ids, self.memory, self.asleep, self.slept, self.facts = previous
            note.update(wrong=True, text=f"It did not work: {e}")
            self.messages.append(note)
            self.restart()
        finally: self.tell(state="ready")

    def rest(self, wake):
        """Sleep: the conversation becomes a circuit and leaves the context. Wake: the circuit goes in, fires once and goes out, and she goes on from there."""
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            if wake and not self.asleep: return "It is already awake."
            if not wake and self.asleep: return "It is already asleep."
            if not wake and not any(m["role"] == "user" for m in self.messages[self.slept:]): return "Talk to it before you send it to sleep."
            self.state = "tool"
        self.tell(); threading.Thread(target=self.wake_up if wake else self.fall_asleep, daemon=True).start()

    def wake_up(self):
        note = dict(role="tool", name="", args={}, text="Waking up: the circuit is going in…", wrong=False); self.messages.append(note); self.tell()
        try:
            self.demand("eject"); self.memory = dict(self.asleep, tail=self.ending(json.loads((MEMORIES / f"{self.asleep['name']}.json").read_text("utf-8")))); self.ids = self.symbols(); began = time.time(); self.fire(); self.asleep = None; self.slept = len(self.messages)
            note["text"] = f"Awake. The circuit went into the weights, fired once and came out in {time.time() - began:.0f} s. The context has {len(self.ids)} positions; the text of the conversation above is not in it.{self.tail_note()}"
        except Exception as e: self.asleep = self.asleep or self.memory; self.memory, self.ids = None, []; note.update(wrong=True, text=f"It did not wake up: {e}. The circuit is still kept."); self.restart()
        self.save_and_finish()

    def demand(self, text):
        got = self.order(text)
        if got["event"] == "error": raise ValueError(got["error"])
        return got

    def fall_asleep(self):
        began = time.time(); talk = self.messages[self.slept:]; used = len(self.ids); note = dict(role="tool", name="", args={}, text="", wrong=False); self.messages.append(note)
        def tell(text): note["text"] = text; self.tell()
        try:
            (MEMORIES / "sleep").mkdir(parents=True, exist_ok=True)
            import make_probes, dream
            if not hasattr(self, "cutter"): tell("Going to sleep…"); self.cutter = make_probes.Cutter(self.model)
            C = self.cutter; turn = lambda q: C.encode(make_probes.turn(q)); text = lambda ids: C.decode([i for i in ids if i != self.end]).strip()
            held = self.demand("held")["ids"]
            if held != self.ids[:len(held)] or len(held) < len(self.ids) - 3:  # The engine opened again meanwhile.
                tell("Going to sleep: reading the conversation again."); self.demand("eject"); self.remember(self.ids)
                if len(self.demand("held")["ids"]) < len(self.ids) - 1: self.write_all(self.ids[:-1], 1)
            parts = dream.stretches(talk); new = []
            for k, part in enumerate(parts):  # The conversation moves aside, she writes the questions of one part, and it comes back.
                tell(f"Sleeping, step 1 of 3: the model goes over the conversation ({k + 1} of {len(parts)}).")
                asked, most = dream.request(part); self.demand("aside"); made = self.write_all(C.encode(asked), most); self.demand("aside end"); new += dream.read(text(made))
            if not new: print("dream:", repr(text(made)[:1500]), flush=True); raise ValueError("the model found no facts to keep in this conversation")
            tell(f"Sleeping, step 2 of 3: {len(new)} new facts" + (f", {len(self.facts)} from before" if self.facts else "") + "; the model checks them against the whole conversation.")
            facts = [dict(f) for f in self.facts] + new
            if self.facts or len(parts) > 1:  # What changed later in the talk: the answer is asked again, with all of it in view.
                self.demand("probes clear")
                for f in facts: self.demand(dream.probe(C, "fit", 0, f["asks"][0], f["answer"]))
                scores = self.demand("probes score " + " ".join(map(str, range(len(facts)))))["scores"]; self.demand("mark")
                for i, (f, s) in enumerate(zip(facts, scores)):
                    if i < len(self.facts) or s < -1.5: again = self.write_all(self.ids + turn(f"{f['asks'][0]}\nYour note was: {f['answer']}\nIf something changed in our conversation, write the corrected note. If nothing changed, repeat it as it is. Keep the names and the language. Only the note, nothing else."), 50); self.demand("back"); f["answer"] = text(again) or f["answer"]
            self.demand("mark"); own = []
            for q in dream.OPENERS: own.append((q, self.write_all(self.ids + turn(q), 60))); self.demand("back")
            self.demand("probes clear")
            for i, f in enumerate(facts):
                for w, q in enumerate(f["asks"]): self.demand(dream.probe(C, "check" if i % 4 == 3 and w == 2 else "fit", w, q, f["answer"]))
            for q, made in own: self.demand(dream.probe(C, "fit", 3, q, made))
            tell("Sleeping, step 3 of 3: working out the change of the weights.")
            name = f"sleep/{time.strftime('%m%d-%H%M%S')}"; got = self.demand(f"kindle memory/{name}.fire slots=32")
            (MEMORIES / f"{name}.json").write_text(json.dumps(dict(messages=self.messages[:-1], ids=self.ids, memory=self.memory, facts=facts), ensure_ascii=False), "utf-8")  # To go back. When it wakes, only the last TAIL tokens are read, for the linear memory.
            self.demand("eject"); self.asleep, self.memory, self.ids, self.facts = dict(name=name, slots=32, symbol=32), None, [], facts
            tell(f"Asleep. The conversation ({used} positions) became a circuit of {got['bytes'] / 1e6:.1f} MB, in {time.time() - began:.0f} s. The context is empty. You can switch it off; it remembers when it wakes up.")
        except Exception as e: note.update(wrong=True, text=f"It did not fall asleep: {e}. The conversation is as it was."); self.restart()
        self.save_and_finish()

    def write_all(self, ids, most):
        made = []; self.engine.stdin.write(f"ask {most} {self.end} {' '.join(map(str, ids))}\n"); self.engine.stdin.flush()
        for line in self.engine.stdout:
            e = json.loads(line)
            if e["event"] == "tokens": made += e["ids"]
            elif e["event"] == "error": raise ValueError(e["error"])
            elif e["event"] == "end": return made
        raise RuntimeError("the engine closed")

    def record(self, name, body, tell):
        """The model writes questions about the text; the change of the weights that answers them without the text is the memory."""
        MEMORIES.mkdir(parents=True, exist_ok=True)
        import make_probes, talks, questions
        if not hasattr(self, "cutter"): self.cutter = make_probes.Cutter(self.model)
        C = self.cutter; t = (name, "same", body, []); tell("Recording, step 1 of 3: the model writes questions about the text. It takes 1 to 3 minutes.")
        self.order("eject"); made = self.write_all(C.encode(questions.request(t)), 2600); rows, _ = questions.read(C.decode([i for i in made if i != self.end]), t)
        if sum(r[0] == "fit" for r in rows) < 4: raise ValueError("the model wrote no questions about this text; try with clearer facts")
        ids = C.encode(make_probes.chat(make_probes.SYSTEM["same"], body, talks.OK["same"])); tell(f"Recording, step 2 of 3: {len(rows)} questions written; reading the text.")
        self.order("eject"); self.write_all(ids[:-1], 1); self.engine.stdin.write("probes clear\n"); self.engine.stdin.flush(); self.engine.stdout.readline()
        for line in questions.lines(C, rows):
            got = self.order(line)
            if got["event"] == "error": raise ValueError(got["error"])
        tell("Recording, step 3 of 3: working out the change of the weights."); got = self.order(f"kindle memory/{name}.part slots=32")
        if got["event"] != "kindle": raise ValueError(got.get("error"))
        (MEMORIES / f"{name}.part").replace(MEMORIES / f"{name}.fire"); (MEMORIES / f"{name}.txt").write_text(body, "utf-8")
        tell(f"Recorded: text of {len(ids)} tokens, file of {got['bytes'] / 1e6:.1f} MB.")

    def send(self, text):
        text = text.strip()
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            if not text: return "Write a message."
        order = text.split()[0]
        if order in self.OLD: text = self.OLD[order] + text[len(order):]; order = self.OLD[order]
        if order == "/plug": return self.plug(text)
        if order == "/learned": return self.learned(text)
        if order == "/stamp": return self.stamp(text)
        if order in ("/inject", "/remove"): return self.put_circuit(text)
        if order in ("/remember", "/add", "/forget", "/record"): return self.circuit(text)
        said = re.sub(r"[^a-zà-ú ]", "", text.lower()).strip()
        if said in ("sleep", "go to sleep", "wake", "wake up", "dormir", "dorme", "vai dormir", "pode dormir", "acordar", "acorda"): return self.rest(said.startswith(("wake", "acorda")))
        if self.asleep: return "It is asleep. Press Wake up."
        with self.change:
            if self.state != "ready": return "Demiurge is still busy."
            exact = math_answer(text) if CALCULATOR != "0" else None; notes = write_notes(math_notes(text)) if exact is None and CALCULATOR == "2" else ""
            ids = (self.ids or self.first) + self.turn(text + notes); room = CONTEXT - len(ids)
            if room < 16: return f"It does not fit: the conversation would reach {len(ids)} of {CONTEXT} tokens. Start a new conversation or shorten the message."
            answer = self.tokenizer.encode(exact) + self.after if exact is not None else []
            self.state = "tool" if exact is not None and len(answer) <= room else "reading"
            self.reading, self.cancelled = 0, False
        if self.state == "tool":  # The model reads the question and the answer with the next message.
            self.ids = ids + answer; self.messages += [dict(role="user", text=text), dict(role="assistant", text=exact, source="math_calculator")]
            return self.save_and_finish()
        self.messages += [dict(role="user", text=text, **(dict(calculated=notes.strip()[13:-1]) if notes else {})), dict(role="assistant", text="")]
        self.tell(); threading.Thread(target=self.answer, args=(ids,), daemon=True).start()

    def answer(self, ids):
        self.write(ids, self.ids)
        self.save_and_finish()

    def write(self, ids, kept):
        """One answer of the model to `ids`, into the last message. False when it failed: the conversation goes back to `kept`."""
        message, writer, made, room = self.messages[-1], Writer(self.tokenizer), [], min(ANSWER, CONTEXT - len(ids) - len(self.after))
        try:
            if self.engine.poll() is not None: self.restart()  # It closed while nobody asked.
            self.remember(ids)
            self.engine.stdin.write(f"ask {room} {self.end} {' '.join(map(str, ids))}\n"); self.engine.stdin.flush()
            for line in self.engine.stdout:
                e = json.loads(line); kind = e["event"]
                if kind == "start": message["read"] = e["new"]
                elif kind == "reading": self.tell(reading=round(100 * e["done"] / e["of"]))
                elif kind == "tokens":
                    made += e["ids"]; message["text"] += "".join(writer.add(i) for i in e["ids"] if i != self.end)
                    message.update(read_seconds=e["read_seconds"], seconds=e["seconds"], tokens=len(made)); self.tell(state="writing", ids=ids + made)
                    if self.cancelled: engine.stop_answer(self.engine)
                elif kind in ("read_parts", "parts", "resources", "homes", "card_choice"): continue  # Notices of the engine (PARTS, RESOURCES, HOMES).
                elif kind == "end": message.update(reason=e["reason"], gpu_matrices=e.get("gpu_matrices", 0)); break
                else: raise RuntimeError(e.get("error"))
            else: raise RuntimeError("the engine closed in the middle of the answer")
            message["text"] += writer.end()
            self.ids = ids + made + (self.after[1:] if made[-1] == self.end else self.after)
            return True
        except Exception as e:
            message["error"] = f"{type(e).__name__}: {e}"; self.ids = kept  # What was said before stays; this turn was not read.
            if self.engine.poll() is not None or isinstance(e, OSError): self.restart()
            return False

    def restart(self):
        try: self.engine.kill(); self.engine.wait(); self.start_engine()
        except Exception as e: print("engine:", e, flush=True)

    def stop(self):
        self.cancelled = True
        if self.state == "writing": engine.stop_answer(self.engine)

    def clear(self):
        with self.change:
            if self.state != "ready": return "Wait for the answer to end, or press Stop."
            self.state = "tool"  # Taken under the lock: a message sent meanwhile is refused, not erased.
        try: self.messages, self.ids, self.memory, self.asleep, self.slept, self.facts = [], [], None, None, 0, []; self.save()
        except OSError as e: return f"The conversation was cleared, but that was not saved to the disk: {e}"
        finally: self.tell(state="ready")

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def reply(self, body, kind="application/json", status=200):
        self.send_response(status); self.send_header("Content-Type", kind + "; charset=utf-8"); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def ours(self):
        """Only this page, on this computer: no other site can talk to it."""
        names = {f"localhost:{PORT}", f"127.0.0.1:{PORT}", *HOSTS}; origin = self.headers.get("Origin")
        good = self.headers.get("Host") in names and (origin is None or origin.removeprefix("http://") in names)
        if not good: self.close_connection = True; self.reply(b"{}", status=403)
        return good
    def do_GET(self):
        if not self.ours(): return
        path, _, query = self.path.partition("?")
        if path == "/": self.reply((HERE / "page.html").read_bytes(), "text/html")
        elif path == "/state": self.reply(chat.wait(int(query.removeprefix("v=") or 0) if query.removeprefix("v=").isdigit() else 0))
        else: self.reply(b"{}", status=404)
    def do_POST(self):
        if not self.ours(): return
        size = int(self.headers.get("Content-Length") or 0)
        if size > 1 << 20: self.close_connection = True; return self.reply(b"{}", status=413)
        try: body = json.loads(self.rfile.read(size) or b"{}")
        except ValueError: return self.reply(b"{}", status=400)
        calls = {"/expert-device": lambda: chat.choose_device(body.get("device")), "/send": lambda: chat.send(str(body.get("text", ""))), "/stop": chat.stop, "/new": chat.clear, "/model": lambda: chat.choose(str(body.get("path", "")))}
        if self.path not in calls: return self.reply(b"{}", status=404)
        problem = calls[self.path](); self.reply(json.dumps(dict(problem=problem), ensure_ascii=False).encode())

if __name__ == "__main__":
    chat = Chat(); server = ThreadingHTTPServer((BIND, PORT), Handler); server.daemon_threads = True
    for s in ("SIGTERM", "SIGHUP", "SIGINT", "SIGBREAK"):
        if hasattr(signal, s): signal.signal(getattr(signal, s), lambda *a: sys.exit(0))
    atexit.register(lambda: chat.engine and engine.close(chat.engine, chat.state == "writing"))
    threading.Thread(target=chat.begin, daemon=True).start()
    print(f"Demiurge: http://127.0.0.1:{PORT}\nClose this window to switch it off and free the memory.", flush=True); server.serve_forever()
