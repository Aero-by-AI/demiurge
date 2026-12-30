"""The panel of the Demiurge: opens the engine, puts circuits in and out of the weights, and keeps the memories. server.py [PORT]
Made from the chat of memories (context_inject/panel) and the circuits of the chat of Pulse (pulse_language/chat)."""
import atexit, json, os, pathlib, re, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import engine
from tokenizer import Tokenizer, Writer

HERE, ROOT = pathlib.Path(__file__).resolve().parent, engine.ROOT
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8210
BIND, HOSTS = os.environ.get("BIND", "127.0.0.1"), os.environ.get("HOSTS", "").split()  # To serve other computers of the house: BIND=0.0.0.0 and HOSTS with the names they type.
CONTEXT, ANSWER = int(os.environ.get("CONTEXT", 32768)), 2048  # Tokens of the whole conversation, and of one answer at most.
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
    raise ValueError("esse arquivo não é de uma memória")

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
        self.engine = None; self.cancelled = False; self.model = ""; self.problem = ""; self.plugs = []; self.memory = None; self.asleep = None; self.slept = 0; self.facts = []; self.circuits = {}  # circuits: file that is in -> the names of its circuits.

    def tell(self, **values):
        with self.change:
            for k, v in values.items(): setattr(self, k, v)
            self.version += 1; self.change.notify_all()

    def show(self): return dict(version=self.version, state=self.state, reading=self.reading, messages=self.messages, used=len(self.ids), context=CONTEXT, problem=self.problem, model=self.model, plugs=self.plugs, circuits=list(self.circuits), files=sorted(p.stem for p in CIRCUITS.glob('*.circuit')), memory=self.memory, kept=self.names(), asleep=bool(self.asleep))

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
                                      text=f"A conversa está em memória, mas houve um erro ao salvar: {error}"))
        finally:
            self.tell(state="ready")

    def choose(self, path):
        """The first time, the page asks where the model is. It is not part of the tool."""
        path = path.strip().strip('"')
        with self.change:
            if self.state not in ("nomodel", "broken"): return "O modelo já está aberto."
            if not os.path.isfile(path): return "Não achei esse arquivo."
            with open(path, "rb") as f:
                if f.read(4) != b"GGUF": return "Esse arquivo não é um GGUF."
            previous = self.state, self.problem; self.state, self.problem = "opening", ""
        try: SETTINGS.write_text(json.dumps(dict(read_settings(), model=path), ensure_ascii=False), "utf-8")
        except OSError as e: self.tell(state=previous[0], problem=previous[1]); return f"Não consegui guardar o caminho do modelo em {SETTINGS}: {e}"  # Back to where it was: the page asks again.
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
        if held and len(held) < len(ids) and held == ids[:len(held)]: return
        self.fire()

    def fire(self):
        got = self.order(f"fire memory/{self.memory['name']}.fire")
        if got["event"] != "fire": raise ValueError("a memória não entrou: " + str(got.get("error")))
        if not got["weights_same"]: raise ValueError("os pesos não voltaram iguais depois do disparo")
        self.memory["seconds"] = got["seconds"]

    def warm(self):
        """Reads the kept conversation now, so that the first message does not wait for it. The one token it makes is thrown away."""
        try:
            self.tell(state="loading", reading=0); self.remember(self.ids)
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
        for p in self.plugs: self.order("plug " + p)  # A new engine: what was plugged goes back.
        for name in list(self.circuits):
            got = self.order(f"pulse circuits/{name}.circuit")
            if got["event"] != "circuits": del self.circuits[name]; print("circuit", name, got.get("error"), flush=True)

    def order(self, text):
        """An order to the engine that is answered in one line."""
        self.engine.stdin.write(text + "\n"); self.engine.stdin.flush()
        return json.loads(self.engine.stdout.readline() or '{"event":"error","error":"o motor fechou"}')

    KINDS = {"cabeca": "head", "cabeça": "head", "especialista": "expert", "comum": "shared"}
    def plug(self, text):
        """`/peca`, typed by the user: strength of a head or of an expert, straight in the engine. The model is not told."""
        words = text.split()[1:]
        with self.change:
            if self.state != "ready": return "O Demiurgo ainda está ocupado."
            self.state = "tool"
        try:
            if not words: got = self.order("plugs")
            elif words == ["tirar"]: got = self.order("unplug")
            else: got = self.order("plug " + " ".join([self.KINDS.get(words[0], words[0]), *words[1:]]).replace(",", "."))
            if got["event"] != "plugs": return "Use: /peca cabeca CAMADA NUMERO FORCA, /peca especialista CAMADA NUMERO FORCA, /peca comum CAMADA FORCA, /peca tirar ou /peca. (" + str(got.get("error")) + ")"
            self.plugs = got["plugs"]
            said = "Ligado: " + "; ".join(self.plugs) + ". Vale das próximas palavras em diante." if self.plugs else "Nenhuma peça mexida. Se alguma estava, a conversa é relida do começo na próxima mensagem."
            self.messages.append(dict(role="tool", name="", args={}, text=said, wrong=False)); self.save()
        except (OSError, ValueError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def names(self): return sorted(p.relative_to(MEMORIES).with_suffix("").as_posix() for p in MEMORIES.rglob("*.fire"))  # With the ones made by sleeping: sono/MMDD-HHMMSS.

    def put_circuit(self, text):
        """`/injetar NAME` and `/remover [NAME]`, typed by the user: a circuit of Pulse goes into the model that is running, or comes out. The model is not told."""
        order, *rest = text.split(maxsplit=1); name = rest[0].strip().removesuffix(".circuit") if rest else ""; puts = order == "/injetar"
        with self.change:
            if self.state != "ready": return "O Demiurgo ainda está ocupado."
            self.state = "tool"
        try:
            kept = sorted(p.stem for p in CIRCUITS.glob("*.circuit")); found = next((k for k in (kept if puts else self.circuits) if k.casefold() == name.casefold()), None)
            inside = "Dentro agora: " + (", ".join(self.circuits) or "nenhum") + "."
            if puts and not name: said = "Circuitos guardados: " + (", ".join(kept) or "nenhum") + ". " + inside + " Use /injetar NOME e /remover NOME."
            elif puts and not found: return f"Não há circuito chamado {name}. Guardados: " + (", ".join(kept) or "nenhum") + "."
            elif puts and found in self.circuits: return f"{found} já está dentro."
            elif not puts and not self.circuits: return "Nenhum circuito dentro."
            elif not puts and name and not found: return f"{name} não está dentro. " + inside
            elif puts:
                before = [c["name"] for c in self.order("circuits")["circuits"]]; got = self.order(f"pulse circuits/{found}.circuit")
                if got["event"] != "circuits": return f"{found} não entrou: {got.get('error')}"
                new = [c for c in got["circuits"] if c["name"] not in before]; self.circuits[found] = [c["name"] for c in new]
                does = [(sum(c[k] for c in new), what) for k, what in (("weights", "mudanças nos pesos"), ("always", "peças com outra força"), ("last_word", "peças mudadas só na última palavra da pergunta"), ("rules", "regras durante a resposta"))]
                said = f"Injetado: {found} ({', '.join(f'{what}: {n}' for n, what in does if n)}). Vale das próximas palavras em diante, até /remover {found}."
            else:
                gone = [found] if name else list(self.circuits)
                for g in gone:
                    for c in self.circuits.pop(g):
                        got = self.order("unpulse " + c)
                        if got["event"] != "circuits": raise ValueError(got.get("error"))
                said = "Removido: " + ", ".join(gone) + "." + (" Os pesos voltaram ao original." if not self.circuits else " Continua dentro: " + ", ".join(self.circuits) + ".") + " O que a conversa já leu com ele continua lido."
            self.messages.append(dict(role="tool", name="", args={}, text=said, wrong=False)); self.save()
        except (OSError, ValueError, KeyError) as e: self.restart(); return f"{type(e).__name__}: {e}"
        finally: self.tell(state="ready")

    def circuit(self, text):
        """`/lembrar NAME`: a new conversation that starts with a memory: it goes in, fires once and goes out. `/esquecer`: a new conversation with none. `/gravar NAME TEXT`: a text becomes a memory."""
        order, _, rest = text.partition(" "); rest = rest.strip(); name, _, body = rest.partition(" "); body = " ".join(body.split())
        if order == "/lembrar" and name not in self.names(): return "Memórias guardadas: " + (", ".join(self.names()) or "nenhuma") + ". Use /lembrar NOME."
        if order == "/gravar" and (not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or len(body) < 20): return "Use: /gravar NOME TEXTO. O nome só com letras e números, e o texto com os fatos."
        if order == "/gravar" and name in self.names(): return f"Já existe uma memória chamada {name}. Escolha outro nome."
        with self.change:
            if self.state != "ready": return "O Demiurgo ainda está ocupado."
            self.state = "tool"
        self.tell(state="tool"); threading.Thread(target=self.change_memory, args=(order, name, body), daemon=True).start()

    def change_memory(self, order, name, body):
        note = dict(role="tool", name="", args={}, text="", wrong=False)
        def tell(text): note["text"] = text; self.tell()
        previous = self.messages, self.ids, self.memory, self.asleep, self.slept, self.facts
        try:
            self.messages, self.ids, self.memory = [note], [], None; self.asleep, self.slept, self.facts = None, 0, []
            if order == "/gravar": tell(f"Gravando {name}…"); self.record(name, body, tell)
            if order == "/esquecer": self.order("eject"); tell("Sem memória. O contexto está vazio.")
            else:
                said = note["text"] + " " if order == "/gravar" else ""; tell(said + f"Disparando {name}…"); self.order("eject")
                talk = MEMORIES / f"{name}.json"; told = json.loads(talk.read_text("utf-8")) if talk.exists() else {}; self.facts = told.get("facts", [])  # A slept talk brings its facts, for the next sleep.
                self.memory = dict(name=name, **read_shape(name)); began = time.time(); self.ids = self.symbols() + (self.first if told.get("system") else []); self.fire()  # system: solved to be followed by the system turn.
                tell(said + f"Memória {name}: o circuito entrou nos pesos, disparou uma vez e saiu em {time.time() - began:.0f} s. Os pesos voltaram iguais. O contexto tem {len(self.ids)} posições e nenhuma palavra do texto.")
            self.save()
        except Exception as e:
            self.messages, self.ids, self.memory, self.asleep, self.slept, self.facts = previous
            note.update(wrong=True, text=f"Não deu certo: {e}")
            self.messages.append(note)
            self.restart()
        finally: self.tell(state="ready")

    def rest(self, wake):
        """Sleep: the conversation becomes a circuit and leaves the context. Wake: the circuit goes in, fires once and goes out, and she goes on from there."""
        with self.change:
            if self.state != "ready": return "O Demiurgo ainda está ocupado."
            if wake and not self.asleep: return "Ela já está acordada."
            if not wake and self.asleep: return "Ela já está dormindo."
            if not wake and not any(m["role"] == "user" for m in self.messages[self.slept:]): return "Converse com ela antes de mandar dormir."
            self.state = "tool"
        self.tell(); threading.Thread(target=self.wake_up if wake else self.fall_asleep, daemon=True).start()

    def wake_up(self):
        note = dict(role="tool", name="", args={}, text="Acordando: o circuito está entrando…", wrong=False); self.messages.append(note); self.tell()
        try:
            self.demand("eject"); self.memory = self.asleep; self.ids = self.symbols(); began = time.time(); self.fire(); self.asleep = None; self.slept = len(self.messages)
            note["text"] = f"Acordou. O circuito entrou nos pesos, disparou uma vez e saiu em {time.time() - began:.0f} s. O contexto dela tem {len(self.ids)} posições; o texto da conversa acima não está nele."
        except Exception as e: self.asleep = self.asleep or self.memory; self.memory, self.ids = None, []; note.update(wrong=True, text=f"Não acordou: {e}. O circuito continua guardado."); self.restart()
        self.save_and_finish()

    def demand(self, text):
        got = self.order(text)
        if got["event"] == "error": raise ValueError(got["error"])
        return got

    def fall_asleep(self):
        began = time.time(); talk = self.messages[self.slept:]; used = len(self.ids); note = dict(role="tool", name="", args={}, text="", wrong=False); self.messages.append(note)
        def tell(text): note["text"] = text; self.tell()
        try:
            (MEMORIES / "sono").mkdir(parents=True, exist_ok=True)
            import make_probes, dream
            if not hasattr(self, "cutter"): tell("Indo dormir…"); self.cutter = make_probes.Cutter(self.model)
            C = self.cutter; turn = lambda q: C.encode(make_probes.turn(q)); text = lambda ids: C.decode([i for i in ids if i != self.end]).strip()
            held = self.demand("held")["ids"]
            if held != self.ids[:len(held)] or len(held) < len(self.ids) - 3:  # The engine opened again meanwhile.
                tell("Indo dormir: relendo a conversa."); self.demand("eject"); self.remember(self.ids); self.write_all(self.ids[:-1], 1)
            parts = dream.stretches(talk); new = []
            for k, part in enumerate(parts):  # The conversation moves aside, she writes the questions of one part, and it comes back.
                tell(f"Dormindo, passo 1 de 3: ela repassa a conversa ({k + 1} de {len(parts)}).")
                asked, most = dream.request(part); self.demand("aside"); made = self.write_all(C.encode(asked), most); self.demand("aside end"); new += dream.read(text(made))
            if not new: print("dream:", repr(text(made)[:1500]), flush=True); raise ValueError("ela não achou fatos para guardar nessa conversa")
            tell(f"Dormindo, passo 2 de 3: {len(new)} fatos novos" + (f", {len(self.facts)} de antes" if self.facts else "") + "; ela confere com a conversa inteira.")
            facts = [dict(f) for f in self.facts] + new
            if self.facts or len(parts) > 1:  # What changed later in the talk: the answer is asked again, with all of it in view.
                self.demand("probes clear")
                for f in facts: self.demand(dream.probe(C, "fit", 0, f["asks"][0], f["answer"]))
                scores = self.demand("probes score " + " ".join(map(str, range(len(facts)))))["scores"]; self.demand("mark")
                for i, (f, s) in enumerate(zip(facts, scores)):
                    if i < len(self.facts) or s < -1.5: again = self.write_all(self.ids + turn(f"{f['asks'][0]}\nSua anotação era: {f['answer']}\nSe algo mudou na nossa conversa, escreva a anotação corrigida. Se não mudou, repita igual. Mantenha os nomes. Só a anotação, sem mais nada."), 50); self.demand("back"); f["answer"] = text(again) or f["answer"]
            self.demand("mark"); own = []
            for q in dream.OPENERS: own.append((q, self.write_all(self.ids + turn(q), 60))); self.demand("back")
            self.demand("probes clear")
            for i, f in enumerate(facts):
                for w, q in enumerate(f["asks"]): self.demand(dream.probe(C, "check" if i % 4 == 3 and w == 2 else "fit", w, q, f["answer"]))
            for q, made in own: self.demand(dream.probe(C, "fit", 3, q, made))
            tell("Dormindo, passo 3 de 3: calculando os apertos e solturas dos pesos.")
            name = f"sono/{time.strftime('%m%d-%H%M%S')}"; got = self.demand(f"kindle memory/{name}.fire slots=32")
            (MEMORIES / f"{name}.json").write_text(json.dumps(dict(messages=self.messages[:-1], ids=self.ids, memory=self.memory, facts=facts), ensure_ascii=False), "utf-8")  # To go back; never read when she wakes.
            self.demand("eject"); self.asleep, self.memory, self.ids, self.facts = dict(name=name, slots=32, symbol=32), None, [], facts
            tell(f"Dormiu. A conversa ({used} posições) virou um circuito de {got['bytes'] / 1e6:.1f} MB, em {time.time() - began:.0f} s. O contexto está vazio. Pode desligar; ela lembra ao acordar.")
        except Exception as e: note.update(wrong=True, text=f"Não dormiu: {e}. A conversa continua como estava."); self.restart()
        self.save_and_finish()

    def write_all(self, ids, most):
        made = []; self.engine.stdin.write(f"ask {most} {self.end} {' '.join(map(str, ids))}\n"); self.engine.stdin.flush()
        for line in self.engine.stdout:
            e = json.loads(line)
            if e["event"] == "tokens": made += e["ids"]
            elif e["event"] == "error": raise ValueError(e["error"])
            elif e["event"] == "end": return made
        raise RuntimeError("o motor fechou")

    def record(self, name, body, tell):
        """The model writes questions about the text; the change of the weights that answers them without the text is the memory."""
        MEMORIES.mkdir(parents=True, exist_ok=True)
        import make_probes, talks, questions
        if not hasattr(self, "cutter"): self.cutter = make_probes.Cutter(self.model)
        C = self.cutter; t = (name, "pt", body, []); tell("Gravando, passo 1 de 3: ela escreve perguntas sobre o texto. Leva 1 a 3 minutos.")
        self.order("eject"); made = self.write_all(C.encode(questions.request(t)), 2600); rows, _ = questions.read(C.decode([i for i in made if i != self.end]), t)
        if sum(r[0] == "fit" for r in rows) < 4: raise ValueError("ela não escreveu perguntas sobre esse texto; tente com fatos mais claros")
        ids = C.encode(make_probes.chat(make_probes.SYSTEM["pt"], body, talks.OK["pt"])); tell(f"Gravando, passo 2 de 3: {len(rows)} perguntas escritas; lendo o texto.")
        self.order("eject"); self.write_all(ids[:-1], 1); self.engine.stdin.write("probes clear\n"); self.engine.stdin.flush(); self.engine.stdout.readline()
        for line in questions.lines(C, rows):
            got = self.order(line)
            if got["event"] == "error": raise ValueError(got["error"])
        tell("Gravando, passo 3 de 3: calculando os apertos e solturas dos pesos."); got = self.order(f"kindle memory/{name}.part slots=32")
        if got["event"] != "kindle": raise ValueError(got.get("error"))
        (MEMORIES / f"{name}.part").replace(MEMORIES / f"{name}.fire"); (MEMORIES / f"{name}.txt").write_text(body, "utf-8")
        tell(f"Gravada: texto de {len(ids)} tokens, arquivo de {got['bytes'] / 1e6:.1f} MB.")

    def send(self, text):
        text = text.strip()
        with self.change:
            if self.state != "ready": return "O Demiurgo ainda está ocupado."
            if not text: return "Escreva uma mensagem."
        if text.split()[0] == "/peca": return self.plug(text)
        if text.split()[0] in ("/injetar", "/remover"): return self.put_circuit(text)
        if text.split()[0] in ("/lembrar", "/esquecer", "/gravar"): return self.circuit(text)
        said = re.sub(r"[^a-zà-ú ]", "", text.lower()).strip()
        if said in ("dormir", "dorme", "vai dormir", "pode dormir", "acordar", "acorda"): return self.rest(said.startswith("acorda"))
        if self.asleep: return "Ela está dormindo. Aperte Acordar."
        with self.change:
            if self.state != "ready": return "O Demiurgo ainda está ocupado."
            ids = (self.ids or self.first) + self.turn(text); room = CONTEXT - len(ids)
            if room < 16: return f"Não cabe: a conversa iria a {len(ids)} de {CONTEXT} tokens. Comece uma nova conversa ou encurte a mensagem."
            self.state, self.reading, self.cancelled = "reading", 0, False
        self.messages += [dict(role="user", text=text), dict(role="assistant", text="")]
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
                elif kind == "end": message["reason"] = e["reason"]; break
                else: raise RuntimeError(e.get("error"))
            else: raise RuntimeError("o motor fechou no meio da resposta")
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
            if self.state != "ready": return "Espere a resposta terminar ou aperte Parar."
            self.state = "tool"  # Taken under the lock: a message sent meanwhile is refused, not erased.
        try: self.messages, self.ids, self.memory, self.asleep, self.slept, self.facts = [], [], None, None, 0, []; self.save()
        except OSError as e: return f"A conversa foi limpa, mas não foi guardada no disco: {e}"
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
        calls = {"/send": lambda: chat.send(str(body.get("text", ""))), "/stop": chat.stop, "/new": chat.clear, "/model": lambda: chat.choose(str(body.get("path", "")))}
        if self.path not in calls: return self.reply(b"{}", status=404)
        problem = calls[self.path](); self.reply(json.dumps(dict(problem=problem), ensure_ascii=False).encode())

if __name__ == "__main__":
    chat = Chat(); server = ThreadingHTTPServer((BIND, PORT), Handler); server.daemon_threads = True
    for s in ("SIGTERM", "SIGHUP", "SIGINT", "SIGBREAK"):
        if hasattr(signal, s): signal.signal(getattr(signal, s), lambda *a: sys.exit(0))
    atexit.register(lambda: chat.engine and chat.engine.kill())
    threading.Thread(target=chat.begin, daemon=True).start()
    print(f"Demiurgo: http://127.0.0.1:{PORT}\nFeche esta janela para desligar e liberar a memoria.", flush=True); server.serve_forever()
