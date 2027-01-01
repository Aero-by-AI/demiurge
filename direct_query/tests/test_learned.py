"""What the engine learns (Learned.h) must change the time only: the same words and the same state, bit by bit, as an engine
that learns nothing. test_learned.py ENGINE MODEL.gguf WORK_FOLDER. Tiny models; needs nothing but the engine."""
import json, os, pathlib, random, shutil, subprocess, sys

ENGINE, MODEL, WORK = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
OTHER = sys.argv[4] if len(sys.argv) > 4 else ""
VOCAB = int(os.environ.get("VOCAB", 0)); fails = 0; seen = 0

def check(good, what):
    global fails, seen
    seen += 1
    if not good: fails += 1; print("FAIL", what, flush=True)

class Engine:
    def __init__(self, folder=None, model=MODEL, **more):
        env = {k: v for k, v in os.environ.items() if not k.startswith("LEARN")} | dict(CARD=os.environ.get("CARD", "0"), CACHE_GB="0.03", OMP_NUM_THREADS="2", LEARN_FREE_GB="0")
        if folder: env["LEARN_DIR"] = str(folder)
        self.err = open(WORK / "err.txt", "a+")
        self.p = subprocess.Popen([ENGINE, model, "2048", "--any-shape"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env | {k: str(v) for k, v in more.items()})
        self.line()
    def line(self):
        text = self.p.stdout.readline()
        if not text: raise RuntimeError("the engine closed: " + (WORK / "err.txt").read_text()[-400:])
        return json.loads(text)
    def order(self, text): self.p.stdin.write(text + "\n"); self.p.stdin.flush(); return self.line()
    def ask(self, ids, most):
        made = []; self.start = None; self.p.stdin.write(f"ask {most} -1 {' '.join(map(str, ids))}\n"); self.p.stdin.flush()
        while True:
            e = self.line()
            if e["event"] == "start": check(self.start is None, "an answer starts once"); self.start = e
            elif e["event"] == "tokens": made += e["ids"]
            elif e["event"] == "error": raise RuntimeError(e["error"])
            elif e["event"] == "end": self.end = e; return made
    def state(self): return self.order("state")["hash"]
    def close(self): self.p.stdin.close(); self.p.wait(20); self.p.stdout.close(); self.err.close()

def alone(ids, most):
    """The truth: an engine that learns nothing reads it all."""
    e = Engine(); made = e.ask(ids, most); state = e.state(); e.close(); return made, state

rng = random.Random(7)
def words(n): return [rng.randrange(3, VOCAB) for _ in range(n)]
def fresh(name): shutil.rmtree(WORK / name, ignore_errors=True); return WORK / name

# 1. A talk of 5 turns, closed and opened between them, against engines that read it whole.
home = fresh("a"); ids = words(90)
for turn in range(5):
    truth = alone(ids, 40); e = Engine(home); made = e.ask(ids, 40)
    check(made == truth[0], f"turn {turn}: other words"); check(e.state() == truth[1], f"turn {turn}: other state")
    check((e.start["reused"] > 0) == (turn > 0), f"turn {turn}: reused {e.start['reused']}")
    if turn: check(e.start["new"] <= 21, f"turn {turn}: read {e.start['new']} again")
    e.close(); last = ids; ids = ids + made + words(20)
# 2. In one engine: the same talk goes on, an answer made again, a message changed, another talk and back.
for name, text in [("made again", last), ("changed near the end", last[:-7] + words(7)), ("changed in the middle", last[:200] + words(90)), ("and back", last)]:
    truth = alone(text, 30)
    e = Engine(home); check(e.ask(last, 30) is not None, ""); made = e.ask(text, 30); check(made == truth[0], name + ": other words"); check(e.state() == truth[1], name + ": other state"); e.close()
# 3. A beginning that comes back: read whole once, gets a place the second time, is taken up the third.
home = fresh("b"); common = words(150); got = []
for n in range(3):
    text = common + words(30); truth = alone(text, 20); e = Engine(home); made = e.ask(text, 20)
    check(made == truth[0], f"beginning {n}: other words"); check(e.state() == truth[1], f"beginning {n}: other state"); got.append(e.start["reused"]); e.close()
check(got == [0, 0, 150], f"beginning: reused {got}")
# 4. Paths: a text that repeats is guessed, and the words are the same as with no guess.
home = fresh("c"); piece = words(24); e = Engine(home, CACHE_GB=0); right = guesses = 0
for n in range(6):
    text = piece * 4 + words(n + 1) + piece[:12]; truth = alone(text, 60); made = e.ask(text, 60)
    check(made == truth[0], f"paths {n}: other words"); check(e.state() == truth[1], f"paths {n}: other state"); right += e.end["right"]; guesses += e.end["guesses"]
again = e.ask(text, 60); check(again == truth[0], "paths, the same text again: other words"); right += e.end["right"]; guesses += e.end["guesses"]; e.close()
check(right > 0, "paths: no guess was ever right"); print("paths: right", right, "of", guesses)
home = fresh("c2"); e = Engine(home, CACHE_GB=0.0012) # Almost no expert fits: only one answer in 8 tries.
some = []
for n in range(8): made = e.ask(text[:-1] + [n + 3], 40); some.append(e.end["guesses"])
check(made == alone(text[:-1] + [10], 40)[0], "a dear guess: other words"); print("dear: guesses in 8 answers", some); e.close()
# 5. Damage: every file, in five places. Never other words, never a fall.
home = fresh("d"); text = words(120); e = Engine(home); more = text + e.ask(text, 20) + words(20); e.ask(more, 20); e.close(); truth = alone(more, 20)
folder = next(home.iterdir()); shutil.copytree(home, WORK / "whole", dirs_exist_ok=True); e = Engine(WORK / "whole"); check(e.ask(more, 20) == truth[0] and e.start["reused"] > 100, "the whole files"); e.close(); kept = {p.name: p.read_bytes() for p in folder.iterdir()}
for name, data in kept.items():
    for cut in (0, 0.02, 0.5, 0.98, None):
        shutil.rmtree(folder); folder.mkdir()
        for n, d in kept.items(): (folder / n).write_bytes(d)
        if name == "lock": continue
        hurt = bytearray(data)
        if cut is None: hurt = hurt[:len(hurt) // 3]
        else: hurt[int(cut * (len(hurt) - 1))] ^= 0x55
        (folder / name).write_bytes(hurt); e = Engine(home); made = e.ask(more, 20)
        check(made == truth[0] and e.state() == truth[1], f"damage {name[-6:]} {cut}"); e.close()
# 6. One engine at a time in a folder; the other still answers.
one, two = Engine(home), Engine(home); check(one.order("learned")["on"] and not two.order("learned")["on"], "two engines in one folder"); check(two.ask(more, 20) == truth[0], "the second engine"); one.close(); two.close()
# 7. Another model has its own folder and takes nothing.
if OTHER:
    before = len(list(home.iterdir())); e = Engine(home, OTHER); e.ask([i % 50 + 3 for i in more], 5); check(e.start["reused"] == 0 and len(list(home.iterdir())) == before + 1, "another model"); e.close()
# 8. The limit of the disk holds, and so do the words.
home = fresh("e"); size = max(len(d) for d in kept.values() if d[:6] == b"DQPLAC"); most = 3.5 * size
for n in range(8):
    text = words(130); truth = alone(text, 10); e = Engine(home, LEARN_GB=most / 1e9); check(e.ask(text, 10) == truth[0], f"limit {n}"); told = e.order("learned"); check(told["bytes"] <= most and told["places"] >= 1, f"limit {n}: {told}"); e.close()
# 9. A plugged piece: nothing is written, nothing is taken.
home = fresh("f"); e = Engine(home); e.order("plug shared 1 0"); text = words(120); e.ask(text, 10); check(e.order("learned")["files"] == 0, "a plugged talk was written"); e.close()
e = Engine(home); e.ask(text, 10); check(e.order("learned")["files"] == 1, "a clean talk was not written"); e.order("plug shared 1 0"); plugged = e.ask(text[:-1] + words(1), 10); check(e.start["reused"] == 0, "a plugged talk took a place"); e.order("unplug"); check(e.order("learned forget")["files"] == 0, "forget"); e.close()
# 10. Warm: with an empty cache the experts of the place come back while nobody asks, and the words are the same.
home = fresh("g"); text = words(120); e = Engine(home); more = text + e.ask(text, 20) + words(1); e.close(); truth = alone(more, 20)
e = Engine(home)
e.ask(more[:-1], 1)
check(e.start["reused"] > 0, "warm: no saved state restored")
told = e.order("learned")
check(told["warmed"] > 0, "warm: no expert transferred")
check(e.ask(more, 20) == truth[0] and e.state() == truth[1], "warm: other words")
e.close()
# 11. After a memory that fired: its talk has places of its own, that the same words without it never take.
home = fresh("h"); fire = WORK / "a.fire"; e = Engine(CACHE_GB=0); e.ask(words(40), 10)
for a in range(4): e.order(f"probe fit {a} 2 5 {' '.join(map(str, words(12)))}")
e.order(f"probe check 0 2 5 {' '.join(map(str, words(12)))}"); made = e.order(f"kindle {fire} slots=16 symbol=1"); check(made["event"] == "kindle", f"kindle: {made}"); e.close()
def fired(folder): e = Engine(folder); e.order(f"fire {fire}"); return e
e = fired(home); symbols = e.order("held")["ids"]; text = symbols + words(100); more = text + e.ask(text, 20) + words(15); e.close()
e = fired(None); truth = e.ask(more, 20), e.state(); e.close()
e = fired(home); check(e.ask(more, 20) == truth[0] and e.state() == truth[1], "fired: other words"); check(e.start["reused"] > 80, f"fired: reused {e.start['reused']}"); e.close()
e = Engine(home); check((e.ask(more, 20), e.state()) == alone(more, 20) and e.start["reused"] == 0, "the same words without the memory took its place"); e.close()
# 12. A second memory beside the talk, and a linear memory put back: the same words after other ones are another state, and no place may mix them.
home = fresh("i"); other = WORK / "b.fire"; e = Engine(CACHE_GB=0); e.ask(words(40), 10)
for a in range(4): e.order(f"probe fit {a} 2 5 {' '.join(map(str, words(12)))}")
made = e.order(f"kindle {other} slots=16 symbol=1"); check(made["event"] == "kindle", f"kindle, the second: {made}"); e.close()
talk = symbols + words(90)
def joined(e, second): e.order("eject"); e.order(f"fire {fire}"); e.ask(talk, 1); return e.order(f"add {second}")
def put_back(e): e.order("eject"); e.ask(words_of_old, 1); e.order("ssm keep"); e.order("eject"); e.order(f"fire {fire}"); return e.order("ssm put")
words_of_old = words(50); more = talk + symbols + words(30); after = symbols + words(100); e = Engine(); truth = []
for second in (fire, other): check(joined(e, second)["event"] == "add", "add"); truth.append((e.ask(more, 20), e.state()))
check(put_back(e)["event"] == "ssm", "ssm put"); truth.append((e.ask(after, 20), e.state())); e.close(); check(truth[0] != truth[1], "the two memories say the same: nothing is tested")
for turn in range(2): # The second time there is what the first one may have kept.
    for n, second in enumerate((fire, other)): e = Engine(home); joined(e, second); check((e.ask(more, 20), e.state()) == truth[n], f"beside the talk {turn} {n}: other words"); check(e.start["reused"] == 0, f"beside the talk {turn} {n}: took a place"); e.close()
    e = Engine(home); put_back(e); check((e.ask(after, 20), e.state()) == truth[2], f"put back {turn}: other words"); e.close()
e = Engine(); e.order(f"fire {fire}"); plain = e.ask(after, 20), e.state(); e.close(); e = Engine(home); e.order(f"fire {fire}"); check((e.ask(after, 20), e.state()) == plain and e.start["reused"] == 0, "the first memory alone took the place of one put back"); e.close()
print(f"{pathlib.Path(MODEL).name}: {seen} checks, {fails} FAILS"); sys.exit(fails > 0)
