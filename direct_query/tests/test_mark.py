"""A circuit or a memory says which model it was made for, and another model refuses it (ModelMark.h).
test_mark.py ENGINE MODEL.gguf WORK_FOLDER [OLD_ENGINE]   Tiny models of one file with compressed experts. OLD_ENGINE: one from before the mark, for the files that have none.
With the old engine in the place of ENGINE it has to fail: that is the control."""
import json, os, pathlib, random, re, struct, subprocess, sys

ENGINE, MODEL, WORK = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]); OLD = sys.argv[4] if len(sys.argv) > 4 else ""
VOCAB = int(os.environ["VOCAB"]); WORK.mkdir(parents=True, exist_ok=True); fails = seen = 0

def check(good, what):
    global fails, seen
    seen += 1
    if not good: fails += 1; print("FAIL", what, flush=True)

def variant(source, target, name, change=""):
    """The same model under a name, with one thing changed: `plain` a number in 32 bits, `ssm_a` its last digit, `packed` one compressed piece."""
    raw = bytearray(pathlib.Path(source).read_bytes()); u = lambda c, at: struct.unpack_from("<" + c, raw, at)[0]
    tensors, keys = u("Q", 8), u("Q", 16); at = 24; size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; align = 32; named = None
    def skip(at, kind):
        if kind == 8: return at + 8 + u("Q", at)
        if kind != 9: return at + size[kind]
        inner, count = u("I", at), u("Q", at + 4); at += 12
        if inner != 8: return at + count * size[inner]
        for _ in range(count): at += 8 + u("Q", at)
        return at
    for _ in range(keys):
        first = at; n = u("Q", at); key = bytes(raw[at + 8:at + 8 + n]); at += 8 + n; kind = u("I", at); at += 4
        if key == b"general.alignment": align = u("I", at)
        at = skip(at, kind)
        if key == b"general.name": named = first, at
    table = []; begin = at
    for _ in range(tensors):
        n = u("Q", at); label = bytes(raw[at + 8:at + 8 + n]).decode(); at += 8 + n; dims = u("I", at); at += 4 + 8 * dims; table.append((label, u("I", at), u("Q", at + 4))); at += 12
    data = -(-at // align) * align; head, body = raw[:at], raw[data:]
    ends = sorted([o for *_, o in table] + [len(body)]); after = lambda o: next(e for e in ends if e > o)
    if change:
        wanted = lambda label, kind: {"plain": kind == 0 and label.endswith("hc_ffn_norm.weight"), "ssm_a": kind == 0 and label.endswith("ssm_a"), "packed": kind not in (0, 1, 30) and label.endswith("ffn_down_exps.weight")}[change]
        label, _, offset = next(t for t in table if wanted(*t[:2]))
        if change == "packed":
            for i in range(offset, after(offset)): body[i] ^= (i - offset) % 7 == 3
        else: body[offset] ^= 1
    text = name.encode(); entry = struct.pack("<Q", 12) + b"general.name" + struct.pack("<IQ", 8, len(text)) + text
    if named: head[named[0]:named[1]] = entry
    else: head[begin:begin] = entry; struct.pack_into("<Q", head, 16, keys + 1)
    pathlib.Path(target).write_bytes(head + bytes(-len(head) % align) + body); return str(target)

class Engine:
    def __init__(self, program, model):
        self.p = subprocess.Popen([program, model, "2048", "--any-shape"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, CARD="0", CACHE_GB="0.03", OMP_NUM_THREADS="2")); self.line()
    def line(self):
        text = self.p.stdout.readline()
        if not text: raise RuntimeError("the engine closed")
        return json.loads(text)
    def order(self, text): self.p.stdin.write(text + "\n"); self.p.stdin.flush(); return self.line()
    def ask(self, ids, most=20):
        made = []; self.p.stdin.write(f"ask {most} -1 {' '.join(map(str, ids))}\n"); self.p.stdin.flush()
        while True:
            e = self.line()
            if e["event"] == "tokens": made += e["ids"]
            elif e["event"] == "error": raise RuntimeError(e["error"])
            elif e["event"] == "end": return made
    def state(self): return self.order("state")["hash"]
    def __enter__(self): return self
    def __exit__(self, *_): self.p.stdin.close(); self.p.wait(20); self.p.stdout.close()

rng = random.Random(5)
def words(n): return [rng.randrange(3, VOCAB) for _ in range(n)]
talk, after = words(40), words(25); probes = [f"probe {'check' if a == 4 else 'fit'} {a % 4} 2 5 {' '.join(map(str, words(12)))}" for a in range(5)] + [f"probe guard {k} 0 5 {' '.join(map(str, words(11)))}" for k in range(4)]
def make(program, model, order):
    with Engine(program, model) as e:
        e.ask(talk, 10)
        for p in probes: e.order(p)
        return e.order(order)
def use(program, model, order):
    """What comes back, and what the engine writes after it."""
    with Engine(program, model) as e: got = e.order(order); held = e.order("held")["ids"]; made = e.ask(held + after); return got, (made, e.state())
marks = lambda path: re.findall(rb"^# model [0-9a-f]{16} [0-9a-f]{16} .*$", path.read_bytes(), re.M)

ours = variant(MODEL, WORK / "ours.gguf", "Ours \"1\""); packed = variant(MODEL, WORK / "packed.gguf", "Ours \"1\"", "packed"); digit = variant(MODEL, WORK / "digit.gguf", "Ours \"1\"", "ssm_a")
tuned = variant(MODEL, WORK / "tuned.gguf", "Tuned"); other = variant(MODEL, WORK / "other.gguf", "Ours \"1\"", "plain")
fire, stays, circuit = WORK / "a.fire", WORK / "a.stays", WORK / "with space.circuit"
got = make(ENGINE, ours, f"kindle {fire} slots=16 symbol=1"); check(got["event"] == "kindle", f"kindle: {got}")
got = make(ENGINE, ours, f"compact {stays} rank=8 first=1"); check(got["event"] == "compact" and got["places"], f"compact: {got}")
check(len(marks(fire)) == 1 and len(marks(stays)) == 1, "a new file has no mark")
body = fire.read_text("utf-8"); circuit.write_text("pulse 1\n" + "".join(m.decode() + "\n" for m in marks(fire)) + body[body.index("circuit "):], "utf-8", newline="\n")

# 1. The three ways in, in five models.
for order, path, event in (("fire", fire, "fire"), ("inject", stays, "inject"), ("pulse", circuit, "circuits")):
    path = path.replace(path.with_name("work " + path.name) if order == "pulse" else path); clean = path.read_bytes()
    got, truth = use(ENGINE, ours, f"{order} {path}"); check(got["event"] == event and "told" not in got, f"{order}, its own model: {got}")
    for name, model in (("another compression", packed), ("the last digit of ssm_a", digit)):
        got, _ = use(ENGINE, model, f"{order} {path}"); check(got["event"] == event and "another file" in got.get("told", ""), f"{order}, {name}: {got}")
    for name, model, said in (("a tune with another name", tuned, "Ours  1 . This one is Tuned"), ("the same name with other weights", other, "same name with other weights")):
        with Engine(ENGINE, model) as e:
            e.ask(talk, 10); before = e.order("held")["ids"], e.state(); got = e.order(f"{order} {path}")
            check(got["event"] == "error" and said in got["error"], f"{order}, {name}: {got}"); check((e.order("held")["ids"], e.state()) == before and e.order("circuits")["circuits"] == [], f"{order}, {name}: a refusal changed something")
            got = e.order(f"{order} {path} model=any"); check(got["event"] == event and "told" not in got, f"{order}, {name}, ordered: {got}")
    check(path.read_bytes() == clean, f"{order}: the file changed by being used")
    # 2. Proved in the tune too: a second line, both open it, nothing else changed.
    with Engine(ENGINE, tuned) as e: one = e.order(f"stamp {path}"); two = e.order(f"stamp {path}")
    check(one == {"event": "stamp", "model": "Tuned", "added": True} and two.get("added") is False and len(marks(path)) == 2, f"{order}, stamp: {one} {two}")
    bare = lambda raw: re.sub(rb"^# (model|check) .*\n", b"", raw, flags=re.M); check(bare(path.read_bytes()) == bare(clean), f"{order}, stamp: the rest of the file changed")
    got, _ = use(ENGINE, tuned, f"{order} {path}"); check(got["event"] == event and "told" not in got, f"{order}, stamped, the tune: {got}")
    got, same = use(ENGINE, ours, f"{order} {path}"); check(got["event"] == event and same == truth, f"{order}, stamped, its own model: {got}")
    got, _ = use(ENGINE, other, f"{order} {path}"); check(got["event"] == "error", f"{order}, stamped, a third model: {got}")
    # 3. The files that are there today have no mark: refused, stamped, and the same words as before. The new ones open in the old engine.
    if OLD:
        old = path.with_name("old " + path.name).with_suffix(path.suffix) if order == "pulse" else path.with_name("old" + path.suffix)
        if order == "pulse": old.write_bytes(bare(clean).replace(b"\n", b"\r\n", 1))
        else: make(OLD, ours, f"kindle {old} slots=16 symbol=1" if order == "fire" else f"compact {old} rank=8 first=1")
        check(not marks(old), "the old file has a mark"); first, before = use(OLD, ours, f"{order} {old}"); check(first["event"] == event, f"{order}, the old engine: {first}")
        got, _ = use(ENGINE, ours, f"{order} {old}"); check(got["event"] == "error" and "does not say which model" in got["error"] and "stamp" in got["error"], f"{order}, no mark: {got}")
        got, now = use(ENGINE, ours, f"{order} {old} model=any"); check(got["event"] == event and now == before, f"{order}, no mark, ordered: other words")
        with Engine(ENGINE, ours) as e: e.order(f"stamp {old}")
        got, now = use(ENGINE, ours, f"{order} {old}"); check(got["event"] == event and now == before, f"{order}, old and stamped: {got}")
        got, now = use(OLD, ours, f"{order} {old}"); check(got["event"] == event and now == before, f"{order}, stamped, in the old engine: {got}")

# 4. Damaged, or with the mark written by hand over a memory: not opened and not stamped.
raw = fire.read_bytes(); broken = WORK / "broken.fire"; line = (marks(fire) or [b"none"])[0]
for name, text in (("a number", raw[:-40] + bytes([raw[-40] ^ 1]) + raw[-39:]), ("the mark", raw.replace(line, b"# model 0000000000000000 0000000000000000 Tuned", 1)), ("no mark", raw.replace(line + b"\n", b"", 1))):
    broken.write_bytes(text)
    with Engine(ENGINE, ours) as e: a = e.order(f"fire {broken} model=any"); b = e.order(f"stamp {broken}")
    check(a["event"] == b["event"] == "error" and "damaged" in a["error"] and "damaged" in b["error"], f"damaged, {name}: {a} {b}"); check(broken.read_bytes() == text, f"damaged, {name}: written")
# 5. A recipe has no weights: no mark, and its memory gets one. What is not there, and an order with no file.
recipe = WORK / "talk.circuit"; recipe.write_text("pulse 1\ncircuit Talk\nremember 16\nend\n", newline="\n"); made = WORK / "talk.fire"
got = make(ENGINE, ours, f"kindle {made} symbol=1 recipe={recipe}"); check(got["event"] == "kindle" and len(marks(made)) == 1, f"recipe: {got}")
with Engine(ENGINE, ours) as e:
    for order, said in ((f"stamp {recipe}", "recipe"), (f"stamp {WORK / 'none.circuit'}", "cannot"), ("stamp", "usage")): got = e.order(order); check(got["event"] == "error" and said in got["error"], f"{order}: {got}")
print(f"{pathlib.Path(MODEL).name}: {seen} checks, {fails} FAILS"); sys.exit(fails > 0)
