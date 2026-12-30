"""The context route in the chat engine, on the tiny models: an engine sleeps to a file, another one wakes from it saying the conversation by itself,
and is the same engine from there on, bit by bit. test_chat_route.py DQ_CHAT TINY_DIR [SEGMENT]"""
import json, os, pathlib, queue, shutil, struct, subprocess, sys, tempfile, threading, time
WAIT = 120 # Seconds for one order.
T = pathlib.Path(sys.argv[2]); segment = " " + sys.argv[3] if len(sys.argv) > 3 else ""; bad = 0; engines = []

class Engine:
    def __init__(s, model, gb):
        s.p = subprocess.Popen([sys.argv[1], str(model), "2000", "--any-shape"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, OMP_NUM_THREADS="2", CACHE_GB=gb, NO_HOLD="1"))
        engines.append(s); s.lines = queue.Queue(); threading.Thread(target=s.read, daemon=True).start(); s.until("start of the engine", "ready")
    def read(s):
        for l in s.p.stdout: s.lines.put(l)
        s.lines.put(None) # The engine is gone.
    def until(s, order, *last): # All the events up to one of `last` or an error.
        end = time.time() + WAIT; seen = []
        while True:
            try: l = s.lines.get(timeout=max(0.01, end - time.time()))
            except queue.Empty: raise RuntimeError(f"no answer in {WAIT} s: {order[:60]}")
            if l is None: raise RuntimeError(f"the engine died ({s.p.wait(10)}): {order[:60]}")
            seen.append(json.loads(l))
            if seen[-1]["event"] in (*last, "error"): return seen
    def send(s, text, last): s.p.stdin.write(text + "\n"); s.p.stdin.flush(); return s.until(text, last)
    def order(s, text, last=None): return s.send(text, last or text.split()[0])[-1]
    def ask(s, ids): # The answer, the start event and the last event.
        seen = s.send(f"ask 16 -1 {' '.join(map(str, ids))}", "end")
        return [i for x in seen if x["event"] == "tokens" for i in x["ids"]], next((x for x in seen if x["event"] == "start"), {}), seen[-1]
    def held(s): return s.order("held").get("ids")
    def state(s): x = s.order("state"); return x.get("hash"), x.get("position") # (None, None) after an error: never taken as equal below.
    def close(s): s.p.kill(); s.p.wait(10)

def seal(data): # The file again, with its last 8 bytes right for what is now in it.
    h = 14695981039346656037
    for (w,) in struct.iter_unpack("<I", data[:-8]): h = ((h ^ w) * 1099511628211) % 2**64
    return data[:-8] + struct.pack("<Q", h)

def check_case(name, gb, folder):
    model = sorted(T.glob(name + "*.gguf"))[0]; ids = [int(x) for x in (T / f"{name}.tokens.txt").read_text().split()]; ids = [x for x in ids if name != "split_ties" or x != 7]; file = folder / "a.route"; file2 = folder / "b.route"
    good = {}; notes = []; new = lambda: Engine(model, gb); refused = lambda x: x["event"] == "error"
    # 1. A lived conversation of two questions.
    L = new(); first, _, _ = L.ask(ids[:30]); L.ask(ids[:30] + first + ids[:4]); route = L.order("route"); lived = L.held(); state = L.state()
    good["route"] = route.get("good") is True and bool(lived) and route["steps"] == len(lived) == state[1] and state[0] is not None
    # 2. It sleeps, and is not changed by that.
    slept = L.order(f"sleep {file}{segment}")
    good["sleep"] = slept.get("missed") == 0 and slept.get("steps") == len(lived); good["sleep_leaves"] = L.state() == state and L.held() == lived
    if refused(slept): raise RuntimeError("sleep: " + slept["error"])
    good["none_missed"] = slept.get("missed_steps") == [] and slept.get("least", 0) > 0
    inner = folder / "i.route"; x = L.order(f"sleep {inner}{segment or ' 0'} inner")
    if refused(x): raise RuntimeError("sleep inner: " + x["error"])
    good["inner_sleep"] = x.get("missed") == 0 and x["bytes"] > slept["bytes"] and L.state() == state; inner_bytes = x["bytes"]
    # 3. Another engine wakes: the same words, the same state.
    W = new(); woke = W.order(f"wake {file}"); one_by_one = woke.get("seconds")
    good["wake"] = woke.get("same_hash") is True and woke.get("steps") == len(lived); good["same_held"] = W.held() == lived; good["same_state"] = W.state() == state
    # 8a. An engine that holds tokens does not wake, and keeps what it has.
    good["busy_refused"] = refused(L.order(f"wake {file}")) and L.state() == state
    # 4. The same next question: only the new words are read. 9. The old orders still work in the engine that slept.
    a, _, end = L.ask(lived + ids[:6]); b, start, _ = W.ask(lived + ids[:6])
    good["same_answer"] = len(a) == 16 and a == b; good["not_read_again"] = (start.get("held"), start.get("new")) == (len(lived), 6); good["ask_after_sleep"] = end["event"] == "end"
    # 5. The one that woke sleeps too.
    route = W.order("route"); again = W.order(f"sleep {file2}{segment}"); now = W.state(); third = new(); woke = third.order(f"wake {file2}")
    good["second_sleep"] = route.get("good") is True and again.get("missed") == 0; good["second_wake"] = woke.get("same_hash") is True and now[0] is not None and third.state() == now == L.state()
    # 5b. The inner fire: the last layer alone finds the words, one block reads them.
    I = new(); fired = I.order(f"wake {inner} inner"); good["inner_wake"] = fired.get("same_hash") is True and fired.get("steps") == len(lived) and I.held() == lived; good["inner_state"] = I.state() == state
    notes.append(f"steps {len(lived)} bytes {slept['bytes']} / {inner_bytes}, one by one {one_by_one} s, inner fire {fired.get('fire_seconds')} + read {fired.get('read_seconds')} s")
    c, start, _ = I.ask(lived + ids[:6]); good["inner_answer"] = c == a and (start.get("held"), start.get("new")) == (len(lived), 6)
    y = I.order(f"sleep {file2}{segment or ' 0'} inner"); again = new(); z = again.order(f"wake {file2} inner"); good["inner_again"] = y.get("missed") == 0 and z.get("same_hash") is True and again.state() == I.state() == now
    good["inner_busy_refused"] = refused(I.order(f"wake {inner} inner")) and I.state() == now
    Q = new(); q = Q.order(f"wake {inner}"); good["inner_one_by_one"] = q.get("same_hash") is True and Q.held() == lived and Q.state() == state
    # Its controls read nothing. Then what must be refused, on the same engine, which still holds nothing: a file of version 1, one that says another
    # hash and one with a byte changed in the inner rows. After all that it still wakes.
    C = new(); empty = C.state(); nothing = lambda: C.held() == [] and C.state() == empty
    for way in ("nowire", "shuffled"): y = C.order(f"wake {inner} inner {way}"); good["inner_" + way] = y["event"] == "wake" and y.get("same_hash") is False and y.get("steps") == len(lived) and nothing()
    good["inner_v1_refused"] = refused(C.order(f"wake {file} inner")) and nothing()
    body = inner.read_bytes(); other = bytearray(body); other[16] ^= 1; (folder / "e.route").write_bytes(seal(bytes(other))); good["seal"] = seal(body) == body
    y = C.order(f"wake {folder / 'e.route'} inner"); good["inner_hash_refused"] = refused(y) and "did not say" in y["error"] and nothing()
    other = bytearray(body); other[-41] ^= 0xFF; (folder / "e.route").write_bytes(other); good["inner_flip_refused"] = refused(C.order(f"wake {folder / 'e.route'} inner")) and nothing()
    good["inner_after_all"] = C.order(f"wake {inner} inner").get("same_hash") is True and C.state() == state
    # 6. Controls: without the wire, and with the wire on the wrong steps, the conversation is not said.
    N, S = new(), new(); x = N.order(f"wake {file} nowire"); y = S.order(f"wake {file} shuffled"); bare, mixed = N.held(), S.held()
    if bare == lived: notes.append("CONTROL EMPTY: the model says it all without the wire")
    elif mixed == lived and slept["wires"] >= len(lived) - 1: notes.append("CONTROL EMPTY: one step a segment, nothing to shuffle")
    good["nowire"] = not refused(x) and x.get("same_hash") is False and bare is not None and bare != lived and len(bare) == len(lived); good["shuffled"] = not refused(y) and mixed is not None and mixed != lived
    # 7. The file does not carry the words. A window of one or two ids over and over (zeros) can be in any file and says nothing.
    data = file.read_bytes(); windows = [w for w in (lived[i:i + 8] for i in range(1, len(lived) - 7)) if len(set(w)) > 2]
    good["no_words_in_file"] = bool(windows) and not any(struct.pack("<8i", *w) in data for w in windows)
    good["no_words_in_inner"] = bool(windows) and not any(struct.pack("<8i", *w) in body for w in windows)
    if not windows: notes.append("the words repeat too much for the file check")
    # 8b. Refusals: a plug on, no file, a file with one byte changed.
    P = new(); plugged = not refused(P.order("plug head 0 1 0.5", "plugs")) and P.ask(ids[:30])[2]["event"] == "end"; good["plug_refused"] = plugged and refused(P.order(f"sleep {folder / 'c.route'}{segment}"))
    good["no_file_refused"] = refused(new().order(f"wake {folder / 'none.route'}"))
    flipped = bytearray(data); flipped[len(data) // 2 | 3] ^= 0xFF; # The sign and exponent of a number: the low bits of one may change nothing.
    (folder / "d.route").write_bytes(flipped); x = new().order(f"wake {folder / 'd.route'}")
    good["flip_seen"] = refused(x) or x.get("same_hash") is False; notes.append("flipped byte: " + ("refused" if refused(x) else f"same_hash {x.get('same_hash')}"))
    # 10. The token 7 of split_ties has a row of zeros and can never win: sleep tells at which steps.
    if name == "split_ties":
        M = new(); M.ask(ids[:10] + [7] + ids[10:20] + [7] + ids[20:24]); talk = M.held(); x = M.order(f"sleep {folder / 'm.route'}{segment}"); miss = x.get("missed_steps") or []
        good["missed_steps"] = {10, 21} <= {m[0] + 1 for m in miss} and len(miss) == x.get("missed") and all(m[1:3] == talk[m[0]:m[0] + 2] and m[2] == 7 != m[3] and m[4] <= 0 for m in miss) and x["least"] == min(m[4] for m in miss)
        notes.append(f"missed_steps {miss}")
        # Six of them are too many to carry: no file.
        M = new(); M.ask(ids[:4] + 6 * [7, ids[4]]); x = M.order(f"sleep {folder / 'n.route'}{segment}"); good["many_refused"] = refused(x) and "does not say 6 of" in x["error"] and not (folder / "n.route").exists()
        check_carried(new, folder, good, notes)
    # 11. The files from before the table of carried words are still read.
    for old, way, magic in ((data, "", b"1"), (body, " inner", b"2")):
        (folder / "o.route").write_bytes(seal(old[:7] + magic + old[8:-12] + old[-8:])); O = new(); x = O.order(f"wake {folder / 'o.route'}{way}")
        good["old_file" + way.replace(" ", "_")] = old[-12:-8] == bytes(4) and x.get("same_hash") is True and x.get("carried") == 0 and O.state() == state
    return good, slept, notes

def check_carried(new, folder, good, notes): # The first 30 words as they were, with the token that can never win: the file carries it, and only it.
    ids = [int(x) for x in (T / "split_ties.tokens.txt").read_text().split()][:30]; good["carried_has_7"] = 7 in ids[1:]
    L = new(); L.ask(ids); lived = L.held(); state = L.state()
    for way in ("", " inner"):
        n = "carried" + way.replace(" ", "_"); file = folder / "k.route"; x = L.order(f"sleep {file}{segment or ' 0'}{way}")
        if x["event"] == "error": good[n] = False; notes.append(f"{n}: {x['error']}"); continue
        k = x.get("carried", 0); good[n] = k == x["missed"] > 0 and L.state() == state; notes.append(f"{n}: steps {x['steps']} missed {x['missed']} carried {k} bytes {x['bytes']}")
        # The table is at the end: how many, the pairs (step, token), then the hash of 8 bytes.
        data = file.read_bytes(); table = struct.unpack(f"<I{2 * k}i", data[-12 - 8 * k:-8]); pairs = list(zip(table[1::2], table[2::2]))
        good[n + "_table"] = table[0] == k and pairs == [(m[0], m[2]) for m in x["missed_steps"]] and all(lived[t + 1] == w for t, w in pairs)
        windows = [w for w in (lived[i:i + 8] for i in range(1, len(lived) - 7)) if len(set(w)) > 2]; good[n + "_no_words"] = bool(windows) and not any(struct.pack("<8i", *w) in data for w in windows)
        W = new(); y = W.order(f"wake {file}{way}"); good[n + "_wake"] = y.get("same_hash") is True and y.get("carried") == k and W.held() == lived and W.state() == state
        N = new(); y = N.order(f"wake {file}{way} nowire"); good[n + "_nowire"] = y["event"] == "wake" and y.get("same_hash") is False and y.get("carried") == k and N.held() != lived

for name in ("fused3", "split_ties", "allq8", "no_ple"):
    for gb in ("0", "0.05"):
        folder = pathlib.Path(tempfile.mkdtemp(prefix="route-"))
        try:
            good, slept, notes = check_case(name, gb, folder); wrong = [k for k, v in good.items() if not v]; bad += len(wrong)
            print(name, gb, f"{sum(map(bool, good.values()))} of {len(good)}", " ".join(f"{k}={v}" for k, v in slept.items() if k != "event"), "|", "; ".join(notes), *(["| WRONG:", *wrong] if wrong else []), flush=True)
        except Exception as e: bad += 1; print(name, gb, "FAIL", type(e).__name__, e, flush=True) # One broken case does not hide the others.
        finally:
            for e in engines: e.close()
            engines.clear(); shutil.rmtree(folder, ignore_errors=True)
print("bad", bad); sys.exit(bad > 0)
