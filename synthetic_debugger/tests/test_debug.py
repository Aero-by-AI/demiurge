"""The tape and the touches on the tiny models, then on programs with planted errors.

usage: test_debug.py BUILD_DIR TINY_DIR [--whole | --planted NAME...]
Limits: PLANO.md, written before the first run. Exit 1 when a check fails or a
planted error goes unseen.
"""
import json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

BUILD, TINY = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
PLANTED = sys.argv[4:] if "--planted" in sys.argv else []
LAYERS = {"fused3": 8, "split_ties": 4, "allq8": 4, "no_ple": 4}
MODES = ("float32", "decode", "fast")
CASES = [(n, m, t, e) for n in LAYERS for m in MODES for t, e in ((1, 16), (6, 1), (30, 7), (64, 16))]
SMALL = [case for case in CASES if case[2] <= 30]
if "--whole" in sys.argv:
    CASES = [(n, "decode", 0, 16) for n in LAYERS]  # The whole text: more words than the attention may read.
CHECKS = {"record", "seek", "again", "nothing", "hand", "memory", "off", "entry", "write", "refuse", "find"}


def call(*args):
    try:
        done = subprocess.run([str(a) for a in args], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ, OMP_NUM_THREADS="1"))
        return done.returncode, [json.loads(x) for x in done.stdout.splitlines()]
    except (subprocess.TimeoutExpired, ValueError) as error:
        return -1, [{"event": "error", "error": type(error).__name__}]


def files(name):
    return sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0], TINY / f"{name}.tokens.txt"


def tape(program, case):
    name, mode, take, every = case
    code, lines = call(program, *files(name), mode, take, every)
    end = lines[-1] if lines else {}
    if end.get("event") != "tape":
        return None, {f"stopped ({code}) {end.get('error', '')}"[:90]}
    wrong = {key for key, value in end.items() if isinstance(value, list) and value[0]}
    missing = (CHECKS | ({"piece"} if mode == "float32" else set())) - set(end)
    if missing:
        wrong.add("missing " + ",".join(sorted(missing)))
    if not wrong and (code or not end["ok"]):
        wrong.add("touches that move nothing")
    return end, wrong


def program(name, mode):
    """dq_debug itself: what is printed must be where the touch was asked."""
    base = [BUILD / "dq_debug", *files(name), "--any-shape", "--mode", mode, "--take", 24, "--every", 5]
    wrong, last = [], LAYERS[name] - 1
    for touch, parted in ((f"9:{last}:experts:scale=1", None), (f"9:{last}:experts:off", [9, last, "ffn_block"]), ("9-11:1:block@3+4:add=0.5", [9, 1, "attn_block"]), (f"0:{last}:middle:scale=0.5", [0, last, "res_mid"])):
        code, lines = call(*base, "--touch", touch, "--write", 4, "--stop", "winner", "--stop", "margin=1e9")
        end = lines[-1] if lines else {}
        words = [x for x in lines if x["event"] == "word"]
        stops = [x["word"] for x in lines if x["event"] == "stop"]
        if code or end.get("event") != "debug":
            wrong.append(f"{touch}: exit {code} {end}")
            continue
        first = int(touch.split(":")[0].split("-")[0])
        changed = [x["word"] for x in words if x["winner"][0] != x["winner"][1]]
        if end["parted"] != parted or len(words) != 28 - first:
            wrong.append(f"{touch}: parted at {end['parted']}")
        if stops != [changed[0] if changed else -1, first]:
            wrong.append(f"{touch}: stops {stops}")
        if parted is None and any(x["divergence"] or any(x["layer_gaps"]) for x in words):
            wrong.append(f"{touch}: a null touch has an effect")
        if parted and any(words[0]["layer_gaps"][:parted[1]]):
            wrong.append(f"{touch}: something changed under the touched layer")
    for bad in ("9:99:block:off", "9:0:nowhere:off", "9:0:head:off", "99:0:block:off", "9:0:block:scale=x"):
        if call(*base, "--touch", bad)[0] != 1:
            wrong.append(f"{bad} was not refused")
    return wrong


bad = 0
with ThreadPoolExecutor(6) as pool:
    if not PLANTED:
        results = list(zip(CASES, pool.map(lambda case: tape(BUILD / "test_tape", case), CASES)))
        totals = {}
        for case, (end, wrong) in results:
            if wrong:
                bad += 1
                print("FAIL", *case, "; ".join(sorted(wrong)), end or "")
            for key, value in (end or {}).items():
                if isinstance(value, list):
                    old = totals.get(key, [0, 0])
                    totals[key] = [old[0] + value[0], old[1] + value[1]]
        print(f"{len(results) - bad} of {len(results)} cases ok; wrong of tried: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in totals.items()))
        cases = [(n, m) for n in LAYERS for m in MODES]
        for case, wrong in zip(cases, pool.map(lambda case: program(*case), cases)):
            bad += bool(wrong)
            print("program", *case, "ok" if not wrong else wrong)
    for name in PLANTED:
        run = lambda case: tape(BUILD / f"tape_{name}", case)
        results = list(pool.map(run, SMALL))
        if not any(wrong for _, wrong in results):  # The long ones cost the most: only when the others see nothing.
            results += list(pool.map(run, [case for case in CASES if case not in SMALL]))
        seen = [wrong for _, wrong in results if wrong]
        bad += not seen
        print(f"planted {name}: seen in {len(seen)} of {len(results)} by {', '.join(sorted(set().union(*seen))) if seen else 'NOTHING'}")
sys.exit(1 if bad else 0)
