"""Taking pieces out, on the tiny models. usage: test_out.py BUILD_DIR TINY_DIR [--planted NAME...]     exit 1 like test_trace.py"""
import json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
BUILD, TINY = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
PLANTED = sys.argv[4:] if "--planted" in sys.argv else []
NAMES = ("fused3", "split_ties", "allq8", "no_ple")
ENV = dict(os.environ, OMP_NUM_THREADS="1")
def call(*args):
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=100, env=ENV)
    try: return done.returncode, [json.loads(x) for x in done.stdout.splitlines()]
    except ValueError: return done.returncode, []
def files(name):
    return str(sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0]), str(TINY / f"{name}.tokens.txt")
def knock(program, name, mode, take):
    code, lines = call(program, *files(name), mode, take)
    if not lines or "weights" not in lines[-1]: return None, [f"exit {code} {lines[-1:]}"]
    return lines[-1], [] if lines[-1]["ok"] and code == 0 else [str(lines[-1])]
def whole(name, mode):
    code, lines = call(BUILD / "dq_knock", *files(name), "--any-shape", "--mode", mode, "--seed", 7, "--least", 0, "--all", "--origin")
    if code or not lines or lines[-1]["event"] != "end": return ["exit %s %s" % (code, lines[-1:])]
    wrong, start = [], lines[0]
    knocks = [x for x in lines if x["event"] == "knock"]
    if [x["margin"] for x in knocks if x["list"] == "none"] != [start["margin"]]: wrong.append("taking nothing out changed the margin")
    pieces = [x for x in lines if x["event"] == "piece"]
    alone = [x["margin"] for x in knocks if x["list"] == "all"]
    if len(alone) != len(pieces): wrong.append("not every piece was taken out")
    where = {(p["kind"], p["layer"], p["index"]): m for p, m in zip(pieces, alone)}
    for x in lines:
        if x["event"] == "list" and x["list"] != "origin":
            single = [k["margin"] for k in knocks if k["list"] == x["list"] and k["test"] == "alone"]
            if single != [where[tuple(p[:3])] for p in x["pieces"]]: wrong.append("a piece alone differs between the two ways, " + x["list"])
        if x["event"] == "draw":
            top = next(y for y in lines if y["event"] == "list" and y["list"] == x["list"])["pieces"]
            if any(p[:4] in [q[:4] for q in top] for p in x["pieces"]) or len({tuple(p[:4]) for p in x["pieces"]}) != len(x["pieces"]): wrong.append("a draw repeats a piece")
            if len(x["pieces"]) + x["missing"] != len(top) or sorted(p[0] for p in x["pieces"]) != sorted(p[0] for p in top) and not x["missing"]: wrong.append("a draw of another kind")
    if not {"direct", "path", "size", "origin"} <= {x["list"] for x in lines if x["event"] == "list"}: wrong.append("a list is missing")
    return wrong
def sweep(program):
    cases = [(n, m, t) for n in NAMES for m in ("float32", "decode", "fast") for t in (1, 6, 30)]
    with ThreadPoolExecutor(4) as pool: return [(c, *r) for c, r in zip(cases, pool.map(lambda c: knock(program, *c), cases))]
bad = 0
if not PLANTED:
    results = sweep(BUILD / "test_knock")
    for case, end, wrong in results:
        if wrong: bad += 1; print("FAIL", *case, *wrong)
    ends = [e for _, e, _ in results if e]
    print(f"{len(results) - bad} of {len(results)} ok\tworst against scaled weights {max(e['weights'] for e in ends):.1e}, on an earlier word {max(e['earlier'] for e in ends):.1e}\tchanged {sum(e['changed'] for e in ends)} of {sum(e['tries'] for e in ends)}, rerouted {sum(e['rerouted'] for e in ends)}")
    cases = [(n, m) for n in NAMES for m in ("decode", "fast")]
    with ThreadPoolExecutor(4) as pool:
        for case, wrong in zip(cases, pool.map(lambda c: whole(*c), cases)):
            bad += bool(wrong); print("program", *case, "ok" if not wrong else wrong)
for name in PLANTED:
    seen = sum(bool(w) for _, _, w in sweep(BUILD / f"knock_{name}"))
    bad += not seen
    print(f"planted {name}: seen in {seen} of 36" + ("" if seen else "   NOT SEEN"))
sys.exit(1 if bad else 0)
