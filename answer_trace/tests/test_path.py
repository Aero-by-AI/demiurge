"""Level 2 on the tiny models: the sum over the entries, the walk back against the
held model run forward, and level 1 where both levels must agree.

usage: test_path.py BUILD_DIR TINY_DIR [--planted NAME...]     exit 1 like test_trace.py
"""
import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BUILD, TINY = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
PLANTED = sys.argv[4:] if "--planted" in sys.argv else []
SHAPES = {"fused3": (8, 4, 4, 3, 1), "split_ties": (4, 6, 2, 4, 1), "allq8": (4, 8, 6, 5, 1), "no_ple": (4, 2, 2, 8, 0)}
LENGTHS = (1, 2, 5, 13, 40, 0)
ENV = dict(os.environ, OMP_NUM_THREADS="2")


def files(name):
    return str(sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0]), str(TINY / f"{name}.tokens.txt")


def call(*args):
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=80, env=ENV)
    try:
        return done.returncode, [json.loads(x) for x in done.stdout.splitlines()]
    except ValueError:
        return done.returncode, []


def run_sum(program, name, mode, take, halves):
    code, lines = call(program, *files(name), "--any-shape", "--mode", mode, "--check", "--path", "--top", 0, *(["--take", take] if take else []), *(["--halves"] if halves else []))
    if code or not lines or lines[-1]["event"] != "answer":
        return None, [f"exit {code} {lines[-1:]}"]
    end, answer, wrong = next(x for x in lines if x["event"] == "path"), lines[-1], []
    pieces = [x for x in lines if x["event"] == "path_piece"]
    if not end["gap"] <= end["allowed"]:
        wrong.append(f"sum: gap {end['gap']:.2e}, allowed {end['allowed']:.2e}")
    if not max(end["layer_gap"]) <= end["allowed"]:
        wrong.append(f"layer: gap {max(end['layer_gap']):.2e} before layer {end['layer_gap'].index(max(end['layer_gap']))}")
    if not end["ple_gap"] <= 1e-5 or end["route_misses"]:
        wrong.append(f"redone: ple_gap {end['ple_gap']:.1e}, route misses {end['route_misses']}")
    if not answer["same_bits"]:
        wrong.append("the trace changed the answer")
    if abs(sum(end["entries"]) + sum(end["rows"]) + end["input_rounding"] + end["half_rounding"] - end["sum"]) > 1e-6 * (1 + end["sizes"]):
        wrong.append("the printed parcels do not add up to the printed sum")
    # Nothing comes after the experts of the last layer, so there the levels are the same number.
    last, word = SHAPES[name][0] - 1, answer["words"] - 1
    one = {(p["kind"], p["index"]): p["credit"] for p in lines if p["event"] == "piece" and p["layer"] == last and p["kind"] in ("expert", "shared")}
    two = {(p["kind"], p["index"]): p["credit"] for p in pieces if p["layer"] == last and p["word"] == word and p["kind"] in ("expert", "shared")}
    scale = max(map(abs, one.values()))
    if one.keys() != two.keys() or any(abs(one[k] - two[k]) > 1e-5 * scale + 1e-9 for k in one):
        wrong.append("levels differ in the last layer")
    return end, wrong


def run_frozen(program, name, mode, take, halves):
    code, lines = call(program, *files(name), mode, take, *(["halves"] if halves else []))
    if not lines or "worst_layer" not in lines[-1]:
        return None, [f"exit {code} {lines[-1:]}"]
    end = lines[-1]
    return end, [] if code == 0 and end["ok"] else [f"frozen: layer {end['worst_layer']}, rows {end['rows']}"]


def sweep(trace, frozen):
    sums = [(n, m, t, h) for n in SHAPES for m in ("float32", "decode", "fast") for t in LENGTHS for h in (False, True)]
    ways = [(n, m, t, h) for n in SHAPES for m in ("float32", "decode") for t in (1, 14) for h in (False, True)]
    with ThreadPoolExecutor(6) as pool:
        first = pool.map(lambda case: run_sum(trace, *case), sums)
        second = pool.map(lambda case: run_frozen(frozen, *case), ways)
        return [("sum", c, *r) for c, r in zip(sums, first)] + [("frozen", c, *r) for c, r in zip(ways, second)]


bad = 0
if not PLANTED:
    results = sweep(BUILD / "dq_trace", BUILD / "test_frozen")
    for kind, case, _, wrong in results:
        if wrong:
            bad += 1
            print("FAIL", kind, *case, "; ".join(wrong))
    for name in SHAPES:
        for mode in ("float32", "decode", "fast"):
            ends = [e for kind, c, e, _ in results if kind == "sum" and c[:2] == (name, mode) and e]
            ways = [e for kind, c, e, _ in results if kind == "frozen" and c[:2] == (name, mode) and e]
            if ends:
                print(f"{name}\t{mode}\tcases {len(ends)}\tgap {max(e['gap'] for e in ends):.1e}\tgap/allowed {max(e['gap'] / e['allowed'] for e in ends):.3f}"
                      f"\tlayer/allowed {max(max(e['layer_gap']) / e['allowed'] for e in ends):.3f}\trounding {max(abs(e['input_rounding']) for e in ends):.1e} {max(abs(e['half_rounding']) for e in ends):.1e}"
                      + (f"\tfrozen {max(e['worst_layer'] for e in ways):.1e} rows {max(e['rows'] for e in ways):.1e}" if ways else ""))
    print(f"{len(results) - bad} of {len(results)} ok")
for name in PLANTED:
    results = sweep(BUILD / f"planted_{name}", BUILD / f"frozen_{name}")
    seen = {kind: sum(bool(w) for k, _, _, w in results if k == kind) for kind in ("sum", "frozen")}
    bad += not any(seen.values())
    print(f"planted {name}: seen by the sum in {seen['sum']}, by the forward run in {seen['frozen']}" + ("" if any(seen.values()) else "   NOT SEEN"))
sys.exit(1 if bad else 0)
