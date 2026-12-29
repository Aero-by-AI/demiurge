"""The answer trace on the tiny models, then on programs with planted errors.

usage: test_trace.py BUILD_DIR TINY_DIR [--planted NAME...]
Limits: PLANO.md, written before the first run. Exit 1 when a check fails or a
planted error goes unseen.
"""
import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BUILD, TINY = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
PLANTED = sys.argv[4:] if "--planted" in sys.argv else []
# name -> layers, heads of a memory layer, of an attention layer, experts used, n-gram table.
SHAPES = {"fused3": (8, 4, 4, 3, 1), "split_ties": (4, 6, 2, 4, 1), "allq8": (4, 8, 6, 5, 1), "no_ple": (4, 2, 2, 8, 0)}
LENGTHS = (1, 2, 3, 9, 33, 64, 0)  # 0: the whole text.
STATE = 1e-5  # Relative, stream by stream: a swapped stream can keep the sum.


def count_pieces(name):
    layers, linear, attention, used, ple = SHAPES[name]
    full = layers // 4
    return 1 + ple + (layers - full) * linear + full * attention + layers * (used + 1)


def run(program, name, mode, take, words):
    model = sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0]
    args = [str(program), str(model), str(TINY / f"{name}.tokens.txt"), "--any-shape", "--mode", mode, "--check"]
    args += (["--take", str(take)] if take else []) + (["--words"] if words else [])
    done = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ, OMP_NUM_THREADS="2"))
    lines = [json.loads(x) for x in done.stdout.splitlines()]
    if done.returncode or not lines:
        return None, [f"exit {done.returncode} {done.stdout[-200:]}{done.stderr[-200:]}"]
    end, pieces, wrong = lines[-1], lines[:-1], []
    if len(pieces) != count_pieces(name) or end["pieces"] != len(pieces):
        wrong.append(f"{len(pieces)} pieces, expected {count_pieces(name)}")
    # Added again here, from what was printed.
    total = sum(p["credit"] for p in pieces) + end["input_rounding"]
    if abs(total - end["sum"]) > 1e-6 * (1 + end["sizes"]):
        wrong.append("the printed pieces do not add up to the printed sum")
    if any(abs(sum(p["streams"]) - p["credit"]) > 1e-6 * (1 + sum(map(abs, p["streams"]))) for p in pieces):
        wrong.append("streams x credit")
    if not end["margin"] >= 0:
        wrong.append("A is not the first choice")
    if not end["gap"] <= end["allowed"]:
        wrong.append(f"sum: gap {end['gap']:.2e}, allowed {end['allowed']:.2e}")
    for key in ("state_gap", "write_gap"):
        if not end[key] <= STATE:
            wrong.append(f"{key} {end[key]:.2e}")
    if words and not end["word_gap"] <= STATE:
        wrong.append(f"word_gap {end['word_gap']:.2e}")
    if end["route_misses"]:
        wrong.append(f"{end['route_misses']} route misses")
    if not end["checked"] or not end["same_bits"]:
        wrong.append("the trace changed the answer")
    return end, wrong


def sweep(program):
    cases = [(n, m, t, w) for n in SHAPES for m in ("float32", "decode", "fast") for t in LENGTHS for w in (False, True)]
    with ThreadPoolExecutor(6) as pool:
        return list(zip(cases, pool.map(lambda case: run(program, *case), cases)))


bad = 0
if not PLANTED:
    results = sweep(BUILD / "dq_trace")
    for case, (end, wrong) in results:
        if wrong:
            bad += 1
            print("FAIL", *case, "; ".join(wrong))
    for name in SHAPES:
        for mode in ("float32", "decode", "fast"):
            ends = [end for case, (end, _) in results if case[:2] == (name, mode) and end]
            top = lambda key: max(abs(e[key]) for e in ends)
            print(f"{name}\t{mode}\tcases {len(ends)}\tgap {top('gap'):.1e}\tgap/allowed {max(e['gap'] / e['allowed'] for e in ends):.3f}"
                  f"\tstate {top('state_gap'):.1e}\twrite {top('write_gap'):.1e}\tword {top('word_gap'):.1e}\trounding {top('input_rounding'):.1e}\tpieces {ends[0]['pieces']}")
    print(f"{len(results) - bad} of {len(results)} ok")
for name in PLANTED:
    results = sweep(BUILD / f"planted_{name}")
    seen = [wrong for _, (_, wrong) in results if wrong]
    kinds = sorted({w.split(" ")[0].rstrip(":") for wrong in seen for w in wrong})
    bad += not seen
    print(f"planted {name}: seen in {len(seen)} of {len(results)} by {', '.join(kinds) or 'NOTHING'}")
sys.exit(1 if bad else 0)
