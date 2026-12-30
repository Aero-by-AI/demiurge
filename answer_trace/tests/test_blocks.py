"""The trace read many words at a time against the program of before, one word at a time: every printed line equal, number by number.
usage: test_blocks.py BUILD_DIR TINY_DIR [--planted NAME...]     BUILD_DIR has dq_old (your dq_trace of before a change), dq_trace, blocks_NAME (planted). exit 1 like test_trace.py"""
import json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
BUILD, TINY = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
PLANTED = sys.argv[4:] if "--planted" in sys.argv else []
if not (BUILD / "dq_old").exists(): sys.exit("no dq_old: this one compares two versions of dq_trace. Compile the older one with that name")
NEW = {"read_seconds", "path_seconds", "trace_seconds", "block", "record_mb"}  # Times, and what only the new one prints.
def call(program, name, *args):
    f = sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0]
    done = subprocess.run([str(program), str(f), str(TINY / f"{name}.tokens.txt"), "--any-shape", *map(str, args)], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=80, env=dict(os.environ, OMP_NUM_THREADS="2"))
    try: lines = [json.loads(x) for x in done.stdout.splitlines()]
    except ValueError: lines = []
    return done.returncode, [{k: v for k, v in x.items() if k not in NEW} for x in lines]
CASES = [(n, m, t, h) for n in ("fused3", "split_ties", "allq8", "no_ple") for m in ("float32", "decode", "fast") for t in (1, 2, 13, 40, 0) for h in (False, True)]
def args(case): n, m, t, h = case; return ["--mode", m, "--check", "--path", "--top", 0, *(["--take", t] if t else []), *(["--halves"] if h else [])]
with ThreadPoolExecutor(5) as pool: want = dict(zip(CASES, pool.map(lambda c: call(BUILD / "dq_old", c[0], *args(c)), CASES)))
broken = [c for c, (code, lines) in want.items() if code or len(lines) < 5]
def judge(program, blocks):
    jobs = [(c, b) for c in CASES for b in blocks]
    with ThreadPoolExecutor(5) as pool: got = list(pool.map(lambda j: call(program, j[0][0], *args(j[0]), "--block", j[1]), jobs))
    return [(j, g) for j, g in zip(jobs, got) if g != want[j[0]]], len(jobs)
bad = len(broken)
if broken: print("the program of before failed in", broken[:3])
if not PLANTED:
    wrong, count = judge(BUILD / "dq_trace", (0, 1, 5, 64)); bad += len(wrong)
    print(f"{count - len(wrong)} of {count} equal, {sum(len(l) for _, l in want.values())} lines in each block size, words up to {max(l[-1]['words'] for _, l in want.values())}")
    for (case, block), (code, lines) in wrong[:6]:
        first = next(((a, b) for a, b in zip(want[case][1], lines) if a != b), (len(want[case][1]), len(lines)))
        print("DIFFERENT", case, "block", block, "exit", code, str(first)[:420])
for name in PLANTED:
    wrong, count = judge(BUILD / f"blocks_{name}", (5, 64)); bad += not wrong
    print(f"planted {name}: seen in {len(wrong)} of {count}" + ("" if wrong else "   NOT SEEN"))
sys.exit(bad > 0)
