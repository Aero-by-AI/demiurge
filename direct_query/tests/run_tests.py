"""Runs every test program on the tiny models and prints the final table.

usage: run_tests.py BUILD_DIR [--fast]     (exit 1 on any difference)
Works on Windows and Linux; tests/run_all.cmd and tools/build_linux.sh build first.
"""
import json
import os
import pathlib
import subprocess
import sys

BUILD = pathlib.Path(sys.argv[1]).resolve()
TINY = BUILD / "tiny"
EXE = ".exe" if sys.platform == "win32" else ""
FAST = "--fast" in sys.argv  # Also run decode with the fast matrix products.

# name -> YaRN runs besides "off": (factor, original context).
MODELS = {
    "fused3": [("4", "4096")],
    "split_ties": [("2.5", "300")],
    "allq8": [("8", "1")],  # Original so small that the ramp turns over.
    "no_ple": [],
}


def run(program, *args, fast=False):
    env = dict(os.environ, DQ_FAST="1", OMP_NUM_THREADS="4") if fast else None
    done = subprocess.run([str(BUILD / (program + EXE)), *map(str, args)], capture_output=True,
                          text=True, stdin=subprocess.DEVNULL, timeout=600, env=env)
    print(done.stdout + done.stderr, end="", flush=True)
    label = " ".join(pathlib.Path(str(a)).name for a in args) + (" [fast]" if fast else "")
    results.append((program, label, done.returncode))


def first_file(name):
    return sorted(p for p in TINY.glob("*.gguf") if p.name.split("-")[0].split(".")[0] == name)[0]


results = []
run("test_ops")
for name, yarns in MODELS.items():
    path = first_file(name)
    run("test_bind", path, "--any-shape")
    out = BUILD / "inspect" / name
    out.mkdir(parents=True, exist_ok=True)
    run("dq_inspect", path, out, "--any-shape")
    same = (out / "tensors.tsv").read_bytes() == (TINY / f"{name}.manifest.tsv").read_bytes()
    print(f"TABLE\t{name}\tour tensor table x what the writer wrote: {'equal' if same else 'DIFFERENT'}")
    results.append(("writer manifest", name, 0 if same else 1))
    for storage in ("float32", "decode"):
        for yarn in [()] + yarns:
            run("test_step", path, TINY / f"{name}.tokens.txt", storage, *yarn)
            if storage == "decode" and FAST:
                run("test_step", path, TINY / f"{name}.tokens.txt", storage, *yarn, fast=True)
    run("test_step", path, TINY / f"{name}.tokens.txt", "decode", "--control")

# The comparison of the disk reference: overlay in memory x file rewritten on disk.
SCRATCH = BUILD / "refused.overlay"


def json_lines(*args, expect=0, fast=False):
    env = dict(os.environ, OMP_NUM_THREADS="4") if fast else None
    done = subprocess.run([str(BUILD / ("dq_compare" + EXE)), *map(str, args), "--any-shape"], capture_output=True,
                          text=True, stdin=subprocess.DEVNULL, timeout=600, env=env)
    if done.returncode != expect:
        raise AssertionError(f"exit code {done.returncode}: {done.stdout[-400:]}{done.stderr[-400:]}")
    return [json.loads(line) for line in done.stdout.splitlines()]


def pick(lines, event, side=None):
    return next(x for x in lines if x["event"] == event and side in (None, x.get("side")))


def check_compare(name, mode):
    """The edited side must say what the rewritten file says; the original side, what the file says."""
    model = first_file(name)
    tokens = TINY / f"{name}.tokens.txt"
    rest = ("--mode", mode, "--top", 5, "--generate", 6, "--eos", 0)
    fast = mode == "fast"
    both = json_lines(model, tokens, "--overlay", TINY / f"{name}.overlay", *rest, fast=fast)
    alone = json_lines(model, tokens, *rest, fast=fast)
    rewritten = json_lines(TINY / "edited" / model.name, tokens, *rest, fast=fast)
    answer = lambda lines, side: [pick(lines, "side", side)[k] for k in ("top", "continuation", "ended", "tokens")]
    assert answer(both, "original") == answer(alone, "original"), "original side changed by the overlay option"
    assert answer(both, "edited") == answer(rewritten, "original"), "edited side x rewritten file"
    end = pick(both, "compare")
    assert len(end["layers"]) == {"fused3": 8, "split_ties": 4}[name], "layers in the comparison"
    assert end["max_logit_difference"] > 0 and end["kl_original_edited"] > 0 and end["kl_edited_original"] > 0, "the edit does not show"
    top = [pick(both, "side", s)["top"][0]["id"] for s in ("original", "edited")]
    assert end["first_changed"] == (top[0] != top[1]) and [end["first_original"], end["first_edited"]] == top, "first token"
    steps = [x for x in both if x["event"] == "token" and x["side"] == "edited"]
    done = [x["index"] for x in steps]
    assert done == sorted(set(done)) and done[-1] == pick(both, "side", "edited")["tokens"] <= steps[-1]["of"], "progress"
    assert not any(x["event"] in ("compare", "overlay") for x in alone), "comparison without an edit"
    bad = json_lines(model, tokens, "--overlay", tokens, expect=1)
    assert [x["event"] for x in bad] == ["error"], "a bad overlay must stop before the run"


for name in ("fused3", "split_ties"):
    model = first_file(name)
    files = (model, TINY / "edited" / model.name, TINY / f"{name}.overlay", TINY / f"{name}.tokens.txt", SCRATCH)
    run("test_overlay", *files, "float32")
    run("test_overlay", *files, "decode")
    if FAST:
        run("test_overlay", *files, "decode", fast=True)
    for mode in ("float32", "decode") + (("fast",) if FAST else ()):
        try:
            check_compare(name, mode)
            problem = ""
        except (AssertionError, KeyError, StopIteration, ValueError, OSError) as e:
            problem = f"{type(e).__name__}: {e}"
        print(f"COMPARE\t{name}\t{mode}\t{problem or 'equal to the rewritten file'}")
        results.append(("dq_compare", f"{name} {mode}", 1 if problem else 0))


def check_memory(name, mode):
    """The words followed one by one must add up to the memory the run really has."""
    env = dict(os.environ, OMP_NUM_THREADS="4")
    count = len((TINY / f"{name}.tokens.txt").read_text().split())
    done = subprocess.run([str(BUILD / ("dq_memory" + EXE)), str(first_file(name)), str(TINY / f"{name}.tokens.txt"), "--any-shape", "--mode", mode],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, env=env)
    assert done.returncode == 0, f"exit code {done.returncode}: {done.stdout[-400:]}{done.stderr[-400:]}"
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    end, layers = lines[-1], [x for x in lines if x["event"] == "layer"]
    assert end["event"] == "memory" and end["words"] == count == sum(x["event"] == "token" for x in lines), "words"
    assert end["memory_gap"] < 1e-4 and end["share_gap"] < 1e-3, f"gaps {end['memory_gap']} {end['share_gap']}"
    linear = [h for x in layers if x["linear"] for h in x["heads"]]
    assert linear and len(linear) < sum(len(x["heads"]) for x in layers), "both kinds of layer"
    for h in linear:
        assert all(k <= d * (1 + 1e-4) for k, d in zip(h["kept"], h["decayed"])), "overwriting cannot add"
        assert h["decay_low"] <= h["decay"] <= h["decay_high"] and abs(h["decayed"][0] - h["decay"]) < .5, "decay"
    assert all(abs(sum(h["delivered"]) - 1) < 1e-2 for x in layers for h in x["heads"]), "the delivery adds up to 1"
    return f"memory gap {end['memory_gap']}, share gap {end['share_gap']}, {len(linear)} heads"


for name in MODELS:
    for mode in ("float32", "decode") + (("fast",) if FAST else ()):
        try:
            said, bad = check_memory(name, mode), 0
        except (AssertionError, KeyError, IndexError, ValueError, OSError) as e:
            said, bad = f"{type(e).__name__}: {e}", 1
        print(f"MEMORY\t{name}\t{mode}\t{said}")
        results.append(("dq_memory", f"{name} {mode}", bad))

print("\n== summary")
for program, args, code in results:
    print(f"{'ok  ' if code == 0 else 'FAIL'}  {program} {args}")
bad = sum(code != 0 for _, _, code in results)
print(f"\n{len(results) - bad} of {len(results)} ok")
sys.exit(1 if bad else 0)
