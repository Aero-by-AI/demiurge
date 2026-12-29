"""Is the A2 test able to see a mistake? Breaks one thing in a COPY of src/,
rebuilds test_step and expects it to fail. Run from an MSVC prompt after
run_all.cmd (check_mutations.cmd does both steps). Nothing in src/ changes.
"""
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "mutant"
TINY = ROOT / "build" / "tiny"
A = ("fused3-00001-of-00003.gguf", "fused3", "decode")
B = ("split_ties.gguf", "split_ties", "decode")
C = ("allq8-00001-of-00002.gguf", "allq8", "decode")
D = ("no_ple.gguf", "no_ple", "decode")
Y = ("fused3-00001-of-00003.gguf", "fused3", "float32", "4", "4096")

MUTANTS = [
    ("sum in float instead of double", "Ops.h", "double sum = 0;\n\tfor (uint64_t i = 0; i < count; i++)\n\t\tsum += (double)a[i] * (double)b[i];", "float sum = 0;\n\tfor (uint64_t i = 0; i < count; i++)\n\t\tsum += a[i] * b[i];", A),
    ("input scale not rounded to half", "Ops.h", "float stored = RoundHalf(scale);", "float stored = scale;", A),
    ("round half to even", "Ops.h", "std::round(x[i] / scale)", "std::nearbyint(x[i] / scale + 1e-7f)", A),
    ("router not rounded to half", "Ops.h", "storage == STORAGE_DECODE && halfWeights", "false && halfWeights", A),
    ("KV not rounded to half", "Step.h", "\t\tRoundHalfList(value);\n", "", A),
    ("pooled index keys not rounded", "Step.h", "\t\t\tRoundHalfList(pooled);\n", "\t\t\t;\n", A),
    ("equal blocks: newer wins", "Step.h", "a.second < b.second", "a.second > b.second", D),
    ("equal experts: lower index wins", "Step.h", "return share[a] > share[b];", "return share[a] != share[b] ? share[a] > share[b] : a < b;", B),
    ("block of zeros not special", "Ops.h", "\t\tif (peak == 0)\n\t\t\tcontinue;\n", "", A),
    ("pruning starts one block late", "Step.h", "if (complete > budget)", "if (complete > budget + 1)", A),
    ("EOS does not erase older tokens", "Ngram.h", "context[back] = erased ? c.pleEos : (uint64_t)previous;", "context[back] = previous < 0 ? c.pleEos : (uint64_t)previous;", A),
    ("current EOS erases the past", "Ngram.h", "bool erased = false;", "bool erased = (uint32_t)token == c.pleEos;", A),
    ("PLE history one token off", "Step.h", "history - back) % history", "history - back + 1) % history", A),
    ("alpha before beta", "ModelBind.h", "layer.ssmBeta = TakeRows(fused, 0, valueHeads);\n\t\tlayer.ssmAlpha = TakeRows(fused, valueHeads, valueHeads);", "layer.ssmAlpha = TakeRows(fused, 0, valueHeads);\n\t\tlayer.ssmBeta = TakeRows(fused, valueHeads, valueHeads);", A),
    ("value head reads key head h / 2", "Step.h", "(h % c.ssmKeyHeads)", "(h * c.ssmKeyHeads / c.ssmValueHeads)", C),
    ("conv sum: past first", "Step.h", "float sum = taps[past] * projected[channel];\n\t\tfor (uint32_t k = 0; k < past; k++)\n\t\t\tsum += taps[k] * state.conv[(size_t)k * channels + channel];", "float sum = 0;\n\t\tfor (uint32_t k = 0; k < past; k++)\n\t\t\tsum += taps[k] * state.conv[(size_t)k * channels + channel];\n\t\tsum += taps[past] * projected[channel];", A),
    ("YaRN magnitude ignored", "Ops.h", "cosine *= yarn.magnitude;", "", Y),
    ("ScaleRmsNorm: gamma first", "Ops.h", "x[i] = x[i] * scale * gamma[i];", "x[i] = x[i] * (scale * gamma[i]);", A),
]

caught = 0
for title, name, old, new, case in MUTANTS:
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(ROOT / "src", WORK / "src")
    (WORK / "tests").mkdir()
    for f in ("test_step.cpp", "Compare.h"):
        shutil.copy(ROOT / "tests" / f, WORK / "tests" / f)
    target = WORK / "src" / name
    text = target.read_text(encoding="utf-8")
    if old not in text:
        sys.exit(f"text to break not found: {title}")
    target.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    exe = WORK / "test_step.exe"
    subprocess.run(["cl", "/nologo", "/std:c++20", "/O2", "/EHsc", "/fp:precise", "/utf-8", "/w", "/I", str(ROOT / "oracle"),
                    str(WORK / "tests" / "test_step.cpp"), f"/Fo:{WORK}\\", f"/Fe:{exe}", str(ROOT / "build" / "oracle.lib")],
                   check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=200)
    done = subprocess.run([str(exe), str(TINY / case[0]), str(TINY / f"{case[1]}.tokens.txt"), *case[2:]],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=200)
    different = done.stdout.split("DIFFERENT ")[-1].split()[0]
    first = done.stdout.split("first: ")[-1].strip() if "first: " in done.stdout else "-"
    caught += done.returncode == 1 and different != "0"
    print(f"{'caught' if different != '0' else 'MISSED'}\t{title}\t{case[1]}\t{different}\t{first}", flush=True)
shutil.rmtree(WORK, ignore_errors=True)
print(f"{caught} of {len(MUTANTS)} mistakes caught")
sys.exit(0 if caught == len(MUTANTS) else 1)
