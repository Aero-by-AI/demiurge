"""Where the experts live, how much memory the cache takes and who multiplies change the time only: the same tokens in every mode.
test_modes.py ENGINE MODEL.gguf TOKENS.txt [card]   Tiny models. card: also with the card of this machine, which has to do some of the work."""
import json, os, subprocess, sys
ENGINE, MODEL, TOKENS = sys.argv[1:4]; CARD = "card" in sys.argv[4:]; ids = open(TOKENS).read().split(); bad = 0
def run(mode, most, questions):
    env = {k: v for k, v in os.environ.items() if k not in ("HOMES", "RESOURCES", "LEARN_DIR")} | {"CARD": "0", "OMP_NUM_THREADS": "4"} | dict(x.split("=") for x in mode.split())
    asked = "".join(f"ask {most} -1 {' '.join(q)}\n" for q in questions); p = subprocess.run([ENGINE, MODEL, "256", "--any-shape"], input=asked, capture_output=True, text=True, env=env, timeout=150); made, ends, homes = [], 0, {}
    for line in p.stdout.splitlines():
        e = json.loads(line)
        if e["event"] == "error": raise RuntimeError(e["error"])
        if e["event"] == "tokens": made += e["ids"]
        if e["event"] == "homes": homes = e
        ends += e["event"] == "end" and e["tokens"] == most
    if ends != len(questions) or len(made) != most * ends: raise RuntimeError(f"{ends} whole answers of {len(questions)}, {len(made)} tokens: {p.stderr[-300:]}")
    return made, homes, p.stderr
def compare(name, modes, most, questions, seen=lambda mode, homes, err: ""):
    global bad; truth = None
    for mode in modes:
        try: made, homes, err = run(mode, most, questions); truth = truth or made; wrong = "" if made == truth else "other tokens"; wrong = wrong or seen(mode, homes, err)
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as e: wrong = str(e)
        bad += bool(wrong); print("FAIL" if wrong else "ok  ", name, mode, wrong, flush=True)
start = [ids[:40]]; three = [ids[a:a + 40] for a in (0, 40, 80)] if len(ids) >= 120 else start
compare("memory", ["CACHE_GB=0.03", "CACHE_GB=0", "CACHE_GB=0.006", "RESOURCES=1 CACHE_GB=0.03", "RESOURCES=1 CACHE_GB=0.03 LOOK=0.001 RESERVE_GB=1000", "RESOURCES=1 CACHE_GB=0.03 LOOK=0.001 START_GB=1000 RESERVE_GB=0 GROW_GB=0 CALM=0",
    "HOMES=auto CACHE_GB=0.03", "HOMES=auto CACHE_GB=0.006", "HOMES=auto", "HOMES=auto RESOURCES=1"], 60, start)
if CARD:  # HOME_MARGIN=1000: a tiny piece of a file held in memory comes faster than from any card, and the rule rightly refuses the card there.
    k = "CARD=1 HOMES=auto HOME_MARGIN=1000 HOME_BLOCK=16"; opened = lambda mode, homes, err: "the card did not open: " + err[-200:] if "CARD=1" in mode and "card: output layer yes" not in err else ""
    compare("card", ["CARD=0 CACHE_GB=0.03", "CARD=1 CACHE_GB=0.03", "CARD=1 CARD_LINEAR=1 CACHE_GB=0.03", "CARD=1 CARD_LINEAR=1 RESOURCES=1 CACHE_GB=0.03", "CARD=1 HOMES=auto CACHE_GB=0.00106", k + " CACHE_GB=0.00100", k + " CACHE_GB=0.00106", k + " CACHE_GB=0.00112", k + " CACHE_GB=0.00106 CARD_GB=0.0002"], 200, start, opened)
    def questions(mode, homes, err):
        taken = homes.get("question_from_card", 0); return opened(mode, homes, err) or ("the question took from the card" if "QUESTION_CARD=0" in mode and taken else "no expert came from the card" if mode == k + " CACHE_GB=0.00106" and not taken else "")
    compare("three questions", ["CARD=0 CACHE_GB=0.03", "CARD=1 CACHE_GB=0.03", k + " CACHE_GB=0.00106", k + " CACHE_GB=0.00106 QUESTION_CARD=0", k + " CACHE_GB=0.00106 CARD_GB=0.0002"], 60, three, questions)
    if os.environ.get("CARD_BACKEND") == "hip": compare("experts on the card", ["CARD=0 CACHE_GB=0.03", k + " CACHE_GB=0.03 CARD_EXPERTS=1", "CARD=1 CARD_EXPERTS=1 CACHE_GB=0.00106"], 60, three, opened)
print("FAIL" if bad else "PASS", bad); sys.exit(bad > 0)
