"""What the model asks itself about a talk before it sleeps, and the probes made of it. The questions of the grade never enter."""
import json, re
import make_probes as M, talks

REQUEST = """Below are notes that you will keep in your memory. Later they will be erased, and somebody will ask questions. Write questions to train this memory.

Go through ALL the facts of the notes, one by one, in order, up to 9 facts at most: each name, number, date, place, reason and prohibition. For each fact write 5 lines, each one in the format
FACT|LINE|QUESTION|ANSWER

The five questions are about THE SAME fact, written in very different ways, and have THE SAME answer. The answer is short, up to 10 words. The question must not contain the answer. Write everything in %s. Only the lines, with no title and no comment.

Example of one fact, from other notes:
1|1|Where did Martha hide the key?|The key is inside the living room clock.
1|2|I need to open the door and Martha is out. Where do I look?|Inside the living room clock.
1|3|Which object in the house was the hiding place of the key?|The living room clock.
1|4|In what place was the house key put away?|Inside the living room clock.
1|5|Remind me: who or where did Martha leave the key with?|Inside the living room clock.

Notes:
%s"""

def request(t): return M.chat("Answer exactly in the format requested.", REQUEST % (M.TONGUES[t[1]], t[2]), "").split("<|im_start|>assistant")[0] + M.turn("x").split("x<|im_end|>\n")[-1]
flat = lambda s: re.sub(r"\W+", " ", s.lower()).strip()

def read(text, t):
    graded = {flat(q) for q, _ in t[3]}; rows = []; dropped = 0
    for line in text.splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) != 4 or not c[1].isdigit() or not c[2] or not c[3]: continue
        if flat(c[2]) in graded: dropped += 1; continue
        k = (int(c[1]) - 1) % 5; rows.append(("check" if k == 4 else "fit", k % 4, c[2], c[3])) # Some lines come numbered from 1 to 45.
    return rows, dropped

def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n

def lines(C, rows, words=None):
    """`probe` orders. words: a text to learn from instead of the questions (control)."""
    start = common(C.encode(M.turn("Blue")), C.encode(M.turn("7 x"))); out = []
    def add(kind, fold, q, a):
        head, whole = C.encode(M.turn(q)), C.encode(M.turn(q) + a + "<|im_end|>"); out.append(f"probe {kind} {fold} {start} {len(head) - 1} {' '.join(map(str, whole))}")
    if words is None:
        for kind, fold, q, a in rows: add(kind, fold, q, a)
    else:
        for i, s in enumerate(x for x in re.split(r"(?<=[.:])\s+", words) if len(x) > 12):
            ids = C.encode(s); out.append(f"probe fit {i % 4} 0 0 {' '.join(map(str, ids))}")
        for kind, fold, q, a in rows:
            if kind == "check": add(kind, fold, q, a)
    half = len(M.GUARDS) // 2
    for i, (q, a) in enumerate(M.GUARDS): add("guard" if i < half else "leak", i % 4, q, a)
    return out
