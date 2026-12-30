"""What the model asks itself about a conversation before it sleeps. Only for the solve: nothing of it goes to the circuit's file."""
import re
import make_probes as M
REQUEST = """Below is a part of a conversation between USER and YOU. You will keep this part in your memory, and then the text will be erased. Write questions to train this memory.

Go through the whole part, from beginning to end, without skipping anything: each name, number, time, place, object, colour, material, decision, request, reason, who said what, and also the way each one speaks. What the user told you comes first in importance. Write up to %d facts, in the order they appear, one per line, in the format
FACT|QUESTION 1|QUESTION 2|QUESTION 3|ANSWER

The three questions are about THE SAME fact, written in very different ways, as the user would ask you ("I" is the user, "you" is you). The question must make sense by itself, without the text, and must not contain the answer. The answer is short, up to 10 words. Write in the language of the conversation. Only the lines, with no title and no comment.

Example, from another conversation:
1|Where did Martha from the story hide the key?|If I want to open Martha's door, where do I look for the key?|What object was the hiding place of Martha's key?|Inside the living room clock.
2|What did I ask you to do with the plants?|What was my request about the garden?|Which task about the plants was left to you?|Water them only on Sundays.

Text:
%s"""
OPENERS = ["hi, i'm back", "what have we talked about so far?", "who am i to you?", "remind me what i told you"]
flat = lambda s: re.sub(r"\W+", " ", s.lower()).strip()

def stretches(messages, most=3200):
    """The talk as text, in parts of about 900 tokens, cut between messages."""
    parts = [""]
    for m in messages:
        if m["role"] not in ("user", "assistant") or not m["text"].strip(): continue
        said = ("USER: " if m["role"] == "user" else "YOU: ") + m["text"].strip()
        if parts[-1] and len(parts[-1]) + len(said) > most: parts.append("")
        parts[-1] += said + "\n\n"
    return [p.strip() for p in parts if p.strip()]

def request(part):
    wish = max(5, round(len(part) / 280)); return "<|im_start|>system\nAnswer exactly in the format requested.<|im_end|>\n" + M.turn(REQUEST % (wish, part)), 90 * wish

def read(answer):
    facts = []
    for line in answer.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 5 and all(c[1:]) and not re.match(r"(?i)(question|pergunta) ?[123]\b", c[1]) and not any(flat(c[4]) in flat(q) for q in c[1:4]): facts.append(dict(asks=c[1:4], answer=c[4]))
    return facts

def probe(C, kind, fold, q, a):
    """a: text, or the tokens it wrote."""
    head = C.encode(M.turn(q)); whole = head + a if isinstance(a, list) else C.encode(M.turn(q) + a + "<|im_end|>")
    return f"probe {kind} {fold} {len(C.encode('<|im_start|>user' + chr(10)))} {len(head) - 1} {' '.join(map(str, whole))}"
