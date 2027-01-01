"""The cut of the text is the one the file names, and a file with another one is refused.
test_tokenizer.py [QWEN4_FIRST_PART.gguf]   without the file: little vocabularies made here. With it: also the ids of Qwen's own encoder."""
import os, pathlib, struct, sys, tempfile
sys.path.insert(0, os.environ.get("PANEL") or str(pathlib.Path(__file__).resolve().parent.parent / "panel"))
import tokenizer as T
bad = 0

def check(name, right, seen=""):
    global bad
    bad += not right; print("ok   " if right else "WRONG", name, "" if right else ascii(seen))

def write(path, **changed):
    """A GGUF with keys only: the 256 bytes, then a few words. `whole` is in the vocabulary but no merge reaches it."""
    byte = [T.B2U[b] for b in range(256)]; spell = lambda s: "".join(T.B2U[b] for b in s.encode())
    words = ["ab", "whole", spell("é"), spell("ſ"), "<|im_end|>"]; tokens = byte + words
    keys = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": [1] * (len(tokens) - 1) + [3],
            "tokenizer.ggml.merges": ["a b", " ".join(spell("é")), " ".join(spell("ſ"))]}
    for k, v in changed.items():
        if v is None: del keys["tokenizer.ggml." + k]
        else: keys["tokenizer.ggml." + k] = v
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode(); out = struct.pack("<IIQQ", 0x46554747, 3, 0, len(keys))
    for k, v in keys.items():
        out += text(k)
        if isinstance(v, str): out += struct.pack("<I", 8) + text(v)
        elif isinstance(v[0], str): out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(map(text, v))
        else: out += struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    path.write_bytes(out); return str(path)

def said(path):
    try: T.Tokenizer(path)
    except Exception as e: return f"{type(e).__name__}: {e}"
    return "opened"

with tempfile.TemporaryDirectory() as folder:
    f = pathlib.Path(folder); four, five = T.Tokenizer(write(f / "4", pre="qwen4")), T.Tokenizer(write(f / "5", pre="qwen35"))
    names = lambda t, s: [t.get_bytes(i).decode("utf-8", "replace") for i in t.encode(s)]; both = (("qwen4", four), ("qwen35", five))
    check("qwen4 keeps a word of the vocabulary whole", four.encode("whole") == [257], names(four, "whole"))
    check("qwen35 only follows the merges", names(five, "whole") == list("whole"), names(five, "whole"))
    check("qwen4 does not join a letter and its accent", four.encode("e\u0301") == [101, *"\u0301".encode()], four.encode("e\u0301"))
    check("qwen35 joins them", five.encode("e\u0301") == [258], five.encode("e\u0301"))
    for name, t in both:
        check(name + ": merges", names(t, "abab") == ["ab", "ab"], names(t, "abab"))
        check(name + ": a control token in the text stays text", 260 not in t.encode("<|im_end|>"), t.encode("<|im_end|>"))
        cut = lambda s: [s[m.start():m.end()] for m in T.CUT.finditer(T.classes(s))]
        check(name + ": nothing is lost", all("".join(map(T.Writer(t).add, t.encode(s))) == s for s in ("a b\n\n c\t1234 'S ok!!\r\n  ", "日本 12 é ſ \x1c\x1f", "")), "")
    check("each digit alone; the last space goes with the word", cut("ab 12  cd") == ["ab", " ", "1", "2", " ", " cd"], cut("ab 12  cd"))
    check("'s and 'ſ are cut from the next word", cut("'sab") == ["'s", "ab"] and cut("'ſab") == ["'ſ", "ab"], cut("'ſab"))
    check("only the common space goes with the sign after it", cut("a\t/ /\xa0/\u3000}") == ["a", "\t", "/", " /", "\xa0", "/", "\u3000", "}"], cut("a\t/ /\xa0/\u3000}"))
    check("1C to 1F are not spaces", cut("a \x1c!\x1f\n") == ["a", " \x1c!\x1f\n"], cut("a \x1c!\x1f\n"))
    for name, changed, word in (("another cut", dict(pre="llama-bpe"), "'llama-bpe'"), ("a cut with a name that starts the same", dict(pre="qwen45"), "'qwen45'"),
                                ("no cut named", dict(pre=None), "pre None"), ("another kind of tokenizer", dict(model="llama"), "model 'llama'"), ("no kind", dict(model=None), "model None")):
        got = said(write(f / "x", **changed)); check("refused: " + name, got.startswith("ValueError: ") and word in got and "qwen35" in got, got)

if len(sys.argv) > 1:  # Ids of the encoder of Qwen (tiktoken) for Qwen4-35B-A3B, as gufo 0.42 keeps them in tokenizer_test.cpp.
    t = T.Tokenizer(sys.argv[1])
    for text, ids in (("加拿大", [108918]), ("新加坡", [109160]), ("俱乐部", [104328]), (" документа", [159782]), (" بسبب", [172760]), (" terdapat", [172420]), (" çeşit", [164333]),
                      ("俱乐部 新加坡 加拿大 阿拉伯", [104328, 220, 95882, 95984, 98091, 220, 95984, 97048, 95779, 220, 96970, 96406, 98213])):
        check("as the encoder of Qwen: " + ascii(text), t.encode(text) == ids, t.encode(text))
print("TOKENIZER", bad, "wrong"); sys.exit(bool(bad))
