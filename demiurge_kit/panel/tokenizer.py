"""The tokenizer inside the GGUF file, in plain Python. Same cut as the engine of the Strix (test_tokenizer.py)."""
import codecs, functools, re, struct, unicodedata

SIZES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

def read_keys(path):
    with open(path, "rb") as f:
        rd = lambda s: struct.unpack("<" + s, f.read(struct.calcsize("<" + s)))
        text = lambda: f.read(rd("Q")[0]).decode("utf-8", "replace")
        def value(kind):
            if kind == 8: return text()
            if kind == 9:
                item, count = rd("IQ")
                return [value(item) for _ in range(count)]
            return rd(SIZES[kind])[0]
        f.read(8); _, count = rd("QQ")
        return {text(): value(rd("I")[0]) for _ in range(count)}

plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
B2U = {b: chr(b) for b in plain}
for n, b in enumerate([b for b in range(256) if b not in B2U]): B2U[b] = chr(256 + n)
U2B = {u: b for b, u in B2U.items()}
CUT = re.compile(r"'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\na-zA-Z0]?[a-zA-Z]+|0| ?[^\sa-zA-Z0]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

def classes(text):  # Letters and marks -> a, numbers -> 0; the rest stays, so that `re` can cut.
    out = []
    for c in text:
        k = unicodedata.category(c)[0]
        out.append(c if c in "\r\n" else " " if c.isspace() else "a" if k in "LM" and not c.isascii() else "0" if k == "N" else c if c.isascii() else "#")
    return "".join(out)

class Tokenizer:
    def __init__(self, path):
        keys = read_keys(path)
        self.tokens = keys["tokenizer.ggml.tokens"]; self.kinds = keys["tokenizer.ggml.token_type"]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.rank = {tuple(m.split(" ", 1)): i for i, m in enumerate(keys["tokenizer.ggml.merges"])}
        self.bpe = functools.lru_cache(50000)(self._bpe)

    def _bpe(self, word):
        p, far = [B2U[b] for b in word.encode("utf-8", "replace")], 1 << 40
        while len(p) > 1:
            r, i = min((self.rank.get((p[i], p[i + 1]), far), i) for i in range(len(p) - 1))
            if r == far: break
            a, b, q, j = p[i], p[i + 1], [], 0
            while j < len(p):
                if j + 1 < len(p) and p[j] == a and p[j + 1] == b: q.append(a + b); j += 2
                else: q.append(p[j]); j += 1
            p = q
        return tuple(self.ids[x] for x in p)

    def encode(self, text):
        """Plain text: the name of a control token in it stays text."""
        text = unicodedata.normalize("NFC", text); c, out = classes(text), []
        for m in CUT.finditer(c): out += self.bpe(text[m.start():m.end()])
        return out

    def get_bytes(self, token):
        return self.tokens[token].encode() if self.kinds[token] != 1 else bytes(U2B[u] for u in self.tokens[token])

class Writer:
    """Tokens to text as they come: half a character waits for the rest."""
    def __init__(self, tokenizer): self.tokenizer, self.decoder = tokenizer, codecs.getincrementaldecoder("utf-8")("replace")
    def add(self, token): return self.decoder.decode(self.tokenizer.get_bytes(token))
    def end(self): return self.decoder.decode(b"", True)
