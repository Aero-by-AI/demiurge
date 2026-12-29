"""Writes the tiny synthetic qwen4exp models of test A2, as real GGUF files.

The GGUF writer is by hand (no `gguf` package here). For each model it writes
the shard(s), <name>.tokens.txt (the token sequence) and <name>.manifest.tsv
(what went into the tensor table, to check the readers against the writer).
For the models in EDITS also <name>.overlay and edited/, see write_edit.

usage: make_tiny.py OUTPUT_DIR
"""
import pathlib
import struct
import sys

import numpy as np

F32, F16, Q8_0, IQ4_NL, BF16 = 0, 1, 8, 20, 30
U16, U32, I32, REAL, TEXT, LIST, U64 = 2, 4, 5, 6, 8, 9, 10
ALIGN = 32


# ---------------------------------------------------------------- GGUF writer
def text(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def item(kind, v):
    if kind == TEXT:
        return text(v)
    return struct.pack({U16: "<H", U32: "<I", I32: "<i", REAL: "<f", U64: "<Q"}[kind], v)


def entry(key, kind, v):
    if isinstance(v, (list, tuple)):
        return text(key) + struct.pack("<IIQ", LIST, kind, len(v)) + b"".join(item(kind, x) for x in v)
    return text(key) + struct.pack("<I", kind) + item(kind, v)


def write_shard(path, meta, tensors):
    """tensors: (name, type, dims, payload). Returns the payload offsets."""
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta))
    head += b"".join(entry(*m) for m in meta)
    at, table, body = 0, b"", b""
    offsets = []
    for name, kind, dims, payload in tensors:
        table += text(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        table += struct.pack("<IQ", kind, at)
        offsets.append(at)
        padded = payload + bytes(-len(payload) % ALIGN)
        body += padded
        at += len(padded)
    head += table
    head += bytes(-len(head) % ALIGN)
    path.write_bytes(head + body)
    return [len(head) + o for o in offsets]


# ------------------------------------------------------------------- encoders
def encode(kind, x, rng):
    x = np.asarray(x, dtype=np.float32)
    if kind == F32:
        return x.tobytes()
    if kind == F16:
        return x.astype(np.float16).tobytes()
    if kind == BF16:
        return (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    blocks = x.reshape(-1, 32)
    peak = np.abs(blocks).max(axis=1)
    if kind == Q8_0:
        scale = (peak / 127).astype(np.float16)
        safe = np.where(scale == 0, 1, scale).astype(np.float32)
        codes = np.clip(np.rint(blocks / safe[:, None]), -127, 127).astype(np.int8)
        out = np.empty((len(blocks), 34), np.uint8)
        out[:, :2] = scale.view(np.uint8).reshape(-1, 2)
        out[:, 2:] = codes.view(np.uint8)
        return out.tobytes()
    if kind == IQ4_NL:  # Random codes: only the scale follows x.
        out = np.empty((len(blocks), 18), np.uint8)
        out[:, :2] = (peak / 127).astype(np.float16).view(np.uint8).reshape(-1, 2)
        out[:, 2:] = rng.integers(0, 256, (len(blocks), 16), dtype=np.uint8)
        return out.tobytes()
    raise ValueError(kind)


# --------------------------------------------------------------------- models
MODELS = [
    # Like the real file: fused tensors, three shards (the first has no
    # tensor), its mix of formats, PLE with 16 heads, separate output.
    dict(name="fused3", seed=1, shards=3, fused=True, layers=8, draft=0, hidden=64, rank=32,
         heads=4, kv=2, dim=32, rotary=16, sections=[3, 3, 2, 0], theta=1e7,
         iheads=4, idim=16, topk=32, ratio=4, kernel=4, sdim=16, skeys=2, svalues=4,
         experts=8, used=3, ff=32, shared=32, vocab=300, output=True, context=262144,
         ple=dict(layer=1, ngram=3, per=8, dim=32, kernel=4, eos=5),
         dense=Q8_0, mix_attn=Q8_0, mix_ffn=BF16, gates=BF16, expert=Q8_0, conv=BF16, table=IQ4_NL,
         embd=Q8_0, tokens=160),
    # Everything apart, BF16/F16/F32 projections, tied output, equal router
    # rows (ties), other ratio, PLE bigrams only, a draft layer in block_count.
    dict(name="split_ties", seed=2, shards=1, fused=False, layers=4, draft=1, hidden=32, rank=64,
         heads=2, kv=1, dim=48, rotary=32, sections=[6, 5, 5, 0], theta=10000.0,
         iheads=2, idim=40, topk=16, ratio=2, kernel=3, sdim=32, skeys=3, svalues=6,
         experts=16, used=4, ff=64, shared=96, vocab=100, output=False, context=4096,
         ple=dict(layer=2, ngram=2, per=3, dim=64, kernel=3, eos=0),
         dense=BF16, mix_attn=F16, mix_ffn=F32, gates=F32, expert=BF16, conv=F16, table=BF16,
         embd=F16, tokens=96, ties=True),
    # Fused, two shards, Q8_0 everywhere it is allowed, ratio 8, PLE layer 0.
    dict(name="allq8", seed=3, shards=2, fused=True, layers=4, draft=0, hidden=96, rank=32,
         heads=6, kv=2, dim=16, rotary=8, sections=[2, 1, 1, 0], theta=1e6,
         iheads=3, idim=24, topk=24, ratio=8, kernel=2, sdim=8, skeys=4, svalues=8,
         experts=12, used=5, ff=32, shared=64, vocab=200, output=True, context=128,
         ple=dict(layer=0, ngram=3, per=2, dim=32, kernel=2, eos=199),
         dense=Q8_0, mix_attn=Q8_0, mix_ffn=Q8_0, gates=Q8_0, expert=Q8_0, conv=F32, table=Q8_0,
         embd=IQ4_NL, tokens=128, ties=True),
    # No PLE at all. One indexer head: about half the blocks score exactly 0, so
    # equal scores decide who stays.
    dict(name="no_ple", seed=4, shards=1, fused=True, layers=4, draft=0, hidden=32, rank=32,
         heads=2, kv=2, dim=16, rotary=16, sections=[3, 3, 2, 0], theta=1e7,
         iheads=1, idim=16, topk=36, ratio=4, kernel=4, sdim=16, skeys=2, svalues=2,
         experts=8, used=8, ff=32, shared=32, vocab=64, output=True, context=4096,
         ple=None, dense=F32, mix_attn=BF16, mix_ffn=Q8_0, gates=BF16, expert=Q8_0, conv=F32, table=IQ4_NL,
         embd=F32, tokens=96),
]


def build(m, rng):
    H, S = m["hidden"], 4
    W = S * H
    tensors = []

    def add(name, kind, cols, rows=None, experts=None, gain=1.0, values=None):
        dims = [cols] + [d for d in (rows, experts) if d is not None]
        if values is None:
            values = rng.standard_normal(int(np.prod(dims)), dtype=np.float32) * (gain / np.sqrt(cols))
        tensors.append((name, kind, dims, encode(kind, values, rng)))

    def norm(name, n):
        add(name, F32, n, values=1 + 0.3 * rng.standard_normal(n, dtype=np.float32))

    def mixer(p, kind, inject):
        norm(p + "_norm.weight", W)
        if inject and m["fused"]:
            add(p + "_down_inject.weight", kind, W, m["rank"] + S, gain=3)
        else:
            add(p + "_down.weight", kind, W, m["rank"], gain=3)
            if inject:
                add(p + "_inject.weight", F32 if kind == F16 else kind, W, S, gain=3)
        add(p + "_up.weight", kind, m["rank"], W, gain=3)

    dense = m["dense"]
    embd = rng.standard_normal((m["vocab"], H), dtype=np.float32)
    embd[7] = 0  # Token 7 has a null embedding: blocks of zeros enter the Q8 input rounding.
    add("token_embd.weight", m["embd"], H, m["vocab"], values=embd)
    if m["output"]:
        add("output.weight", dense, H, m["vocab"], gain=4)
    mixer("output_hc", m["mix_attn"], False)
    ple = m["ple"]
    if ple:
        n_heads = (ple["ngram"] - 1) * ple["per"]
        ple["vocab"] = [int(v) for v in rng.integers(300, 900, n_heads)]
        ple["offsets"] = [int(v) for v in np.cumsum([0] + ple["vocab"][:-1])]
        ple["mult"] = [int(v) | 1 for v in rng.integers(2**62, 2**63, ple["ngram"], dtype=np.uint64)]
        add("per_layer_token_embd.weight", m["table"], ple["dim"], sum(ple["vocab"]) + 5, gain=5)
    key_dim, value_dim = m["skeys"] * m["sdim"], m["svalues"] * m["sdim"]
    channels = 2 * key_dim + value_dim
    for il in range(m["layers"]):
        p = f"blk.{il}."
        mixer(p + "hc_attn", m["mix_attn"], True)
        mixer(p + "hc_ffn", m["mix_ffn"], True)
        if (il + 1) % 4:
            if m["fused"]:
                add(p + "attn_qkv_gate.weight", dense, H, channels + value_dim, gain=2)
                add(p + "ssm_beta_alpha.weight", m["gates"], H, 2 * m["svalues"], gain=2)
            else:
                add(p + "attn_qkv.weight", dense, H, channels, gain=2)
                add(p + "attn_gate.weight", dense, H, value_dim, gain=2)
                add(p + "ssm_alpha.weight", m["gates"], H, m["svalues"], gain=2)
                add(p + "ssm_beta.weight", m["gates"], H, m["svalues"], gain=2)
            add(p + "ssm_conv1d.weight", F32, m["kernel"], channels, gain=1.5)
            v = m["svalues"]
            add(p + "ssm_dt.bias", F32, v, values=rng.uniform(-6, 25, v))
            add(p + "ssm_a", F32, v, values=-np.exp(rng.uniform(-6, 0.5, v)))
            norm(p + "ssm_norm.weight", m["sdim"])
            add(p + "ssm_out.weight", dense, value_dim, H, gain=2)
        else:
            add(p + "attn_q.weight", dense, H, 2 * m["heads"] * m["dim"], gain=2)
            add(p + "attn_k.weight", dense, H, m["kv"] * m["dim"], gain=2)
            add(p + "attn_v.weight", dense, H, m["kv"] * m["dim"], gain=2)
            add(p + "attn_output.weight", dense, m["heads"] * m["dim"], H, gain=2)
            norm(p + "attn_q_norm.weight", m["dim"])
            norm(p + "attn_k_norm.weight", m["dim"])
            add(p + "indexer.q_proj.weight", dense, H, m["iheads"] * m["idim"], gain=2)
            add(p + "indexer.k_proj.weight", dense, H, m["idim"], gain=2)
            norm(p + "indexer.q_norm.weight", m["idim"])
            norm(p + "indexer.k_norm.weight", m["idim"])
        if ple and il == ple["layer"]:
            size = n_heads * ple["dim"]
            add(p + "ple_key.weight", dense, size, W, gain=2)
            add(p + "ple_value.weight", dense, size, H, gain=2)
            for kind in ("key", "query", "conv"):
                norm(p + f"ple_norm_{kind}.weight", W)
            add(p + "ple_conv1d.weight", m["conv"], ple["kernel"], W, gain=1.5)
        router = rng.standard_normal((m["experts"], H), dtype=np.float32) * (3 / np.sqrt(H))
        if m.get("ties"):  # Equal rows: equal shares on every token.
            router[1::2] = router[0::2]
        add(p + "ffn_gate_inp.weight", F32, H, m["experts"], values=router)
        add(p + "ffn_gate_exps.weight", m["expert"], H, m["ff"], m["experts"], gain=2)
        add(p + "ffn_up_exps.weight", m["expert"], H, m["ff"], m["experts"], gain=2)
        add(p + "ffn_down_exps.weight", m["expert"], m["ff"], H, m["experts"], gain=2)
        add(p + "ffn_gate_inp_shexp.weight", F32, H, 1, gain=2)
        add(p + "ffn_gate_shexp.weight", dense, H, m["shared"], gain=2)
        add(p + "ffn_up_shexp.weight", dense, H, m["shared"], gain=2)
        add(p + "ffn_down_shexp.weight", dense, m["shared"], H, gain=2)
    return tensors


def metadata(m):
    k = "qwen4exp."
    every = m["layers"] + m["draft"]
    ratios = [m["ratio"] if (i + 1) % 4 == 0 and i < m["layers"] else 0 for i in range(every)]
    meta = [
        ("general.architecture", TEXT, "qwen4exp"),
        ("general.alignment", U32, ALIGN),
        ("tokenizer.ggml.tokens", TEXT, [f"t{i}" for i in range(m["vocab"])]),
        (k + "block_count", U32, every),
        (k + "embedding_length", U32, m["hidden"]),
        (k + "context_length", U32, m["context"]),
        (k + "attention.layer_norm_rms_epsilon", REAL, 1e-6),
        (k + "hyper_connection.count", U32, 4),
        (k + "hyper_connection.low_rank", U32, m["rank"]),
        (k + "full_attention_interval", U32, 4),
        (k + "attention.head_count", U32, m["heads"]),
        (k + "attention.head_count_kv", I32, m["kv"]),
        (k + "attention.key_length", U32, m["dim"]),
        (k + "rope.dimension_count", U32, m["rotary"]),
        (k + "rope.freq_base", REAL, m["theta"]),
        (k + "rope.dimension_sections", I32, m["sections"]),
        (k + "attention.indexer.head_count", U32, m["iheads"]),
        (k + "attention.indexer.key_length", U32, m["idim"]),
        (k + "attention.indexer.top_k", U32, m["topk"]),
        (k + "attention.compress_ratios", I32, ratios),
        (k + "ssm.conv_kernel", U32, m["kernel"]),
        (k + "ssm.state_size", U32, m["sdim"]),
        (k + "ssm.group_count", U32, m["skeys"]),
        (k + "ssm.time_step_rank", U32, m["svalues"]),
        (k + "ssm.inner_size", U32, m["svalues"] * m["sdim"]),
        (k + "expert_count", U32, m["experts"]),
        (k + "expert_used_count", U32, m["used"]),
        (k + "expert_feed_forward_length", U32, m["ff"]),
        (k + "expert_shared_feed_forward_length", U32, m["shared"]),
    ]
    if m["draft"]:
        meta.append((k + "nextn_predict_layers", U32, m["draft"]))
    else:
        meta.append((k + "attention.value_length", U32, m["dim"]))
    ple = m["ple"]
    if ple:
        meta += [
            (k + "ple.layers", U32, [ple["layer"]]),
            (k + "ple.ngram_size", U32, ple["ngram"]),
            (k + "ple.heads_per_ngram", U32, ple["per"]),
            (k + "ple.conv_kernel", U32, ple["kernel"]),
            (k + "ple.eos_token_id", U32, ple["eos"]),
            (k + "embedding_length_per_layer_input", U32, ple["dim"]),
            (k + "ple.layer_multipliers", U64, ple["mult"]),
            (k + "ple.head_offsets", U64, ple["offsets"]),
            (k + "ple.head_vocab_sizes", U32, ple["vocab"]),
        ]
    return meta


def token_list(m, rng):
    """First token with no past, EOS alone, twice in a row, one apart; repeats."""
    eos = m["ple"]["eos"] if m["ple"] else 5
    t = [int(v) for v in rng.integers(0, m["vocab"], m["tokens"])]
    t[1:1] = [11, eos, 12, 13, 14, eos, eos, 15, eos, 16, eos, 17, 18]
    t[20:20] = [21] * 6 + [7] + [21, 22] * 4 + [7, 7]
    return t[: m["tokens"]]


# ---------------------------------------------------------------- edited copies
# For test_overlay: the same edit as an overlay (src/Overlay.h) and as a second
# set of files in edited/, rewritten with the bytes already changed.
EDITS = {
    "fused3": ["blk.0.attn_qkv_gate.weight", "blk.2.ssm_beta_alpha.weight", "blk.1.ssm_dt.bias",
               "blk.3.ffn_gate_inp.weight", "blk.5.ffn_down_exps.weight"],
    "split_ties": ["blk.1.attn_gate.weight", "blk.0.hc_ffn_up.weight", "blk.2.ffn_down_exps.weight"],
}


def edit_pieces(kind, dims, payload, rng):
    """[(offset, xor bytes)]. Exponents and block scales stay: no infinity, no NaN."""
    size = len(payload)
    ranges = [(0, size)] if size < 2000 else [(0, 700), (size // 2 + 1, 333), (size - 90, 90)]
    if len(dims) == 3:  # Across the border between two experts.
        ranges.append((size // dims[2] * (dims[2] - 2) - 200, 400))
    pieces = []
    for start, length in ranges:
        at = np.arange(start, start + length)
        old = np.frombuffer(payload, np.uint8)[start:start + length]
        low = rng.integers(1, 128, length).astype(np.uint8)
        if kind == Q8_0:
            low &= 31
            low[(at % 34 < 2) | ((old ^ low) == 0x80)] = 0  # Scales; and the code -128, which no writer makes.
        elif kind == BF16:
            low[at % 2 == 1] = 0
        elif kind == F32:
            low[at % 4 == 3] = 0
        else:
            raise ValueError(kind)
        pieces.append((start, low.tobytes()))
    return pieces


def write_edit(out, m, tensors):
    rng = np.random.default_rng(1000 + m["seed"])  # Apart, so the models above keep their bytes.
    wanted, body, count, changed = EDITS[m["name"]], b"", 0, []
    for name, kind, dims, payload in tensors:
        if name in wanted:
            new = bytearray(payload)
            for start, mask in edit_pieces(kind, dims, payload, rng):
                raw = name.encode()
                body += struct.pack("<I", len(raw)) + raw + struct.pack("<QQ", start, len(mask)) + mask
                count += 1
                for i, x in enumerate(mask):
                    new[start + i] ^= x
            payload = bytes(new)
        changed.append((name, kind, dims, payload))
    if not set(wanted) <= {t[0] for t in tensors}:
        raise ValueError("a tensor of EDITS is not in " + m["name"])
    (out / f"{m['name']}.overlay").write_bytes(b"DQOVLY01" + struct.pack("<IQ", 1, count) + body)
    (out / "edited").mkdir(exist_ok=True)
    write_files(out / "edited", m, changed)


NAMES = {F32: "F32", F16: "F16", Q8_0: "Q8_0", IQ4_NL: "IQ4_NL", BF16: "BF16"}


def write_files(out, m, tensors):
    """The shard(s) and the manifest of one model. Returns the paths."""
    meta, n = metadata(m), m["shards"]
    if n == 1:
        parts, paths = [tensors], [out / f"{m['name']}.gguf"]
    else:
        size = -(-len(tensors) // (n - 1)) if n == 3 else -(-len(tensors) // n)
        parts = [tensors[i:i + size] for i in range(0, len(tensors), size)]
        if n == 3:
            parts.insert(0, [])
        paths = [out / f"{m['name']}-{i + 1:05d}-of-{n:05d}.gguf" for i in range(n)]
    rows = []
    for i, (part, path) in enumerate(zip(parts, paths, strict=True)):
        shard_meta = list(meta) if i == 0 else []
        if n > 1:
            shard_meta += [("split.no", U16, i), ("split.count", U16, n),
                           ("split.tensors.count", I32, len(tensors))]
        offsets = write_shard(path, shard_meta, part)
        rows += [f"{t[0]}\t{NAMES[t[1]]}\t{'x'.join(map(str, t[2]))}\t{i}\t{o}\t{len(t[3])}"
                 for t, o in zip(part, offsets)]
    (out / f"{m['name']}.manifest.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    return paths


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        rng = np.random.default_rng(m["seed"])
        tensors = build(m, rng)
        paths = write_files(out, m, tensors)
        (out / f"{m['name']}.tokens.txt").write_text(" ".join(map(str, token_list(m, rng))) + "\n", newline="\n")
        if m["name"] in EDITS:
            write_edit(out, m, tensors)
        print(f"{m['name']}: {len(tensors)} tensors, {len(paths)} file(s), "
              f"{sum(p.stat().st_size for p in paths) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
