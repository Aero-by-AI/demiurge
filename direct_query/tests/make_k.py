"""On a computer with ggml: the material of test_k and a tiny model whose experts are in Q4_K, Q5_K and Q6_K.
make_k.py LIBGGML_BASE TINY_ALLQ8_1.gguf OUT_FOLDER. The products here are written apart from the engine: numpy, from the text of the format."""
import ctypes, pathlib, struct, sys
import numpy as np
lib = ctypes.CDLL(sys.argv[1]); src, out = sys.argv[2], pathlib.Path(sys.argv[3]); out.mkdir(exist_ok=True)
K = {12: ("q4_K", 144), 13: ("q5_K", 176), 14: ("q6_K", 210)}
R = np.random.default_rng(3)
F = lambda a: a.ctypes.data_as(ctypes.c_void_p)
def pack(kind, x):
    x = np.ascontiguousarray(x, np.float32); rows, cols = x.reshape(-1, x.shape[-1]).shape
    to = np.zeros(rows * cols // 256 * K[kind][1], np.uint8)
    f = getattr(lib, f"quantize_{K[kind][0]}"); f.restype = ctypes.c_size_t; f.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int64] * 2 + [ctypes.c_void_p]
    assert f(F(x), F(to), rows, cols, None) == to.size
    return to
def opened(kind, raw, n):
    y = np.zeros(n, np.float32); f = getattr(lib, f"dequantize_row_{K[kind][0]}"); f.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int64]; f(F(raw), F(y), n); return y
def rounded(x):
    b = x.reshape(-1, 32).astype(np.float32); s = np.abs(b).max(1, keepdims=True) / np.float32(127); h = s.astype(np.float16).astype(np.float32)
    q = np.divide(b, s, out=np.zeros_like(b), where=s > 0); q = np.trunc(q + np.copysign(np.float32(0.49999997), q))
    return (h * q).reshape(x.shape)
with open(out / "k.bin", "wb") as f:
    for kind in K:
        for cols, rows in ((2048, 96), (512, 96), (256, 40)):
            for junk in (0, 1):  # 1: any bytes, not only those a quantizer writes.
                if junk:
                    raw = R.integers(0, 256, rows * cols // 256 * K[kind][1], np.uint8); b = raw.reshape(-1, K[kind][1])
                    half = R.normal(0, 1e-3, (len(b), 2)).astype(np.float16).view(np.uint8).reshape(-1, 4)
                    if kind == 14: b[:, 208:210] = half[:, :2]
                    else: b[:, :4] = half
                    b[: len(b) // 4, 16 if kind != 14 else 0: 208 if kind == 14 else None] = R.choice([0, 255])
                else: raw = pack(kind, R.normal(0, 0.02, (rows, cols)) * R.lognormal(0, 1, (rows, 1)))
                w = opened(kind, raw, rows * cols)
                x = R.normal(0, 1, (4, cols)).astype(np.float32) * R.lognormal(0, 2, (4, 1)).astype(np.float32); x[1, :64] = 0; x[2] = np.sign(x[2])
                y = w.reshape(rows, cols).astype(np.float64) @ rounded(x).astype(np.float64).T
                size = np.abs(w).reshape(rows, cols).astype(np.float64) @ np.abs(rounded(x)).astype(np.float64).T
                f.write(struct.pack("<5I", kind, rows, cols, 4, junk)); f.write(raw.tobytes()); f.write(w.tobytes()); f.write(x.tobytes()); f.write(y.tobytes()); f.write(size.tobytes())
# The tiny model: the settings of allq8 with 256 columns where the experts need them.
f = open(src, "rb"); rd = lambda k: struct.unpack("<" + k, f.read(struct.calcsize(k)))[0]; text = lambda: f.read(rd("Q")).decode()
f.read(4); rd("I"); tensors, keys = rd("Q"), rd("Q")
def value(t):
    if t == 8: return text()
    if t == 9: k, n = rd("I"), rd("Q"); return k, [value(k) for _ in range(n)]
    return rd("BbHhIif?..Qqd"[t])
meta = []
for _ in range(keys): name = text(); t = rd("I"); meta.append((name, t, value(t)))
H, W, V = 256, 1024, 200
change = {"qwen4exp.embedding_length": H, "qwen4exp.expert_feed_forward_length": 256, "qwen4exp.block_count": 5}
meta = [(n, t, change.get(n, v)) for n, t, v in meta if not n.startswith("split.")] + [("qwen4exp.nextn_predict_layers", 4, 1)]
meta = [(n, t, (v[0], v[1] + [0]) if n.endswith("compress_ratios") else v) for n, t, v in meta]
def s(x): x = x.encode(); return struct.pack("<Q", len(x)) + x
def put(t, v):
    if t == 8: return s(v)
    if t == 9: return struct.pack("<IQ", v[0], len(v[1])) + b"".join(put(v[0], e) for e in v[1])
    return struct.pack("<" + "BbHhIif?..Qqd"[t], v)
def q8(x):
    b = x.reshape(-1, 32).astype(np.float32); d = np.abs(b).max(1, keepdims=True) / 127; q = np.rint(b / np.maximum(d, 1e-30)).astype(np.int8)
    return np.concatenate([d.astype(np.float16).view(np.uint8).reshape(-1, 2), q.view(np.uint8)], 1).tobytes()
T = []
def add(name, dims, kind, size=None):
    n = int(np.prod(dims)); x = R.normal(0, size or 1.5 / np.sqrt(dims[0]), n).astype(np.float32).reshape(-1, dims[0])
    T.append((name, dims, kind, pack(kind, x).tobytes() if kind in K else q8(x) if kind == 8 else x.tobytes()))
def fixed(name, dims, x): T.append((name, dims, 0, np.broadcast_to(np.asarray(x, np.float32), dims[::-1]).tobytes()))
add("token_embd.weight", (H, V), 8, 0.5); add("output.weight", (H, V), 8, 0.4)
add("output_hc_down.weight", (W, 32), 8); fixed("output_hc_norm.weight", (W,), 1); add("output_hc_up.weight", (32, W), 8)
add("per_layer_token_embd.weight", (32, 2077), 8, 0.5)
add("blk.0.ple_key.weight", (128, W), 8); add("blk.0.ple_value.weight", (128, H), 8); add("blk.0.ple_conv1d.weight", (2, W), 0, 0.4)
for n in ("conv", "key", "query"): fixed(f"blk.0.ple_norm_{n}.weight", (W,), 1)
kinds = [(12, 12, 13), (12, 12, 14), (13, 13, 14), (13, 13, 14), (13, 13, 13)]
for i in range(5):
    p = f"blk.{i}."
    for m in ("hc_attn", "hc_ffn"): add(p + m + "_down_inject.weight", (W, 36), 8); fixed(p + m + "_norm.weight", (W,), 1); add(p + m + "_up.weight", (32, W), 8)
    if i < 3:
        add(p + "attn_qkv_gate.weight", (H, 192), 8); add(p + "ssm_beta_alpha.weight", (H, 16), 8); add(p + "ssm_conv1d.weight", (2, 128), 0, 0.5); add(p + "ssm_out.weight", (64, H), 8)
        fixed(p + "ssm_norm.weight", (8,), 1); fixed(p + "ssm_a", (8,), -np.linspace(0.5, 3, 8)); fixed(p + "ssm_dt.bias", (8,), np.linspace(-3, -1, 8))
    else:
        add(p + "attn_q.weight", (H, 192), 8); add(p + "attn_k.weight", (H, 32), 8); add(p + "attn_v.weight", (H, 32), 8); add(p + "attn_output.weight", (96, H), 8)
        fixed(p + "attn_q_norm.weight", (16,), 1); fixed(p + "attn_k_norm.weight", (16,), 1)
        add(p + "indexer.q_proj.weight", (H, 72), 8); add(p + "indexer.k_proj.weight", (H, 24), 8); fixed(p + "indexer.q_norm.weight", (24,), 1); fixed(p + "indexer.k_norm.weight", (24,), 1)
    add(p + "ffn_gate_inp.weight", (H, 12), 0, 0.1); add(p + "ffn_gate_inp_shexp.weight", (H, 1), 0, 0.05)
    for n, k in zip(("gate", "up"), kinds[i]): add(p + f"ffn_{n}_exps.weight", (H, 256, 12), k); add(p + f"ffn_{n}_shexp.weight", (H, 64), 8)
    add(p + "ffn_down_exps.weight", (256, H, 12), kinds[i][2]); add(p + "ffn_down_shexp.weight", (64, H), 8)
def write(path, tensors):
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(s(n) + struct.pack("<I", t) + put(t, v) for n, t, v in meta); at = 0; body = b""
    for n, d, k, b in tensors: head += s(n) + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d) + struct.pack("<IQ", k, at); b += bytes(-len(b) % 32); body += b; at += len(b)
    path.write_bytes(head + bytes(-len(head) % 32) + body)
write(out / "mixk.gguf", T)
(out / "mixk.tokens.txt").write_text(" ".join(map(str, R.integers(0, 199, 90))))
print("written", out)
