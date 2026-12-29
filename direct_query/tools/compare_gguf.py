"""A3, A4 and A5: our reader x the `gguf` Python package, on a real file.

usage: compare_gguf.py MODEL-00001-of-0000N.gguf DQ_INSPECT OUTPUT_DIR [--any-shape]

Runs dq_inspect itself (headers and a few hundred rows, no whole tensor).
A3: every tensor (name, type, dims, shard, offset, bytes) and the configuration.
A4: rows of every format, bit by bit.
A5: every operator bound, plus the list of tensors no operator uses.
Exit code 1 on any difference.
"""
import pathlib
import random
import re
import subprocess
import sys

import gguf
import numpy as np

KEYS = {  # our name -> metadata key
    "num_layers_all": "block_count", "hidden_size": "embedding_length", "context_length": "context_length",
    "rms_eps": "attention.layer_norm_rms_epsilon", "hc_count": "hyper_connection.count",
    "hc_low_rank": "hyper_connection.low_rank", "full_attention_interval": "full_attention_interval",
    "num_heads": "attention.head_count", "num_kv_heads": "attention.head_count_kv",
    "head_dim": "attention.key_length", "rotary_dim": "rope.dimension_count", "rope_theta": "rope.freq_base",
    "indexer_heads": "attention.indexer.head_count", "indexer_head_dim": "attention.indexer.key_length",
    "indexer_top_k": "attention.indexer.top_k", "ssm_conv_kernel": "ssm.conv_kernel",
    "ssm_head_dim": "ssm.state_size", "ssm_num_k_heads": "ssm.group_count",
    "ssm_num_v_heads": "ssm.time_step_rank", "ssm_inner_size": "ssm.inner_size",
    "num_experts": "expert_count", "num_experts_used": "expert_used_count",
    "expert_ff": "expert_feed_forward_length", "shared_expert_ff": "expert_shared_feed_forward_length",
    "ple_ngram_size": "ple.ngram_size", "ple_heads_per_ngram": "ple.heads_per_ngram",
    "ple_conv_kernel": "ple.conv_kernel", "ple_eos_token": "ple.eos_token_id",
    "ple_head_dim": "embedding_length_per_layer_input",
}
LISTS = {"rope_sections": "rope.dimension_sections", "ple_multiplier": "ple.layer_multipliers",
         "ple_head_offset": "ple.head_offsets", "ple_head_vocab": "ple.head_vocab_sizes"}


def field(reader, key):
    f = reader.fields.get("qwen4exp." + key)
    if f is None:
        return None
    values = [f.parts[i][0].item() for i in f.data]
    return values if f.types[0] == gguf.GGUFValueType.ARRAY else values[0]


def real_bits(v):
    return f"0x{int(np.float32(v).view(np.uint32)):08x}"


def shard_paths(first):
    m = re.fullmatch(r"(.*-)(\d+)-of-(\d+)\.gguf", first.name)
    if not m:
        return [first]
    return [first.with_name(f"{m[1]}{i + 1:0{len(m[2])}d}-of-{m[3]}.gguf") for i in range(int(m[3]))]


def main():
    model, inspect, out = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
    extra = sys.argv[4:]
    out.mkdir(parents=True, exist_ok=True)
    readers = [gguf.GGUFReader(p, "r") for p in shard_paths(model)]
    bad = 0

    table, by_type = [], {}
    for shard, reader in enumerate(readers):
        for t in reader.tensors:
            dims = [int(d) for d in t.shape]
            table.append([t.name, t.tensor_type.name, "x".join(map(str, dims)), str(shard), str(int(t.data_offset)), str(int(t.n_bytes))])
            by_type.setdefault(t.tensor_type.name, []).append((t, reader, dims))

    # Rows to decode: first, last and random, over up to 40 tensors of each type.
    rnd, wanted = random.Random(20261227), []
    for kind, tensors in sorted(by_type.items()):
        for t, reader, dims in rnd.sample(tensors, min(40, len(tensors))):
            rows, experts = (dims + [1, 1])[1:3]
            picks = {(0, 0), (experts - 1, rows - 1)} | {(rnd.randrange(experts), rnd.randrange(rows)) for _ in range(6)}
            wanted += [(t, reader, dims, e, r) for e, r in sorted(picks)]
    (out / "rows.tsv").write_text("".join(f"{t.name}\t{e}\t{r}\n" for t, _, _, e, r in wanted), newline="\n")
    subprocess.run([inspect, str(model), str(out), "--rows", str(out / "rows.tsv"), *extra],
                   check=True, stdin=subprocess.DEVNULL, timeout=600)

    ours = [line.split("\t") for line in (out / "tensors.tsv").read_text(encoding="utf-8").splitlines()]
    wrong = [(a, b) for a, b in zip(table, ours) if a != b]
    wrong += [("count", len(table), len(ours))] * (len(table) != len(ours))
    print(f"A3 tensors: {len(table)} in the package, {len(ours)} in ours, {len(wrong)} different")
    for pair in wrong[:10]:
        print("   ", *pair)
    bad += len(wrong)

    config = dict(line.split("=") for line in (out / "config.txt").read_text().splitlines())
    expected = {}
    for name, key in KEYS.items():
        v = field(readers[0], key)
        if v is None:
            v = 0
        expected[name] = real_bits(v) if name in ("rms_eps", "rope_theta") else str(v)
    for name, key in LISTS.items():
        for i, v in enumerate(field(readers[0], key) or []):
            expected[f"{name}{i}"] = str(v)
    draft = field(readers[0], "nextn_predict_layers") or 0
    expected["nextn_layers"] = str(draft)
    expected["num_layers"] = str(field(readers[0], "block_count") - draft)
    expected["compress_ratio"] = str(max(field(readers[0], "attention.compress_ratios")[:int(expected["num_layers"])]))
    expected["ple_layer"] = str((field(readers[0], "ple.layers") or [-1])[0])
    expected["vocab_size"] = next(row[2].split("x")[1] for row in table if row[0] == "token_embd.weight")
    pairs = zip(field(readers[0], "ple.head_offsets") or [], field(readers[0], "ple.head_vocab_sizes") or [])
    totals = [a + b for a, b in pairs]
    expected["ple_heads"], expected["ple_rows"] = str(len(totals)), str(max(totals, default=0))
    wrong = [(k, expected.get(k), config.get(k)) for k in sorted(expected.keys() | config.keys()) if expected.get(k) != config.get(k)]
    print(f"A3 config: {len(expected)} fields, {len(wrong)} different")
    for item in wrong:
        print("   ", *item)
    bad += len(wrong)

    got = np.fromfile(out / "rows.bin", dtype=np.uint32)
    at, stats = 0, {}
    for t, reader, dims, e, r in wanted:
        rows, experts = (dims + [1, 1])[1:3]
        size = int(t.n_bytes) // (rows * experts)
        start = int(t.data_offset) + (e * rows + r) * size
        raw = np.array(reader.data[start:start + size], dtype=np.uint8)
        kind = t.tensor_type
        if kind == gguf.GGMLQuantizationType.F32:
            row = raw.view(np.float32)
        elif kind == gguf.GGMLQuantizationType.F16:
            row = raw.view(np.float16).astype(np.float32)
        else:
            row = gguf.quants.dequantize(raw, kind).astype(np.float32)
        row = np.ascontiguousarray(row).reshape(-1).view(np.uint32)
        mine = got[at:at + dims[0]]
        at += dims[0]
        s = stats.setdefault(kind.name, [0, 0, 0])
        s[0] += 1
        s[1] += dims[0]
        s[2] += dims[0] if len(mine) != len(row) else int((mine != row).sum())
    for kind, (rows, floats, different) in sorted(stats.items()):
        print(f"A4 {kind}: {rows} rows, {floats} floats, {different} different")
        bad += different
    if at != len(got):
        print("A4: rows.bin has the wrong size")
        bad += 1

    bindings = [line.split("\t") for line in (out / "bindings.tsv").read_text(encoding="utf-8").splitlines()]
    used = {b[1] for b in bindings}
    loose = [row[0] for row in table if row[0] not in used]
    layers = {b[0].split(".")[0] for b in bindings if b[0].startswith("layer")}
    print(f"A5: {len(bindings)} operators bound, {len(layers)} layers, {len(used)} tensors used, {len(loose)} not used:")
    for name in loose:
        print("   ", name)
    if len(layers) != int(expected["num_layers"]):
        print("A5: a layer has no operator")
        bad += 1
    print("TOTAL different:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
