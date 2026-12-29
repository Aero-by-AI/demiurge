"""Writes oracle/gen/: edited COPIES of three original files, and nothing else.

Every other original file compiles untouched straight from gufo_ref/. Each
added or changed line ends in "// DUMP" or "// ORACLE", so
`diff gufo_ref/... oracle/gen/...` shows the whole deviation.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "src/families/qwen/qwen4exp_model/"


def edit(name, changes):
    """changes: (after|before|replace, exact stripped line, nth hit, text)."""
    lines = (ROOT / "gufo_ref" / (MODEL + name)).read_text(encoding="utf-8").splitlines()
    out = {i: ([], line, []) for i, line in enumerate(lines)}
    for how, anchor, nth, text in changes:
        hits = [i for i, line in enumerate(lines) if line.strip() == anchor]
        if len(hits) < nth:
            sys.exit(f"{name}: anchor not found: {anchor} #{nth}")
        i = hits[nth - 1]
        before, line, after = out[i]
        if how == "before":
            before.append(text + "  // DUMP")
        elif how == "after":
            after.append(text + "  // DUMP")
        else:
            out[i] = (before, text + "  // ORACLE", after)
    target = ROOT / "oracle" / "gen" / (MODEL + name)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = [x for i in range(len(lines)) for x in (*out[i][0], out[i][1], *out[i][2])]
    target.write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")
    print(f"gen/{MODEL}{name}: {len(changes)} marked lines")


INCLUDE = '#include "oracle_trace.hpp"'

edit("reference.hpp", [
    ("after", "class ReferenceModel {", 1, "  friend struct OracleAccess;"),
])

# In Step the mixers run on "mixed"/"block_out"; MtpStep uses "block", so the
# anchors below exist only in Step, except HcMix, which comes first in Step.
edit("reference.cpp", [
    ("after", '#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"', 1, INCLUDE),
    ("before", "HcMix(l.hc_attn, res, mixed, inject);", 1,
     '    if (c_.IsPleLayer(il)) OracleDump("res_ple", il, res);'),
    ("after", "HcMix(l.hc_attn, res, mixed, inject);", 1,
     '    OracleDump("attn_mixed", il, mixed); OracleDump("attn_inject", il, inject);'),
    ("before", "HcCombine(res, block_out, inject);", 1,
     '    OracleDump("attn_block", il, block_out);'),
    ("after", "HcCombine(res, block_out, inject);", 1,
     '    OracleDump("res_mid", il, res);'),
    ("after", "HcMix(l.hc_ffn, res, mixed, inject);", 1,
     '    OracleDump("ffn_mixed", il, mixed); OracleDump("ffn_inject", il, inject);'),
    ("before", "HcCombine(res, block_out, inject);", 2,
     '    OracleDump("ffn_block", il, block_out);'),
    ("after", "HcCombine(res, block_out, inject);", 2,
     '    OracleDump("res_layer", il, res);'),
    ("before", "const float scale = 1.0F / std::sqrt(static_cast<float>(hd));", 1,
     '  OracleDumpIds("visible", -1, visible);'),
    ("after", "sum = std::max(sum, 6.103515625e-5F);", 1,
     '  OracleDumpIds("experts", -1, std::span(order).first(c_.num_experts_used));'),
])

edit("config.cpp", [
    ("after", '#include "src/families/qwen/qwen4exp_model/config.hpp"', 1, INCLUDE),
    ("replace", "if (!shared_geometry || !c.MatchGeometry().has_value()) {", 1,
     "  if (!g_oracle_any_geometry && (!shared_geometry || !c.MatchGeometry().has_value())) {"),
])
