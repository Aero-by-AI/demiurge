"""The Demiurge circuit inside the card engine (gufo 0.42, Qwen4 family).

usage: patch_engine.py SOURCE_TREE
Edits src/families/qwen/qwen4exp_engine/engine.cpp and engine.hpp in place. Every anchor must be found exactly as many times as
expected, or nothing is written.

What changes, only for one greedy request decoding alone, without grammar, and only with GUFO_DEMIURGE=1 in the environment:
  - the width of the line of guesses no longer comes from the acceptance history (no width probe, no 16-word pause without guesses);
  - the fixed gate on the declared chance (0.75) gives way to the chance of the whole line: each guess gets the calibrated chance
    q = sigmoid(-0.374 - 0.658*[depth>0] + 0.576*logit(p) + shift), the line is their product, and one more guess is kept while
    line*q beats its cost at the pace of the line so far (the engine's own cost table);
  - the shift of the answer starts at 0 with information 4 and learns from every guess the model has judged.
Every guess is still checked by the model, so the words of the answer cannot change."""
import sys

root = sys.argv[1].rstrip("/") + "/src/families/qwen/qwen4exp_engine/"
EDITS = {
    "engine.cpp": [
        ("#include <cstring>\n", 1, "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"),
        ("\n}  // namespace\n", "first", """
// The Demiurge circuit (GUFO_DEMIURGE=1): the line of guesses of a greedy
// request decoding alone follows the calibrated chance of each guess.
bool DemiurgeEnabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("GUFO_DEMIURGE");
    const bool on = value != nullptr && value[0] == '1';
    if (on)
      std::fputs("demiurge circuit: on\\n", stderr);
    return on;
  }();
  return enabled;
}

float DemiurgeChance(float declared, std::uint32_t depth,
                     float shift) noexcept {
  const float p = std::clamp(declared, 1e-4F, 0.99999F);
  const float z = -0.374F - (depth > 0 ? 0.658F : 0.0F) +
                  0.576F * std::log(p / (1.0F - p)) + shift;
  return 1.0F / (1.0F + std::exp(-z));
}

}  // namespace
"""),
        ("  float draft_confidence{1.0F};\n", 1, """  float draft_confidence{1.0F};
  /// The Demiurge circuit sets this chain's length (DemiurgeStops): the
  /// guesses kept, the chance that the line reaches the last one, the
  /// expected tokens of the cycle and each guess's declared chance.
  bool demiurge{false};
  std::uint32_t demiurge_count{0};
  float demiurge_line{1.0F};
  float demiurge_expected{1.0F};
  std::array<float, kMaxMtpDraftTokens + 1> demiurge_declared{};
"""),
        ("             : pending.draft_confidence < pending.gate;\n}\n", 1, """             : pending.draft_confidence < pending.gate;
}

bool Session::DemiurgeStops(PendingDecode& pending) {
  const std::uint32_t depth = pending.demiurge_count;
  if (depth + 1 >= pending.demiurge_declared.size())
    return true;
  const float chance =
      DemiurgeChance(pending.draft_confidence, depth, demiurge_shift_);
  const auto costs =
      MtpCycleCosts(model_->traits().mtp_costs(),
                    static_cast<std::uint32_t>(tokens_.size()), 1);
  // One more guess pays while the chance that the line reaches it beats its
  // cost at the pace of the line so far. The first guess is always checked.
  const float limit =
      (costs[depth + 1] - costs[depth]) * pending.demiurge_expected /
      costs[depth];
  if (depth > 0 && pending.demiurge_line * chance <= limit) {
    pending.chain.pop_back();
    return true;
  }
  pending.demiurge_declared[depth] = pending.draft_confidence;
  pending.demiurge_count = depth + 1;
  pending.demiurge_line *= chance;
  pending.demiurge_expected += pending.demiurge_line;
  return false;
}
"""),
        ("  if (MtpEnabled() && cap > 1) {\n    drafts = batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)\n                          : draft_length_.Choose(\n", 1,
         """  const bool demiurge_cycle =
      DemiurgeEnabled() && MtpEnabled() && !d2 && !batch_drafts &&
      occupancy <= 1 && !sampler.config().uses_random_sampling() &&
      !sampler.HasConstraint();
  if (MtpEnabled() && cap > 1) {
    drafts = batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
             : demiurge_cycle
                 ? static_cast<std::uint32_t>(cap - 1)
                 : draft_length_.Choose(
"""),
        ("  pending->alone = !sampled && !batch_drafts && occupancy <= 1;\n", 1,
         "  pending->alone = !sampled && !batch_drafts && occupancy <= 1;\n  pending->demiurge = demiurge_cycle && pending->alone;\n"),
        ("      if (GateStops(*pending)) {\n        if (pending->alone && pending->chain.size() > 2 &&\n", 1,
         "      if (pending->demiurge ? DemiurgeStops(*pending) : GateStops(*pending)) {\n        if (!pending->demiurge && pending->alone && pending->chain.size() > 2 &&\n"),
        ("  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);\n", 1, """  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  if (pending.demiurge) {
    // The shift of this answer learns from every guess the target judged:
    // those kept and the first refused. A target stop refuses nothing.
    const std::uint32_t judged = std::min<std::uint32_t>(
        pending.demiurge_count,
        mtp_accepted + (mtp_accepted < mtp_drafts && !result->stop ? 1 : 0));
    for (std::uint32_t depth = 0; depth < judged; ++depth) {
      const float chance = DemiurgeChance(pending.demiurge_declared[depth],
                                          depth, demiurge_shift_);
      demiurge_info_ += chance * (1.0F - chance);
      demiurge_shift_ +=
          ((depth < mtp_accepted ? 1.0F : 0.0F) - chance) / demiurge_info_;
    }
  }
"""),
        ("  draft_length_.Reset();\n", 2, "  draft_length_.Reset();\n  demiurge_shift_ = 0.0F;\n  demiurge_info_ = 4.0F;\n"),
    ],
    "engine.hpp": [
        ("  static bool GateStops(const PendingDecode& pending);\n", 1,
         "  static bool GateStops(const PendingDecode& pending);\n  bool DemiurgeStops(PendingDecode& pending);\n"),
        ("  MtpLengthController draft_length_;\n", 1,
         "  MtpLengthController draft_length_;\n  /// The Demiurge circuit: this answer's shift of the chance and its\n  /// information (ResetDraftPolicy starts a new answer).\n  float demiurge_shift_{0.0F};\n  float demiurge_info_{4.0F};\n"),
    ],
}
out = {}
for name, edits in EDITS.items():
    text = open(root + name, encoding="utf-8", newline="").read()
    if "Demiurge" in text:
        sys.exit(name + ": already patched")
    for old, count, new in edits:
        found = text.count(old)
        if count == "first":
            if found < 1:
                sys.exit(f"{name}: anchor not found: {old!r}")
            text = text.replace(old, new, 1)
        else:
            if found != count:
                sys.exit(f"{name}: anchor found {found} times, expected {count}: {old[:60]!r}")
            text = text.replace(old, new)
    out[name] = text
for name, text in out.items():
    open(root + name, "w", encoding="utf-8", newline="").write(text)
    print("patched", name)
