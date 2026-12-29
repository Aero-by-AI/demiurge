// Oracle glue: drives the original classes behind the plain oracle_api.h.
#include "oracle_api.h"

#include <cstdio>
#include <cstring>
#include <memory>

#include "oracle_trace.hpp"
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/reference.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace q = gufo::models::qwen4exp;

OracleTrace* g_oracle_trace = nullptr;
bool g_oracle_any_geometry = false;

struct OracleModel {
  std::unique_ptr<gufo::core::GgufReader> reader;
  std::unique_ptr<q::ModelWeights> weights;
  std::unique_ptr<q::NgramTable> ngram;
  std::unique_ptr<q::ReferenceModel> model;
  std::vector<std::pair<std::string, const q::TensorRef*>> refs;
};

namespace gufo::models::qwen4exp {
struct OracleAccess {
  static void Dump(const ReferenceModel& m, OracleTrace& out) {
    OracleTrace* const saved = g_oracle_trace;
    g_oracle_trace = &out;
    for (std::uint32_t il = 0; il < m.c_.num_layers; ++il) {
      if (m.c_.IsLinearLayer(il)) {
        OracleDump("ssm_conv", il, m.linear_[il].conv);
        OracleDump("ssm_state", il, m.linear_[il].state);
      } else {
        OracleDump("kv_k", il, m.attention_[il].k);
        OracleDump("kv_v", il, m.attention_[il].v);
        OracleDump("index_k", il, m.attention_[il].index_k);
        OracleDump("block_k", il, m.attention_[il].block_k);
      }
    }
    OracleDump("ple_history", -1, m.ple_conv_history_);
    const auto& prev = m.ngram_history_.prev;
    std::vector<float> ids;
    for (const std::int32_t id : prev)
      ids.push_back(static_cast<float>(id));
    OracleDump("ngram_history", -1, ids);
    g_oracle_trace = saved;
  }
};
}  // namespace gufo::models::qwen4exp

static void ListRefs(OracleModel& o) {
  const auto add = [&](const std::string& op, const q::TensorRef& t) {
    if (!t.empty())
      o.refs.emplace_back(op, &t);
  };
  const auto mixer = [&](const std::string& op, const q::HcMixer& m) {
    add(op + ".norm", m.norm);
    add(op + ".down", m.down);
    add(op + ".up", m.up);
    add(op + ".inject", m.inject);
  };
  const auto& w = *o.weights;
  add("token_embd", w.token_embd);
  add("output", w.output);
  mixer("hc_head", w.hc_head);
  add("ple_table", w.ple_table);
  for (std::size_t il = 0; il < w.layers.size(); ++il) {
    const auto& l = w.layers[il];
    const std::string p = "layer" + std::to_string(il) + ".";
    mixer(p + "hc_attn", l.hc_attn);
    mixer(p + "hc_ffn", l.hc_ffn);
#define ADD(field) add(p + #field, l.field)
    ADD(ssm_qkv); ADD(ssm_gate); ADD(ssm_conv1d); ADD(ssm_alpha); ADD(ssm_beta);
    ADD(ssm_dt); ADD(ssm_a); ADD(ssm_norm); ADD(ssm_out);
    ADD(attn_q); ADD(attn_k); ADD(attn_v); ADD(attn_out); ADD(attn_q_norm);
    ADD(attn_k_norm); ADD(indexer_q); ADD(indexer_k); ADD(indexer_q_norm);
    ADD(indexer_k_norm);
    ADD(ple_key); ADD(ple_value); ADD(ple_norm_key); ADD(ple_norm_query);
    ADD(ple_norm_conv); ADD(ple_conv1d);
    ADD(router); ADD(ffn_gate_exps); ADD(ffn_up_exps); ADD(ffn_down_exps);
    ADD(shexp_gate_inp); ADD(shexp_gate); ADD(shexp_up); ADD(shexp_down);
#undef ADD
  }
}

OracleModel* OracleOpen(const std::string& path, const OracleOptions& options,
                        std::string& error) {
  auto o = std::make_unique<OracleModel>();
  g_oracle_any_geometry = options.any_geometry;
  o->reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (!o->reader)
    return nullptr;
  auto weights = q::ModelWeights::Bind(*o->reader, &error);
  if (!weights)
    return nullptr;
  o->weights = std::make_unique<q::ModelWeights>(std::move(*weights));
  auto& c = o->weights->config;
  if (options.yarn_factor != 1.0F) {
    c.rope_scaling.factor = options.yarn_factor;
    c.rope_scaling.original_context = options.yarn_original;
  }
  if (c.ple_layer >= 0 && options.open_ngram) {
    const auto& t = o->weights->ple_table;
    o->ngram = q::NgramTable::Open(
        o->reader->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, &error);
    if (!o->ngram)
      return nullptr;
  }
  ListRefs(*o);
  o->model = std::make_unique<q::ReferenceModel>(
      *o->weights, o->ngram.get(), options.max_context,
      options.decode_storage ? q::ReferenceModel::Storage::kDecode
                             : q::ReferenceModel::Storage::kFloat32);
  return o.release();
}

void OracleClose(OracleModel* model) {
  delete model;
}

bool OracleStep(OracleModel* model, std::int32_t token,
                std::vector<float>& logits, std::vector<float>& hc_out,
                OracleTrace* trace, std::string& error) {
  logits.assign(model->weights->config.vocab_size, 0.0F);
  hc_out.assign(model->weights->config.HcDim(), 0.0F);
  g_oracle_trace = trace;
  const bool ok = model->model->Step(token, logits, hc_out, &error);
  g_oracle_trace = nullptr;
  return ok;
}

void OracleReset(OracleModel* model) {
  model->model->Reset();
}

void OracleDumpState(OracleModel* model, OracleTrace& out) {
  q::OracleAccess::Dump(*model->model, out);
}

std::string OracleConfigText(const OracleModel* model) {
  const q::Config& c = model->weights->config;
  std::string out;
  const auto put = [&](const std::string& name, std::uint64_t v) {
    out += name + "=" + std::to_string(v) + "\n";
  };
  const auto real = [&](const std::string& name, float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", bits);
    out += name + "=" + text + "\n";
  };
#define PUT(field) put(#field, c.field)
  PUT(num_layers); PUT(num_layers_all); PUT(hidden_size); PUT(vocab_size);
  PUT(context_length);
  real("rms_eps", c.rms_eps);
  PUT(hc_count); PUT(hc_low_rank); PUT(full_attention_interval); PUT(num_heads);
  PUT(num_kv_heads); PUT(head_dim); PUT(rotary_dim);
  real("rope_theta", c.rope_theta);
  for (int i = 0; i < 4; ++i)
    put("rope_sections" + std::to_string(i), c.rope_sections[i]);
  PUT(indexer_heads); PUT(indexer_head_dim); PUT(indexer_top_k);
  PUT(compress_ratio); PUT(ssm_conv_kernel); PUT(ssm_head_dim);
  PUT(ssm_num_k_heads); PUT(ssm_num_v_heads); PUT(ssm_inner_size);
  PUT(num_experts); PUT(num_experts_used); PUT(expert_ff); PUT(shared_expert_ff);
  out += "ple_layer=" + std::to_string(c.ple_layer) + "\n";
  PUT(ple_ngram_size); PUT(ple_heads_per_ngram); PUT(ple_heads);
  PUT(ple_head_dim); PUT(ple_conv_kernel); PUT(ple_eos_token);
  for (std::uint32_t i = 0; i < c.ple_ngram_size; ++i)
    put("ple_multiplier" + std::to_string(i), c.ple_multipliers[i]);
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    put("ple_head_offset" + std::to_string(h), c.ple_head_offsets[h]);
    put("ple_head_vocab" + std::to_string(h), c.ple_head_vocab[h]);
  }
  PUT(ple_rows); PUT(nextn_layers);
#undef PUT
  return out;
}

std::vector<OracleBinding> OracleBindings(const OracleModel* model) {
  std::vector<OracleBinding> out;
  for (const auto& [op, t] : model->refs)
    out.push_back({op, std::string(t->name), static_cast<std::uint32_t>(t->type),
                   t->cols, t->rows, t->experts, t->shard, t->file_offset});
  return out;
}

std::vector<OracleTensor> OracleTensors(const OracleModel* model) {
  std::vector<OracleTensor> out;
  const auto regions = model->reader->GetMappedRegions();
  for (const auto& t : model->reader->GetTensors()) {
    const auto at = reinterpret_cast<std::uintptr_t>(t.data);
    OracleTensor row{std::string(t.name), static_cast<std::uint32_t>(t.type),
                     t.dimensions, 0, 0, t.size_bytes};
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (at >= base && at < base + regions[i].size) {
        row.shard = i;
        row.file_offset = at - base;
      }
    }
    out.push_back(row);
  }
  return out;
}

bool OracleReadBoundRow(const OracleModel* model, std::size_t binding,
                        std::uint64_t expert, std::uint64_t row,
                        std::vector<float>& out) {
  if (binding >= model->refs.size())
    return false;
  const q::TensorRef& t = *model->refs[binding].second;
  if (expert >= t.experts || row >= t.rows)
    return false;
  out.resize(t.cols);
  q::cpu::DequantizeRow(t, expert, row, out.data());
  return true;
}

void OracleDecodeRaw(std::uint32_t type, const void* row, std::size_t cols,
                     float* out) {
  q::TensorRef t;
  t.data = row;
  t.type = static_cast<gufo::core::GgmlType>(type);
  t.cols = cols;
  q::cpu::DequantizeRow(t, 0, 0, out);
}
bool OracleDequantizeRow(std::uint32_t type, const void* row, std::size_t cols,
                         float* out) {
  return gufo::quant::DequantizeRow(static_cast<gufo::core::GgmlType>(type), row,
                                    out, cols);
}
void OracleRope(float* x, std::uint32_t heads, std::uint32_t head_dim,
                std::uint32_t rotary, std::uint32_t pos, float theta,
                float yarn_factor, std::uint32_t yarn_original) {
  q::RopeScaling scaling;
  scaling.factor = yarn_factor;
  scaling.original_context = yarn_original;
  q::cpu::Rope(x, heads, head_dim, rotary, pos, theta,
               q::MakeYarnRope(scaling, rotary, theta));
}
void OracleRmsNorm(float* x, std::size_t n, const float* w, float eps) {
  q::cpu::RmsNorm({x, n}, w, eps);
}
void OracleL2Norm(float* x, std::size_t n, float eps) {
  q::cpu::L2Norm({x, n}, eps);
}
float OracleSigmoid(float x) { return q::cpu::Sigmoid(x); }
float OracleSilu(float x) { return q::cpu::Silu(x); }
float OracleSoftplus(float x) { return q::cpu::Softplus(x); }
