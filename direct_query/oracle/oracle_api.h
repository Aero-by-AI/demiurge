#pragma once
// Plain interface between the test programs and the oracle. No engine type
// and no type of src/ appears here.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct OracleTrace {
  struct Mark {
    const char* name;
    int layer;
    std::size_t start;
    std::size_t count;
  };
  std::vector<Mark> marks;
  std::vector<float> values;
};

struct OracleOptions {
  bool any_geometry = false;  // Skip the known-geometry check (tiny models).
  float yarn_factor = 1.0F;
  std::uint32_t yarn_original = 0;
  std::uint32_t max_context = 0;
  bool decode_storage = false;
  bool open_ngram = true;
};

struct OracleBinding {
  std::string op;
  std::string tensor;
  std::uint32_t type;
  std::uint64_t cols, rows, experts;
  std::uint32_t shard;
  std::uint64_t file_offset;
};

struct OracleTensor {
  std::string name;
  std::uint32_t type;
  std::vector<std::uint64_t> dims;
  std::uint32_t shard;
  std::uint64_t file_offset;
  std::uint64_t bytes;
};

struct OracleModel;

OracleModel* OracleOpen(const std::string& path, const OracleOptions& options,
                        std::string& error);
void OracleClose(OracleModel* model);
bool OracleStep(OracleModel* model, std::int32_t token,
                std::vector<float>& logits, std::vector<float>& hc_out,
                OracleTrace* trace, std::string& error);
void OracleReset(OracleModel* model);
void OracleDumpState(OracleModel* model, OracleTrace& out);
// One "field=value" line per Config field, floats as raw hex bits.
std::string OracleConfigText(const OracleModel* model);
std::vector<OracleBinding> OracleBindings(const OracleModel* model);
std::vector<OracleTensor> OracleTensors(const OracleModel* model);
// Row of a bound operator through cpu::DequantizeRow.
bool OracleReadBoundRow(const OracleModel* model, std::size_t binding,
                        std::uint64_t expert, std::uint64_t row,
                        std::vector<float>& out);

// Loose functions of the original text.
void OracleDecodeRaw(std::uint32_t type, const void* row, std::size_t cols,
                     float* out);       // cpu::DequantizeRow
bool OracleDequantizeRow(std::uint32_t type, const void* row, std::size_t cols,
                         float* out);   // quant::DequantizeRow
void OracleRope(float* x, std::uint32_t heads, std::uint32_t head_dim,
                std::uint32_t rotary, std::uint32_t pos, float theta,
                float yarn_factor, std::uint32_t yarn_original);
void OracleRmsNorm(float* x, std::size_t n, const float* w, float eps);
void OracleL2Norm(float* x, std::size_t n, float eps);
float OracleSigmoid(float x);
float OracleSilu(float x);
float OracleSoftplus(float x);
