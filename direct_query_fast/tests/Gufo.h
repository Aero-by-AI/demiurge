#pragma once
// Pieces of gufo 0.42, cut to stand alone: what the fast products are compared with. The changes are only what the cut needs.
//
// Copyright (c) 2026 gufo contributors. MIT License:
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>
#ifdef _MSC_VER
#include <immintrin.h>
#endif

namespace gufo::quant
{
#pragma pack(push, 1)
struct block_q8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(block_q8_0) == 34);

float Fp16ToFloat(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x3FF;

  if (exp == 0) {
    if (mant == 0) {
      float zero = 0.0f;
      std::memcpy(&zero, &sign, sizeof(float));
      return zero;
    }
    const float f =
        (static_cast<float>(mant) / 1024.0f) * std::ldexp(1.0f, -14);
    return (h & 0x8000) ? -f : f;
  }
  if (exp == 31) {
    const std::uint32_t val = sign | 0x7F800000U | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &val, sizeof(float));
    return f;
  }

  const std::uint32_t val = sign | ((exp + 112) << 23) | (mant << 13);
  float f = 0.0f;
  std::memcpy(&f, &val, sizeof(float));
  return f;
}

void DequantizeQ8_0(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q8_0*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    for (std::size_t i = 0; i < 32; ++i) {
      dst[(b * 32) + i] = d * static_cast<float>(blocks[b].qs[i]);
    }
  }
}
}

namespace oracle
{
namespace core
{
enum class GgmlType { kF32, kF16, kBF16, kQ8_0 };
}

struct TensorRef
{
	const void* data;
	core::GgmlType type;
	std::uint64_t cols, rows, experts;

	std::size_t RowBytes() const noexcept
	{
		if (type == core::GgmlType::kQ8_0)
			return cols / 32 * sizeof(gufo::quant::block_q8_0);
		return cols * (type == core::GgmlType::kF32 ? 4 : 2);
	}

  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    return static_cast<const std::uint8_t*>(data) + RowBytes() * rows * e;
  }
};

namespace cpu
{
using core::GgmlType;

void DequantizeRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
                   float* out) {
  const std::uint8_t* src = t.Expert(e) + row * t.RowBytes();
  const std::size_t k = t.cols;
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      break;
    case GgmlType::kF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        out[i] = gufo::quant::Fp16ToFloat(h);
      }
      break;
    case GgmlType::kBF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
        std::memcpy(out + i, &bits, 4);
      }
      break;
    case GgmlType::kQ8_0:
      gufo::quant::DequantizeQ8_0(src, out, k);
      break;
    default:
      std::memset(out, 0, k * sizeof(float));
      break;
  }
}

void MatVec(const TensorRef& t, std::uint64_t e, std::span<const float> x,
            std::span<float> y) {
  const auto rows = static_cast<std::int64_t>(t.rows);
#pragma omp parallel
  {
    std::vector<float> w(t.cols);
#pragma omp for schedule(static)
    for (std::int64_t r = 0; r < rows; ++r) {
      DequantizeRow(t, e, static_cast<std::uint64_t>(r), w.data());
      double acc = 0.0;
      for (std::size_t i = 0; i < t.cols; ++i) {
        acc += static_cast<double>(w[i]) * x[i];
      }
      y[static_cast<std::size_t>(r)] = static_cast<float>(acc);
    }
  }
}
}

struct ReferenceModel
{
	enum class Storage { kFloat32, kDecode };
	Storage storage_ = Storage::kDecode;
	void MatVec(const TensorRef&, std::uint64_t, std::span<const float>, std::span<float>, bool);
};

namespace {
float Half(float value) {
  // The supported Linux x86-64 compiler implements IEEE binary16 conversion.
#ifdef _MSC_VER
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(value), 0)));
#else
  return static_cast<float>(static_cast<_Float16>(value));
#endif
}

std::vector<float> QuantizedInput(std::span<const float> input) {
  std::vector<float> result(input.size());
  for (std::size_t base = 0; base < input.size(); base += 32) {
    float peak = 0;
    for (std::size_t j = 0; j < 32; ++j)
      peak = std::max(peak, std::abs(input[base + j]));
    const float scale = peak / 127.0F, stored = Half(scale);
    for (std::size_t j = 0; j < 32; ++j)
      result[base + j] =
          peak == 0 ? 0 : stored * std::round(input[base + j] / scale);
  }
  return result;
}
}  // namespace

void ReferenceModel::MatVec(const TensorRef& weight, std::uint64_t expert,
                            std::span<const float> x, std::span<float> out,
                            bool narrow_weights) {
  if (storage_ == Storage::kFloat32) {
    cpu::MatVec(weight, expert, x, out);
    return;
  }
  const auto quantized = weight.type == core::GgmlType::kQ8_0
                             ? QuantizedInput(x)
                             : std::vector<float>{};
  if (!quantized.empty())
    x = quantized;
  std::vector<float> row(weight.cols);
  for (std::size_t r = 0; r < weight.rows; ++r) {
    cpu::DequantizeRow(weight, expert, r, row.data());
    double sum = 0;
    for (std::size_t j = 0; j < x.size(); ++j)
      sum += double(narrow_weights ? Half(row[j]) : row[j]) * x[j];
    out[r] = static_cast<float>(sum);
  }
}
}
