#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if !defined(FAST_MATVEC_SCALAR) && defined(__GNUC__) && defined(__AVX2__)
#include "Wide.h"
#endif
#if !defined(FAST_MATVEC_SCALAR) && ((defined(__AVX512VNNI__) && defined(__AVX512DQ__)) || defined(DQ_WIDE_PAIRS))
#define FMV_VNNI
#elif !defined(FAST_MATVEC_SCALAR) && defined(__AVX2__)
#define FMV_AVX2
#endif

#if defined(FMV_VNNI) || defined(FMV_AVX2) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace fast
{
using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::int32_t;

enum class Type { Q8_0, BF16, F16, F32 };
enum class Mode { Auto, Exact };

struct Tensor
{
	const void* data;
	Type type;
	size_t cols, rows, experts = 1;
};

inline size_t MultiplySizes(size_t a, size_t b)
{
	if (a && b > SIZE_MAX / a)
		throw std::length_error("MatVec size");
	return a * b;
}

inline size_t GetStride(const Tensor& w)
{
	switch (w.type)
	{
	case Type::F32:
		return MultiplySizes(w.cols, 4);
	case Type::F16:
	case Type::BF16:
		return MultiplySizes(w.cols, 2);
	case Type::Q8_0:
		if (w.cols % 32 == 0)
			return MultiplySizes(w.cols / 32, 34);
	}
	throw std::invalid_argument("MatVec type or block size");
}

inline const uint8_t* GetExpert(const Tensor& w, size_t e, size_t batch, std::span<float> y)
{
	if (!w.data || !w.cols || !w.rows || e >= w.experts || y.size() != MultiplySizes(w.rows, batch))
		throw std::invalid_argument("MatVec tensor, expert or output");
	const size_t bytes = MultiplySizes(GetStride(w), w.rows);
	MultiplySizes(bytes, w.experts);
	return static_cast<const uint8_t*>(w.data) + bytes * e;
}

template<typename T>
inline T ReadValue(const void* p)
{
	T v;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline float DecodeHalf(uint16_t h)
{
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
	return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
#else
	const int e = (h >> 10) & 31;
	const uint32_t m = h & 1023;
	if (!e)
		return float(m) * ((h & 32768) ? -0x1p-24f : 0x1p-24f);
	const uint32_t sign = uint32_t(h & 32768) << 16;
	return std::bit_cast<float>(sign | (uint32_t(e == 31 ? 255 : e + 112) << 23) | (m << 13));
#endif
}

inline float Half(float x)
{
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
	return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(x), 0)));
#else
	const uint32_t bits = std::bit_cast<uint32_t>(x);
	const int exp = int((bits >> 23) & 255) - 127;
	if (exp > 15)
		return std::isnan(x) ? x : std::copysign(std::numeric_limits<float>::infinity(), x);
	if (exp < -25)
		return std::copysign(0.0f, x);
	const int shift = 13 + (std::max)(0, -14 - exp);
	const uint32_t m = (bits & 0x7fffff) | 0x800000;
	const uint32_t rounded = (m + (1u << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift;
	return DecodeHalf(uint16_t(((bits >> 16) & 32768) | (((std::max)(exp + 14, 0) << 10) + rounded)));
#endif
}

inline void DecodeRow(Type type, const uint8_t* p, float* row, size_t n, bool narrow)
{
	if (type == Type::F32)
		std::memcpy(row, p, n * 4);
	else if (type == Type::Q8_0)
	{
		for (size_t j = 0; j < n; j += 32, p += 34)
		{
			const float d = DecodeHalf(ReadValue<uint16_t>(p));
			for (int i = 0; i < 32; ++i)
				row[j + i] = d * float(std::int8_t(p[2 + i]));
		}
	}
	else
	{
		for (size_t j = 0; j < n; ++j)
		{
			const uint16_t h = ReadValue<uint16_t>(p + j * 2);
			row[j] = type == Type::F16 ? DecodeHalf(h) : std::bit_cast<float>(uint32_t(h) << 16);
		}
	}
	if (narrow)
		for (size_t j = 0; j < n; ++j)
			row[j] = Half(row[j]);
}

inline constexpr size_t Width = 64;
inline constexpr size_t Rows = 32;

struct Range
{
	float peak = 0;
	float least = std::numeric_limits<float>::infinity();
};

inline void AddScale(Range& range, float d)
{
	const float a = std::abs(d);
	if (a != 0)
		range.least = (std::min)(range.least, a);
	range.peak = (std::max)(a, range.peak);
}

#ifdef FMV_VNNI
inline constexpr int Pack = 4;
using Digit = uint8_t;
inline constexpr int Bias = 127;
#else
inline constexpr int Pack = 2;
using Digit = std::int16_t;
inline constexpr int Bias = 0;
#endif

struct Columns
{
	size_t cols, batch;
	std::vector<Digit> digits;
	std::vector<double> scales;
	std::vector<Range> ranges;
	std::vector<std::vector<float>> exceptional;
};

inline float GetScale(const float* x)
{
	float peak = 0;
	for (int j = 0; j < 32; ++j)
		peak = (std::max)(peak, std::abs(x[j]));
	return peak / 127.0f;
}

inline void QuantizeFloats(const float* x, size_t n, float* dst)
{
	for (size_t j = 0; j < n; j += 32)
	{
		const float s = GetScale(x + j);
		const float d = Half(s);
		bool zero = true;
		if (s == 0)
			for (size_t i = j; i < j + 32; ++i)
				zero &= x[i] == 0;
		for (size_t i = j; i < j + 32; ++i)
			dst[i] = (s == 0 && zero) ? 0 : d * std::round(x[i] / s);
	}
}

// Input [batch][cols]. Groups of 64 columns, blocks, pairs or fours, column.
inline Columns QuantizeColumns(std::span<const float> input, size_t cols)
{
	if (!cols || cols % 32 || input.size() % cols)
		throw std::invalid_argument("QuantizeColumns shape");
	Columns x{};
	x.cols = cols;
	x.batch = input.size() / cols;
	const size_t tiles = (x.batch + Width - 1) / Width;
	x.digits.resize(MultiplySizes(tiles, MultiplySizes(cols, Width)));
	x.scales.resize(x.digits.size() / 32);
	x.ranges.resize(x.batch);
	x.exceptional.resize(x.batch);
	for (size_t c = 0; c < x.batch; ++c)
	{
		const float* src = input.data() + c * cols;
		for (size_t j = 0; j < cols; j += 32)
		{
			const size_t base = (c / Width * cols + j) * Width;
			const float s = GetScale(src + j);
			const float d = Half(s);
			if (!std::isfinite(d) || (s == 0 && std::any_of(src + j, src + j + 32, [](float v) { return v != 0; })))
			{
				x.exceptional[c].resize(cols);
				QuantizeFloats(src, cols, x.exceptional[c].data());
				break;
			}
			AddScale(x.ranges[c], d);
			x.scales[base / 32 + c % Width] = d;
			for (int i = 0; i < 32; ++i)
			{
				// A scale of zero in FP16 makes the block zero, even if the FP32 division is subnormal.
				const int v = d == 0 ? 0 : int(std::round(src[j + i] / s));
				x.digits[base + (i / Pack * Width + c % Width) * Pack + i % Pack] = Digit(v + Bias);
			}
		}
	}
	return x;
}

inline float RecomputeOutput(const uint8_t* w, const Columns& x, size_t c)
{
	const float* special = x.exceptional[c].empty() ? nullptr : x.exceptional[c].data();
	double sum = 0;
	for (size_t j = 0; j < x.cols; j += 32, w += 34)
	{
		const size_t base = (c / Width * x.cols + j) * Width;
		const float dw = DecodeHalf(ReadValue<uint16_t>(w));
		const float dx = float(x.scales[base / 32 + c % Width]);
		for (int i = 0; i < 32; ++i)
		{
			const size_t k = (i / Pack * Width + c % Width) * Pack + i % Pack;
			const float v = special ? special[j + i] : dx * float(int(x.digits[base + k]) - Bias);
			sum += double(dw * float(std::int8_t(w[2 + i]))) * v;
		}
	}
	return float(sum);
}

// Reads only the 32 bytes of weights of this block.
inline void AccumulateBlock(double* a, const uint8_t* w, double dw, const Digit* x, const double* dx)
{
#ifdef FMV_VNNI
	__m512i even[4]{}, odd[4]{};
	for (int g = 0; g < 8; g += 2)
	{
		const __m512i u = _mm512_set1_epi32(ReadValue<int32_t>(w + 4 * g));
		const __m512i v = _mm512_set1_epi32(ReadValue<int32_t>(w + 4 * g + 4));
		const Digit* q = x + g * 4 * Width;
		for (int k = 0; k < 4; ++k)
		{
			even[k] = _mm512_dpbusd_epi32(even[k], _mm512_loadu_si512(q + k * 64), u);
			odd[k] = _mm512_dpbusd_epi32(odd[k], _mm512_loadu_si512(q + k * 64 + 256), v);
		}
	}
	const __m256i weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
	const __m256i part = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(Bias), weights);
	__m128i bias = _mm_add_epi32(_mm256_castsi256_si128(part), _mm256_extracti128_si256(part, 1));
	bias = _mm_hadd_epi32(bias, bias);
	bias = _mm_hadd_epi32(bias, bias);
	const __m512i offset = _mm512_broadcastd_epi32(bias);
	for (int k = 0; k < 4; ++k)
	{
		const __m512i dot = _mm512_sub_epi32(_mm512_add_epi32(even[k], odd[k]), offset);
		const __m512d lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dot));
		const __m512d hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(dot, 1));
		const __m512d s0 = _mm512_mul_pd(_mm512_set1_pd(dw), _mm512_loadu_pd(dx + k * 16));
		const __m512d s1 = _mm512_mul_pd(_mm512_set1_pd(dw), _mm512_loadu_pd(dx + k * 16 + 8));
		double* p = a + k * 16;
		_mm512_store_pd(p, _mm512_fmadd_pd(lo, s0, _mm512_load_pd(p)));
		_mm512_store_pd(p + 8, _mm512_fmadd_pd(hi, s1, _mm512_load_pd(p + 8)));
	}
#elif defined(FMV_AVX2)
	__m256i dot[8]{};
	for (int g = 0; g < 16; ++g)
	{
		const __m128i pair = _mm_cvtsi32_si128(ReadValue<uint16_t>(w + 2 * g));
		const __m256i wb = _mm256_broadcastd_epi32(_mm_cvtepi8_epi16(pair));
		for (int k = 0; k < 8; ++k)
		{
			const auto* q = reinterpret_cast<const __m256i*>(x + g * 2 * Width + k * 16);
			dot[k] = _mm256_add_epi32(dot[k], _mm256_madd_epi16(wb, _mm256_loadu_si256(q)));
		}
	}
	for (int k = 0; k < 8; ++k)
	{
		const __m256d lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(dot[k]));
		const __m256d hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256(dot[k], 1));
		const __m256d s0 = _mm256_mul_pd(_mm256_set1_pd(dw), _mm256_loadu_pd(dx + k * 8));
		const __m256d s1 = _mm256_mul_pd(_mm256_set1_pd(dw), _mm256_loadu_pd(dx + k * 8 + 4));
		double* p = a + k * 8;
		_mm256_store_pd(p, _mm256_add_pd(_mm256_load_pd(p), _mm256_mul_pd(lo, s0)));
		_mm256_store_pd(p + 4, _mm256_add_pd(_mm256_load_pd(p + 4), _mm256_mul_pd(hi, s1)));
	}
#else
	for (size_t c = 0; c < Width; ++c)
	{
		int dot = 0;
		for (int i = 0; i < 32; ++i)
			dot += int(std::int8_t(w[i])) * x[(i / 2 * Width + c) * 2 + i % 2];
		a[c] += double(dot) * (dw * dx[c]);
	}
#endif
}

inline bool CertifyOutput(double sum, size_t n, Range w, Range x)
{
	if (!std::isfinite(sum) || n > (1u << 30))
		return false;
	const double bound = double(n) * 16384 * double(w.peak) * x.peak;
	// The step of each scale is >= least / 2048. Do all the prefixes fit in 53 bits?
	if (bound <= double(w.least) * x.least * 0x1p31)
		return true;
	const double error = bound * (double(n) * 0x1p-50);
	return std::bit_cast<uint32_t>(float(sum - error)) == std::bit_cast<uint32_t>(float(sum + error));
}

inline size_t RunMatVecBlockBatch(const Tensor& w, size_t e, const Columns& x, std::span<float> y)
{
	if (w.type != Type::Q8_0 || w.cols != x.cols)
		throw std::invalid_argument("MatVec Q8_0 shape");
	const auto* data = GetExpert(w, e, x.batch, y);
	const size_t stride = GetStride(w);
	const size_t chunks = (w.rows + Rows - 1) / Rows;
	const auto tasks = std::int64_t(chunks * ((x.batch + Width - 1) / Width));
	std::int64_t retries = 0;
#ifdef _OPENMP
	#pragma omp parallel for schedule(static) reduction(+:retries)
#endif
	for (std::int64_t task = 0; task < tasks; ++task)
	{
		const size_t r0 = task % chunks * Rows;
		const size_t c0 = task / chunks * Width;
		const size_t nr = (std::min)(Rows, w.rows - r0);
		const size_t nc = (std::min)(Width, x.batch - c0);
		alignas(64) double acc[Rows][Width]{};
		Range ranges[Rows]{};
		for (size_t b = 0; b < w.cols / 32; ++b)
		{
			const size_t base = c0 * w.cols + b * Width * 32;
			const uint8_t* block = data + r0 * stride + 34 * b;
			for (size_t r = 0; r < nr; ++r)
			{
				const auto* p = block + r * stride;
				const float d = DecodeHalf(ReadValue<uint16_t>(p));
				AddScale(ranges[r], d);
				AccumulateBlock(acc[r], p + 2, d, x.digits.data() + base, x.scales.data() + base / 32);
			}
		}
		for (size_t r = 0; r < nr; ++r)
			for (size_t k = 0; k < nc; ++k)
			{
				const size_t c = c0 + k;
				const double sum = acc[r][k];
				float& out = y[(r0 + r) * x.batch + c];
				if (x.exceptional[c].empty() && CertifyOutput(sum, w.cols, ranges[r], x.ranges[c]))
					out = float(sum);
				else
				{
					++retries;
					out = RecomputeOutput(data + (r0 + r) * stride, x, c);
				}
			}
	}
	return size_t(retries);
}

inline void MultiplyRow(const float* w, const float* x, size_t n, size_t count, float* out)
{
	alignas(64) double sum[Width]{};
	for (size_t j = 0; j < n; ++j, x += Width)
	{
#ifdef FMV_VNNI
		const __m512d a = _mm512_set1_pd(w[j]);
		for (size_t k = 0; k < Width; k += 8)
		{
			const __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(x + k));
			_mm512_store_pd(sum + k, _mm512_fmadd_pd(a, v, _mm512_load_pd(sum + k)));
		}
#elif defined(FMV_AVX2)
		const __m256d a = _mm256_set1_pd(w[j]);
		for (size_t k = 0; k < Width; k += 4)
		{
			const __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(x + k));
			_mm256_store_pd(sum + k, _mm256_add_pd(_mm256_load_pd(sum + k), _mm256_mul_pd(a, v)));
		}
#else
		for (size_t k = 0; k < count; ++k)
			sum[k] += double(w[j]) * x[k];
#endif
	}
	for (size_t k = 0; k < count; ++k)
		out[k] = float(sum[k]);
}

inline void RunMatVecExactBatch(const Tensor& w, size_t e, std::span<const float> input,
	std::span<float> y, bool narrow_weights = false)
{
	if (!w.cols || input.size() % w.cols)
		throw std::invalid_argument("MatVec columns");
	const size_t batch = input.size() / w.cols;
	const auto* data = GetExpert(w, e, batch, y);
	const size_t stride = GetStride(w);
	const size_t tiles = (batch + Width - 1) / Width;
	std::vector<float> x(MultiplySizes(tiles, MultiplySizes(w.cols, Width)));
	std::vector<float> temp(w.cols);
	for (size_t c = 0; c < batch; ++c)
	{
		const float* src = input.data() + c * w.cols;
		if (w.type == Type::Q8_0)
		{
			QuantizeFloats(src, w.cols, temp.data());
			src = temp.data();
		}
		for (size_t j = 0; j < w.cols; ++j)
			x[(c / Width * w.cols + j) * Width + c % Width] = src[j];
	}
	const size_t chunks = (w.rows + Rows - 1) / Rows;
	const auto tasks = std::int64_t(tiles * chunks);
#ifdef _OPENMP
	#pragma omp parallel
#endif
	{
		std::vector<float> row(w.cols);
#ifdef _OPENMP
		#pragma omp for schedule(static)
#endif
		for (std::int64_t task = 0; task < tasks; ++task)
		{
			const size_t r0 = task % chunks * Rows;
			const size_t c0 = task / chunks * Width;
			const size_t count = (std::min)(Width, batch - c0);
			for (size_t r = r0; r < (std::min)(w.rows, r0 + Rows); ++r)
			{
				DecodeRow(w.type, data + r * stride, row.data(), w.cols, narrow_weights);
				MultiplyRow(row.data(), x.data() + c0 * w.cols, w.cols, count, y.data() + r * batch + c0);
			}
		}
	}
}

// x[batch][cols], y[rows][batch]. Returns how many outputs were done again.
inline size_t RunMatVec(const Tensor& w, size_t e, std::span<const float> x,
	std::span<float> y, Mode mode = Mode::Auto, bool narrow_weights = false)
{
	if (mode == Mode::Auto && w.type == Type::Q8_0 && !narrow_weights)
		return RunMatVecBlockBatch(w, e, QuantizeColumns(x, w.cols), y);
	RunMatVecExactBatch(w, e, x, y, narrow_weights);
	return 0;
}
}

#undef FMV_VNNI
#undef FMV_AVX2
