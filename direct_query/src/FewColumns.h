#pragma once
// Matrix products for a few inputs at a time (1 to a few dozen), each row of
// weights read once for all of them. Needs AVX-512 (F, BW, DQ, VL, VNNI), or AVX2 through Wide.h.
//
// Every output has the bits of the strict order in Ops.h. The vector sum adds the
// same exact products in another order. With A = sum of |products| and n terms, any
// order of additions stays within n*u/(1 - n*u) * A of the true sum, u = 2^-53, so
// the strict order is within n*u*A of it and the vector one, with far fewer additions in
// a row, within about n/16*u*A: n * A * 2^-52 covers both and the terms of u^2. When both
// ends of the margin round to the same float, the strict order rounds to it too.
// Otherwise that output is redone in the strict order.

#include <immintrin.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "Ops.h"

inline std::atomic<uint64_t> g_fewOutputs{ 0 };    // Outputs computed.
inline std::atomic<uint64_t> g_fewRecomputed{ 0 }; // Outputs redone in the strict order.

// Order in which SumBlocks leaves the sums of 8 blocks.
inline constexpr int BLOCK_ORDER[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };

struct FewInputs
{
	uint64_t cols = 0;
	uint32_t count = 0;
	std::vector<float> x;         // [count][cols]
	std::vector<uint8_t> digits;  // [count][cols], the rounded value + 127.
	std::vector<double> scales;   // [count][blocks], groups of 8 in BLOCK_ORDER, the rest plain.
	std::vector<uint8_t> strict;  // [count] 1: the rounding left the usual range, use the strict order.
	const uint8_t* mapped = nullptr; // The digits, when they are in a file and not in `digits`.
};

inline const uint8_t* GetDigits(const FewInputs& in, uint64_t column)
{
	return (in.mapped ? in.mapped : in.digits.data()) + column * in.cols;
}

inline void SetInputs(FewInputs& in, uint32_t count, uint64_t cols)
{
	in.cols = cols;
	in.count = count;
	in.x.resize(count * cols);
	in.strict.assign(count, 0);
	in.mapped = nullptr;
}

inline float* GetInput(FewInputs& in, uint32_t column)
{
	return in.x.data() + column * in.cols;
}

inline uint64_t GetScaleSlot(uint64_t block, uint64_t blocks)
{
	static const int slot[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
	return block < blocks / 8 * 8 ? block / 8 * 8 + slot[block % 8] : block;
}

// round() of 16 floats, |x| < 2^23: halves go away from zero.
inline __m512i RoundAway(__m512 x)
{
	__m512 sign = _mm512_and_ps(x, _mm512_set1_ps(-0.0f));
	return _mm512_cvttps_epi32(_mm512_add_ps(x, _mm512_or_ps(sign, _mm512_set1_ps(0x1.fffffep-2f))));
}

// The Q8 rounding of QuantizeInput, kept as digits and scales. Room for them comes from ReserveDigits.
inline void QuantizeColumn(FewInputs& in, uint32_t column)
{
	uint64_t blocks = in.cols / 32;
	const float* x = in.x.data() + column * in.cols;
	uint8_t* digits = in.digits.data() + column * in.cols;
	double* scales = in.scales.data() + column * blocks;
	for (uint64_t b = 0; b < blocks; b++, x += 32, digits += 32)
	{
		__m512 low = _mm512_loadu_ps(x);
		__m512 high = _mm512_loadu_ps(x + 16);
		float peak = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(low), _mm512_abs_ps(high)));
		float scale = peak / 127.0f;
		float stored = RoundHalf(scale);
		scales[GetScaleSlot(b, blocks)] = stored;
		if (!std::isfinite(stored) || (scale == 0 && peak != 0))
		{
			in.strict[column] = 1;
			return;
		}
		if (stored == 0)
		{
			memset(digits, 127, 32);
			continue;
		}
		__m512 divisor = _mm512_set1_ps(scale);
		__m512i bias = _mm512_set1_epi32(127);
		_mm_storeu_si128((__m128i*)digits, _mm512_cvtepi32_epi8(_mm512_add_epi32(RoundAway(_mm512_div_ps(low, divisor)), bias)));
		_mm_storeu_si128((__m128i*)(digits + 16), _mm512_cvtepi32_epi8(_mm512_add_epi32(RoundAway(_mm512_div_ps(high, divisor)), bias)));
	}
}

inline void ReserveDigits(FewInputs& in)
{
	in.digits.resize(in.count * in.cols);
	in.scales.resize(in.count * (in.cols / 32));
}

// Eight blocks, two per register -> their eight sums, in BLOCK_ORDER.
inline __m256i SumBlocks(__m512i a, __m512i b, __m512i c, __m512i d)
{
	__m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
	__m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
	__m512i all = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
	__m512i even = _mm512_shuffle_i64x2(all, all, _MM_SHUFFLE(2, 0, 2, 0));
	__m512i odd = _mm512_shuffle_i64x2(all, all, _MM_SHUFFLE(3, 1, 3, 1));
	return _mm512_castsi512_si256(_mm512_add_epi32(even, odd));
}

inline uint16_t ReadShort(const uint8_t* p)
{
	uint16_t value;
	memcpy(&value, p, 2);
	return value;
}

inline float DecodeShort(uint16_t half)
{
	return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
}

// size = sum of |products|, or more. True: `sum` rounds to the float of the strict order.
inline bool CheckSum(double sum, double size, uint64_t terms, float& out)
{
	out = (float)sum;
	double margin = size * ((double)terms * 0x1p-52);
	if (!std::isfinite(margin) || !std::isfinite(sum))
		return false;
	float low = (float)(sum - margin);
	float high = (float)(sum + margin);
	return memcmp(&low, &high, 4) == 0;
}

// The strict order for one output.
inline float RunStrictRow(Storage storage, const WeightView& w, uint64_t expert, uint64_t row, const float* x, bool half)
{
	std::vector<float> weights(w.cols), quantized;
	if (storage == STORAGE_DECODE && IsKType(w.type))
	{
		QuantizeInput(x, w.cols, quantized);
		return (float)SumKRow(w.type, GetWeightRow(w, expert, row), quantized.data(), w.cols);
	}
	DecodeRow(w.type, GetWeightRow(w, expert, row), w.cols, weights.data());
	if (storage == STORAGE_DECODE && half)
		RoundHalfList(weights);
	if (storage == STORAGE_DECODE && w.type == TYPE_Q8_0)
	{
		QuantizeInput(x, w.cols, quantized);
		x = quantized.data();
	}
	return (float)SumProducts(weights.data(), x, w.cols);
}

// Same, from the digits already there.
inline float RunStrictDigits(const uint8_t* p, const uint8_t* digits, const double* scales, uint64_t blocks)
{
	double sum = 0;
	for (uint64_t b = 0; b < blocks; b++, p += 34, digits += 32)
	{
		// Up to 41 bits: the product of the four factors is exact in any order.
		__m512d scale = _mm512_set1_pd((double)DecodeShort(ReadShort(p)) * scales[GetScaleSlot(b, blocks)]);
		__m512i w = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(p + 2)));
		__m512i x = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)digits)), _mm512_set1_epi16(127));
		__m512i products = _mm512_mullo_epi16(w, x); // |product| <= 128 * 127.
		alignas(64) int16_t items[32];
		_mm512_store_si512(items, products);
		alignas(64) double part[32];
		for (int i = 0; i < 32; i += 8)
			_mm512_store_pd(part + i, _mm512_mul_pd(scale, _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_load_si128((const __m128i*)(items + i))))));
		for (int i = 0; i < 32; i++)
			sum += part[i];
	}
	return (float)sum;
}

// Sum of |products| of one row, for the few outputs the quick bound cannot settle.
inline double GetDigitsSize(const uint8_t* p, const uint8_t* digits, const double* scales, uint64_t blocks)
{
	double size = 0;
	const __m256i bias = _mm256_set1_epi8(127);
	for (uint64_t b = 0; b < blocks; b++, p += 34, digits += 32)
	{
		__m256i w = _mm256_abs_epi8(_mm256_loadu_si256((const __m256i*)(p + 2))); // -128 stays 128, unsigned.
		__m256i x = _mm256_abs_epi8(_mm256_sub_epi8(_mm256_loadu_si256((const __m256i*)digits), bias));
		int sum = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(_mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x)));
		size += std::fabs((double)DecodeShort(ReadShort(p)) * scales[GetScaleSlot(b, blocks)]) * sum;
	}
	return size;
}

struct FewColumn
{
	const float* x;
	const uint8_t* digits;
	const double* scales;
	float* y;
	const double* blockSums = nullptr; // SumInputBlocks, for the weights of KQuants.h.
};

#include "KProducts.h"

template <int N>
inline uint64_t RunRowsQ8(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const FewColumn* columns)
{
	const __m512i bias = _mm512_set1_epi8(127);
	const __m512i zero = _mm512_setzero_si512();
	uint64_t blocks = w.cols / 32;
	uint64_t groups = blocks / 8;
	uint64_t recomputed = 0;
	for (uint64_t r = firstRow; r < firstRow + rows; r++)
	{
		const uint8_t* row = GetWeightRow(w, expert, r);
		const uint8_t* p = row;
		__m512d sum[N], size[N];
		for (int c = 0; c < N; c++)
			sum[c] = size[c] = _mm512_setzero_pd();
		for (uint64_t g = 0; g < groups; g++, p += 8 * 34)
		{
			__m512i weights[4];
			for (int k = 0; k < 4; k++)
				weights[k] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(p + 68 * k + 2))), _mm256_loadu_si256((const __m256i*)(p + 68 * k + 36)), 1);
			__m256i extra = SumBlocks(_mm512_dpbusd_epi32(zero, bias, weights[0]), _mm512_dpbusd_epi32(zero, bias, weights[1]), _mm512_dpbusd_epi32(zero, bias, weights[2]), _mm512_dpbusd_epi32(zero, bias, weights[3]));
			__m128i halves = _mm_set_epi16((short)ReadShort(p + 7 * 34), (short)ReadShort(p + 5 * 34), (short)ReadShort(p + 3 * 34), (short)ReadShort(p + 34),
				(short)ReadShort(p + 6 * 34), (short)ReadShort(p + 4 * 34), (short)ReadShort(p + 2 * 34), (short)ReadShort(p));
			__m512d weightScale = _mm512_cvtps_pd(_mm256_cvtph_ps(halves));
			for (int c = 0; c < N; c++)
			{
				const uint8_t* q = columns[c].digits + g * 256;
				__m256i dot = SumBlocks(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(q), weights[0]), _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(q + 64), weights[1]),
					_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(q + 128), weights[2]), _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(q + 192), weights[3]));
				__m512d scale = _mm512_mul_pd(weightScale, _mm512_loadu_pd(columns[c].scales + g * 8));
				sum[c] = _mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm256_sub_epi32(dot, extra)), scale, sum[c]);
				size[c] = _mm512_add_pd(size[c], _mm512_abs_pd(scale));
			}
		}
		for (int c = 0; c < N; c++)
		{
			double total = _mm512_reduce_add_pd(sum[c]);
			double scales = _mm512_reduce_add_pd(size[c]);
			const uint8_t* tail = p;
			for (uint64_t b = groups * 8; b < blocks; b++, tail += 34)
			{
				int dot = 0;
				for (int i = 0; i < 32; i++)
					dot += (int)(int8_t)tail[2 + i] * ((int)columns[c].digits[b * 32 + i] - 127);
				double scale = (double)DecodeShort(ReadShort(tail)) * columns[c].scales[b];
				total += dot * scale;
				scales += std::fabs(scale);
			}
			// 32 * 128 * 127 < 2^19: no block can hold more.
			if (!CheckSum(total, scales * 0x1p19, w.cols, columns[c].y[r]) && !CheckSum(total, GetDigitsSize(row, columns[c].digits, columns[c].scales, blocks), w.cols, columns[c].y[r]))
			{
				columns[c].y[r] = RunStrictDigits(row, columns[c].digits, columns[c].scales, blocks);
				recomputed++;
			}
		}
	}
	return recomputed;
}

template <uint32_t TYPE>
inline __m512 LoadWeights(const uint8_t* row, uint64_t at)
{
	if constexpr (TYPE == TYPE_BF16)
		return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(row + 2 * at))), 16));
	else if constexpr (TYPE == TYPE_F16)
		return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + 2 * at)));
	else
		return _mm512_loadu_ps(row + 4 * at);
}

// Weights that are real numbers, or any other format decoded to floats first.
template <uint32_t TYPE, int N>
inline uint64_t RunRowsReal(Storage storage, const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const FewColumn* columns, bool half)
{
	uint64_t recomputed = 0;
	bool decoded = TYPE != w.type;
	bool narrow = half && storage == STORAGE_DECODE;
	std::vector<float> buffer(decoded ? w.cols : 0), rest(32);
	for (uint64_t r = firstRow; r < firstRow + rows; r++)
	{
		const uint8_t* row = GetWeightRow(w, expert, r);
		if (decoded)
		{
			DecodeRow(w.type, row, w.cols, buffer.data());
			row = (const uint8_t*)buffer.data();
		}
		__m512d sum[N][2], size[N][2];
		for (int c = 0; c < N; c++)
			sum[c][0] = sum[c][1] = size[c][0] = size[c][1] = _mm512_setzero_pd();
		for (uint64_t at = 0; at < w.cols; at += 16)
		{
			uint64_t left = w.cols - at;
			__m512 weights;
			__mmask16 mask = left >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << left) - 1);
			if (left >= 16)
				weights = LoadWeights<TYPE>(row, at);
			else
			{
				// Never read past the row: it may be the last of the file.
				memset(rest.data(), 0, 64);
				memcpy(rest.data(), row + at * (TYPE == TYPE_F32 ? 4 : 2), left * (TYPE == TYPE_F32 ? 4 : 2));
				weights = LoadWeights<TYPE>((const uint8_t*)rest.data(), 0);
			}
			if (narrow)
				weights = _mm512_cvtph_ps(_mm512_cvtps_ph(weights, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
			__m512d low = _mm512_cvtps_pd(_mm512_castps512_ps256(weights));
			__m512d high = _mm512_cvtps_pd(_mm512_extractf32x8_ps(weights, 1));
			for (int c = 0; c < N; c++)
			{
				__m512 x = _mm512_maskz_loadu_ps(mask, columns[c].x + at);
				__m512d a = _mm512_cvtps_pd(_mm512_castps512_ps256(x));
				__m512d b = _mm512_cvtps_pd(_mm512_extractf32x8_ps(x, 1));
				sum[c][0] = _mm512_fmadd_pd(low, a, sum[c][0]);
				sum[c][1] = _mm512_fmadd_pd(high, b, sum[c][1]);
				size[c][0] = _mm512_fmadd_pd(_mm512_abs_pd(low), _mm512_abs_pd(a), size[c][0]);
				size[c][1] = _mm512_fmadd_pd(_mm512_abs_pd(high), _mm512_abs_pd(b), size[c][1]);
			}
		}
		for (int c = 0; c < N; c++)
		{
			double total = _mm512_reduce_add_pd(_mm512_add_pd(sum[c][0], sum[c][1]));
			double whole = _mm512_reduce_add_pd(_mm512_add_pd(size[c][0], size[c][1]));
			if (!CheckSum(total, whole, w.cols + 16, columns[c].y[r]))
			{
				columns[c].y[r] = RunStrictRow(storage, w, expert, r, columns[c].x, half);
				recomputed++;
			}
		}
	}
	return recomputed;
}

template <uint32_t TYPE>
inline uint64_t RunColumnsReal(Storage storage, const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const FewColumn* columns, size_t count, bool half)
{
	uint64_t recomputed = 0;
	for (; count >= 4; count -= 4, columns += 4)
		recomputed += RunRowsReal<TYPE, 4>(storage, w, expert, firstRow, rows, columns, half);
	switch (count)
	{
	case 3: return recomputed + RunRowsReal<TYPE, 3>(storage, w, expert, firstRow, rows, columns, half);
	case 2: return recomputed + RunRowsReal<TYPE, 2>(storage, w, expert, firstRow, rows, columns, half);
	case 1: return recomputed + RunRowsReal<TYPE, 1>(storage, w, expert, firstRow, rows, columns, half);
	}
	return recomputed;
}

inline uint64_t RunColumnsQ8(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const FewColumn* columns, size_t count)
{
	uint64_t recomputed = 0;
	for (; count >= 8; count -= 8, columns += 8)
		recomputed += RunRowsQ8<8>(w, expert, firstRow, rows, columns);
	switch (count)
	{
	case 7: return recomputed + RunRowsQ8<7>(w, expert, firstRow, rows, columns);
	case 6: return recomputed + RunRowsQ8<6>(w, expert, firstRow, rows, columns);
	case 5: return recomputed + RunRowsQ8<5>(w, expert, firstRow, rows, columns);
	case 4: return recomputed + RunRowsQ8<4>(w, expert, firstRow, rows, columns);
	case 3: return recomputed + RunRowsQ8<3>(w, expert, firstRow, rows, columns);
	case 2: return recomputed + RunRowsQ8<2>(w, expert, firstRow, rows, columns);
	case 1: return recomputed + RunRowsQ8<1>(w, expert, firstRow, rows, columns);
	}
	return recomputed;
}

// One matrix times some of the columns of an input list.
struct Product
{
	const WeightView* weight = nullptr;
	uint64_t expert = 0;
	const FewInputs* input = nullptr;
	std::vector<uint32_t> columns;
	std::vector<float*> outputs; // One per column, [rows].
	bool half = false;           // The router, which the engine uploads as half.
};

inline void AddProduct(std::vector<Product>& list, const WeightView& weight, uint64_t expert, const FewInputs& input, float* out, bool half = false)
{
	Product product;
	product.weight = &weight;
	product.expert = expert;
	product.input = &input;
	product.half = half;
	for (uint32_t c = 0; c < input.count; c++)
	{
		product.columns.push_back(c);
		product.outputs.push_back(out + c * weight.rows);
	}
	list.push_back(std::move(product));
}

inline void RunProductRows(Storage storage, const Product& product, uint64_t firstRow, uint64_t rows)
{
	const WeightView& w = *product.weight;
	const FewInputs& in = *product.input;
	bool digits = storage == STORAGE_DECODE && TakesDigits(w.type);
	uint64_t recomputed = 0;
	std::vector<FewColumn> columns;
	columns.reserve(product.columns.size());
	for (size_t i = 0; i < product.columns.size(); i++)
	{
		uint32_t c = product.columns[i];
		const float* x = in.x.data() + c * in.cols;
		if (digits && in.strict[c])
		{
			for (uint64_t r = firstRow; r < firstRow + rows; r++)
				product.outputs[i][r] = RunStrictRow(storage, w, product.expert, r, x, product.half);
			recomputed += rows;
			continue;
		}
		columns.push_back({ x, digits ? GetDigits(in, c) : nullptr, digits ? in.scales.data() + c * (in.cols / 32) : nullptr, product.outputs[i] });
	}
	if (digits && IsKType(w.type))
		recomputed += RunColumnsK(w, product.expert, firstRow, rows, columns.data(), columns.size());
	else if (digits)
		recomputed += RunColumnsQ8(w, product.expert, firstRow, rows, columns.data(), columns.size());
	else if (w.type == TYPE_BF16)
		recomputed += RunColumnsReal<TYPE_BF16>(storage, w, product.expert, firstRow, rows, columns.data(), columns.size(), product.half);
	else if (w.type == TYPE_F16)
		recomputed += RunColumnsReal<TYPE_F16>(storage, w, product.expert, firstRow, rows, columns.data(), columns.size(), product.half);
	else
		recomputed += RunColumnsReal<TYPE_F32>(storage, w, product.expert, firstRow, rows, columns.data(), columns.size(), product.half);
	g_fewOutputs.fetch_add(rows * product.columns.size(), std::memory_order_relaxed);
	g_fewRecomputed.fetch_add(recomputed, std::memory_order_relaxed);
}

// Many columns: tiles of 64, the same digits or reals of all of them side by side, so that one
// weight meets the 64 at once and stays in the cache.
constexpr uint32_t TILE = 64;
constexpr uint32_t TILE_FROM = 12; // Fewer columns than this go one by one.
constexpr uint32_t TILE_ROWS = 32;

struct ColumnTile
{
	const FewInputs* input = nullptr;
	bool digits = false;
	uint32_t count = 0;
	uint32_t columns[TILE];
	std::vector<uint8_t> x;    // Digits: [cols / 4][TILE][4]. Reals: [cols][TILE] floats.
	std::vector<double> scales; // [blocks][TILE]
	double norms[TILE]; // Of the scales of each column, a hair above.
	std::vector<double> blockSums; // [blocks][TILE] the digits of a block, summed, times its scale.
	double sumNorms[TILE];
};

inline void FillTile(ColumnTile& tile)
{
	const FewInputs& in = *tile.input;
	uint64_t cols = in.cols, blocks = cols / 32;
	if (!tile.digits)
	{
		tile.x.assign(cols * TILE * 4, 0);
		float* out = (float*)tile.x.data();
		for (uint64_t first = 0; first < cols; first += 16)
			for (uint32_t k = 0; k < tile.count; k++)
			{
				const float* x = in.x.data() + tile.columns[k] * cols;
				for (uint64_t j = first; j < std::min(first + 16, cols); j++)
					out[j * TILE + k] = x[j];
			}
		return;
	}
	tile.x.assign(cols * TILE, 127);
	tile.scales.assign(blocks * TILE, 0);
	tile.blockSums.assign(blocks * TILE, 0);
	std::vector<double> sums(blocks);
	uint32_t* out = (uint32_t*)tile.x.data();
	for (uint32_t k = 0; k < tile.count; k++)
	{
		const uint8_t* digits = GetDigits(in, tile.columns[k]);
		const double* scales = in.scales.data() + tile.columns[k] * blocks;
		double squares = 0;
		for (uint64_t i = 0; i < cols / 4; i++)
			memcpy(out + i * TILE + k, digits + 4 * i, 4);
		for (uint64_t b = 0; b < blocks; b++)
		{
			double scale = scales[GetScaleSlot(b, blocks)];
			tile.scales[b * TILE + k] = scale;
			squares += scale * scale;
		}
		tile.norms[k] = std::sqrt(squares) * (1 + 0x1p-30);
		SumInputBlocks(digits, scales, blocks, sums.data());
		squares = 0;
		for (uint64_t b = 0; b < blocks; b++)
		{
			double sum = sums[GetScaleSlot(b, blocks)];
			tile.blockSums[b * TILE + k] = sum;
			squares += sum * sum;
		}
		tile.sumNorms[k] = std::sqrt(squares) * (1 + 0x1p-30);
	}
}

// outputs[k][row] for the columns of a tile, Q8 weights and digits. No block holds more than
// 2^19 times the two scales, and the sum over the blocks of |scale * scale| is at most the product of
// the two norms (Cauchy-Schwarz): that is the size CheckSum asks for, without a second pass.
inline uint64_t RunTileQ8(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const ColumnTile& tile, float* const* outputs)
{
	const FewInputs& in = *tile.input;
	uint64_t blocks = w.cols / 32, recomputed = 0;
	alignas(64) double sums[TILE_ROWS][TILE] = {};
	double squares[TILE_ROWS] = {};
	const uint8_t* data = GetWeightRow(w, expert, firstRow);
	for (uint64_t b = 0; b < blocks; b++)
		for (uint64_t r = 0; r < rows; r++)
		{
			const uint8_t* p = data + r * w.rowBytes + 34 * b;
			float scale = DecodeShort(ReadShort(p));
			squares[r] += (double)scale * scale;
			fast::AccumulateBlock(sums[r], p + 2, scale, tile.x.data() + b * 32 * TILE, tile.scales.data() + b * TILE);
		}
	for (uint64_t r = 0; r < rows; r++)
	{
		double norm = std::sqrt(squares[r]) * (1 + 0x1p-30) * 0x1p19;
		for (uint32_t k = 0; k < tile.count; k++)
		{
			float& out = outputs[k][firstRow + r];
			if (CheckSum(sums[r][k], norm * tile.norms[k], w.cols, out))
				continue;
			const uint8_t* row = data + r * w.rowBytes;
			const uint8_t* digits = GetDigits(in, tile.columns[k]);
			const double* scales = in.scales.data() + tile.columns[k] * blocks;
			if (!CheckSum(sums[r][k], GetDigitsSize(row, digits, scales, blocks), w.cols, out))
			{
				out = RunStrictDigits(row, digits, scales, blocks);
				recomputed++;
			}
		}
	}
	return recomputed;
}

// Same for weights of 4, 5 and 6 bits. A block of 32 holds at most 31 * 127 * 32 < 2^17 before its scale, and with the scales
// of Q6_K inside, 32 * 127 * 32 * 128 < 2^24.
template <uint32_t TYPE>
inline uint64_t RunTileK(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const ColumnTile& tile, float* const* outputs)
{
	const FewInputs& in = *tile.input;
	uint64_t cols = w.cols, blocks = cols / 32, recomputed = 0;
	alignas(64) double sums[TILE_ROWS][TILE] = {};
	thread_local OpenRows open;
	FillOpenRows<TYPE>(open, GetWeightRow(w, expert, firstRow), w.rowBytes, rows, cols);
	for (uint64_t b = 0; b < blocks; b++)
		for (uint64_t r = 0; r < rows; r++)
		{
			const int8_t* codes = open.codes.data() + r * cols + b * 32;
			const uint8_t* x = tile.x.data() + b * 32 * TILE;
			const double* scales = tile.scales.data() + b * TILE;
			double scale = open.scale[r * blocks + b];
			if constexpr (TYPE == TYPE_Q6_K)
				AddHalvesK(sums[r], codes, open.scales.data() + (r * blocks + b) * 2, scale, x, scales);
			else
			{
				fast::AccumulateBlock(sums[r], (const uint8_t*)codes, scale, x, scales);
				const __m512d low = _mm512_set1_pd(-open.low[r * blocks + b]);
				const double* inputs = tile.blockSums.data() + b * TILE;
				for (uint32_t k = 0; k < TILE; k += 8)
					_mm512_store_pd(sums[r] + k, _mm512_fmadd_pd(low, _mm512_loadu_pd(inputs + k), _mm512_load_pd(sums[r] + k)));
			}
		}
	for (uint64_t r = 0; r < rows; r++)
		for (uint32_t k = 0; k < tile.count; k++)
		{
			double size = open.norms[r] * tile.norms[k] * (TYPE == TYPE_Q6_K ? 0x1p24 : 0x1p17) + open.lowNorms[r] * tile.sumNorms[k];
			if (CheckSum(sums[r][k], size, cols / 16, outputs[k][firstRow + r]))
				continue;
			uint32_t c = tile.columns[k];
			FewColumn column{ in.x.data() + c * cols, GetDigits(in, c), in.scales.data() + c * blocks, outputs[k] };
			recomputed += RunColumnsK<TYPE>(w, expert, firstRow + r, 1, &column, 1);
		}
	return recomputed;
}

inline uint64_t RunTileDigits(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const ColumnTile& tile, float* const* outputs)
{
	switch (w.type)
	{
	case TYPE_Q4_K: return RunTileK<TYPE_Q4_K>(w, expert, firstRow, rows, tile, outputs);
	case TYPE_Q5_K: return RunTileK<TYPE_Q5_K>(w, expert, firstRow, rows, tile, outputs);
	case TYPE_Q6_K: return RunTileK<TYPE_Q6_K>(w, expert, firstRow, rows, tile, outputs);
	}
	return RunTileQ8(w, expert, firstRow, rows, tile, outputs);
}

// R rows by 64 columns, `count` terms more: every sum in the strict order, one term after the other.
template <int R>
inline void AddTerms(double* sums, const double* weights, uint64_t stride, const float* x, uint64_t count)
{
	for (uint32_t half = 0; half < TILE; half += TILE / 2)
	{
		__m512d sum[R][4];
		for (int r = 0; r < R; r++)
			for (int v = 0; v < 4; v++)
				sum[r][v] = _mm512_loadu_pd(sums + r * TILE + half + 8 * v);
		for (uint64_t j = 0; j < count; j++)
		{
			__m512d value[4];
			for (int v = 0; v < 4; v++)
				value[v] = _mm512_cvtps_pd(_mm256_loadu_ps(x + j * TILE + half + 8 * v));
			for (int r = 0; r < R; r++)
			{
				__m512d weight = _mm512_set1_pd(weights[r * stride + j]);
				for (int v = 0; v < 4; v++)
					sum[r][v] = _mm512_fmadd_pd(weight, value[v], sum[r][v]);
			}
		}
		for (int r = 0; r < R; r++)
			for (int v = 0; v < 4; v++)
				_mm512_storeu_pd(sums + r * TILE + half + 8 * v, sum[r][v]);
	}
}

// Same for weights that are real numbers, or decoded to them: a float times a float is exact in a
// double, so the fused step rounds once, as the product and the sum of SumProducts do.
inline void RunTileReal(Storage storage, const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const ColumnTile& tile, float* const* outputs, bool half)
{
	const uint64_t PART = 128;
	const int R = 5;
	std::vector<float> row(w.cols);
	std::vector<double> weights(w.cols * R), sums(TILE * R);
	const float* x = (const float*)tile.x.data();
	for (uint64_t first = 0; first < rows; first += R)
	{
		uint64_t now = std::min<uint64_t>(R, rows - first);
		for (uint64_t r = 0; r < now; r++)
		{
			DecodeRow(w.type, GetWeightRow(w, expert, firstRow + first + r), w.cols, row.data());
			if (half && storage == STORAGE_DECODE)
				RoundHalfList(row);
			for (uint64_t j = 0; j < w.cols; j++)
				weights[r * w.cols + j] = row[j];
		}
		std::fill(sums.begin(), sums.end(), 0.0);
		for (uint64_t j = 0; j < w.cols; j += PART)
		{
			uint64_t count = std::min(PART, w.cols - j);
			if (now == R)
				AddTerms<R>(sums.data(), weights.data() + j, w.cols, x + j * TILE, count);
			else
				for (uint64_t r = 0; r < now; r++)
					AddTerms<1>(sums.data() + r * TILE, weights.data() + r * w.cols + j, w.cols, x + j * TILE, count);
		}
		for (uint64_t r = 0; r < now; r++)
			for (uint32_t k = 0; k < tile.count; k++)
				outputs[k][firstRow + first + r] = (float)sums[r * TILE + k];
	}
}

// All the products of the list at once: the rows of all of them are shared out among the threads.
inline void RunProducts(Storage storage, const std::vector<Product>& list)
{
	struct Task
	{
		uint32_t product;
		uint32_t rows;
		uint64_t firstRow;
		int32_t tile;         // -1: the columns of `few`.
		uint32_t firstOutput; // Of the tile.
	};
	const uint64_t TASK_BYTES = 96 << 10;
	std::vector<Task> tasks;
	std::vector<ColumnTile> tiles;
	std::vector<Product> few(list.size()); // The columns left out of the tiles.
	std::vector<std::vector<float*>> outputs(list.size());
	uint64_t work = 0;
	size_t shared = 0; // First tile of the last product that made its own.
	const Product* maker = nullptr;
	bool makerDigits = false;
	for (size_t i = 0; i < list.size(); i++)
	{
		const Product& product = list[i];
		const WeightView& w = *product.weight;
		bool digits = storage == STORAGE_DECODE && TakesDigits(w.type);
		work += w.rows * w.cols * product.columns.size();
		few[i] = product;
		if (product.columns.size() >= TILE_FROM && w.cols % 32 == 0)
		{
			few[i].columns.clear();
			few[i].outputs.clear();
			std::vector<uint32_t> columns;
			for (size_t c = 0; c < product.columns.size(); c++)
			{
				bool strict = digits && product.input->strict[product.columns[c]];
				(strict ? few[i].columns : columns).push_back(product.columns[c]);
				(strict ? few[i].outputs : outputs[i]).push_back(product.outputs[c]);
			}
			// The gate and the up of an expert take the same columns: one set of tiles for both.
			if (!maker || maker->input != product.input || makerDigits != digits || maker->columns != product.columns)
			{
				maker = &product;
				makerDigits = digits;
				shared = tiles.size();
				for (size_t c = 0; c < columns.size(); c += TILE)
				{
					ColumnTile tile;
					tile.input = product.input;
					tile.digits = digits;
					tile.count = (uint32_t)std::min<size_t>(TILE, columns.size() - c);
					std::copy_n(columns.begin() + c, tile.count, tile.columns);
					tiles.push_back(std::move(tile));
				}
			}
			uint64_t step = digits ? TILE_ROWS : 40;
			for (size_t t = 0; t * TILE < columns.size(); t++)
				for (uint64_t r = 0; r < w.rows; r += step)
					tasks.push_back({ (uint32_t)i, (uint32_t)std::min(step, w.rows - r), r, (int32_t)(shared + t), (uint32_t)(t * TILE) });
		}
		if (few[i].columns.empty())
			continue;
		uint64_t step = std::max<uint64_t>(4, TASK_BYTES / w.rowBytes);
		for (uint64_t r = 0; r < w.rows; r += step)
			tasks.push_back({ (uint32_t)i, (uint32_t)std::min(step, w.rows - r), r, -1, 0 });
	}
	#pragma omp parallel for schedule(dynamic, 1) if (tiles.size() > 1)
	for (int64_t i = 0; i < (int64_t)tiles.size(); i++)
		FillTile(tiles[i]);
	int64_t count = (int64_t)tasks.size();
	#pragma omp parallel for schedule(dynamic, 1) if (count > 1 && work > 200000)
	for (int64_t i = 0; i < count; i++)
	{
		const Task& task = tasks[i];
		const Product& product = list[task.product];
		if (task.tile < 0)
		{
			RunProductRows(storage, few[task.product], task.firstRow, task.rows);
			continue;
		}
		const ColumnTile& tile = tiles[task.tile];
		float* const* out = outputs[task.product].data() + task.firstOutput;
		uint64_t recomputed = 0;
		if (tile.digits)
			recomputed = RunTileDigits(*product.weight, product.expert, task.firstRow, task.rows, tile, out);
		else
			RunTileReal(storage, *product.weight, product.expert, task.firstRow, task.rows, tile, out, product.half);
		g_fewOutputs.fetch_add((uint64_t)task.rows * tile.count, std::memory_order_relaxed);
		g_fewRecomputed.fetch_add(recomputed, std::memory_order_relaxed);
	}
}

// (float)SumProducts, same bits.
inline float GetDot(const float* a, const float* b, uint64_t count)
{
	__m512d sum[2] = { _mm512_setzero_pd(), _mm512_setzero_pd() };
	__m512d size[2] = { _mm512_setzero_pd(), _mm512_setzero_pd() };
	uint64_t i = 0;
	for (; i + 16 <= count; i += 16)
	{
		for (int k = 0; k < 2; k++)
		{
			__m512d product = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + i + 8 * k)), _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 8 * k)));
			sum[k] = _mm512_add_pd(sum[k], product);
			size[k] = _mm512_add_pd(size[k], _mm512_abs_pd(product));
		}
	}
	double total = _mm512_reduce_add_pd(_mm512_add_pd(sum[0], sum[1]));
	double whole = _mm512_reduce_add_pd(_mm512_add_pd(size[0], size[1]));
	for (; i < count; i++)
	{
		double product = (double)a[i] * (double)b[i];
		total += product;
		whole += std::fabs(product);
	}
	float out;
	if (CheckSum(total, whole, count + 16, out))
		return out;
	return (float)SumProducts(a, b, count);
}
