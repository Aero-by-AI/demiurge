#pragma once
// The best word among the whole vocabulary without reading the whole output matrix, for the
// guesser. Every row is turned by the same random rotation and kept in 2 bits per weight:
// 4 times fewer bytes. After the turn no direction is special, so the error of a score is
// noise of a known size, |x| * noise(row), in any language. The rows that look best are then
// read whole and scored again. A guess may still miss; the main model checks it.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <immintrin.h>

#include "FewColumns.h"

constexpr uint32_t SMALL_AGAIN = 256; // Rows scored again: 16 had the best word in every text measured.

struct SmallOutput
{
	WeightView whole;
	uint32_t rows = 0;
	uint32_t width = 0;               // A power of two, at least the columns, a multiple of 256.
	std::vector<float> signs[2];      // [width] random -1 or 1.
	std::vector<uint8_t> codes;       // [rows][width / 4]: bits 2j of byte i of a 64-byte group hold the weight 64 j + i.
	std::vector<float> scale;         // [rows], undoes the rounding without bias.
	std::vector<float> noise;         // [rows], spread of the error for |x| = 1.
};

// Signs, then a Hadamard transform, twice: a rotation that costs width * log(width).
inline void RotateReals(const SmallOutput& s, float* x)
{
	float down = 1 / std::sqrt((float)s.width);
	for (const std::vector<float>& signs : s.signs)
	{
		for (uint32_t i = 0; i < s.width; i++)
			x[i] *= signs[i] * down;
		for (uint32_t half = 1; half < s.width; half *= 2)
			for (uint32_t at = 0; at < s.width; at += 2 * half)
				#pragma omp simd
				for (uint32_t i = at; i < at + half; i++)
				{
					float a = x[i], b = x[i + half];
					x[i] = a + b;
					x[i + half] = a - b;
				}
	}
}

inline void BuildSmallOutput(SmallOutput& s, const WeightView& whole)
{
	s.whole = whole;
	s.rows = (uint32_t)whole.rows;
	s.width = 256;
	while (s.width < whole.cols)
		s.width *= 2;
	std::mt19937 random(7);
	for (std::vector<float>& signs : s.signs)
	{
		signs.resize(s.width);
		for (float& sign : signs)
			sign = random() & 1 ? 1.0f : -1.0f;
	}
	s.codes.assign((size_t)s.rows * s.width / 4, 0);
	s.scale.resize(s.rows);
	s.noise.resize(s.rows);
	#pragma omp parallel
	{
		std::vector<float> x(s.width);
		#pragma omp for schedule(static)
		for (int64_t r = 0; r < (int64_t)s.rows; r++)
		{
			std::fill(x.begin(), x.end(), 0.0f);
			DecodeRow(whole.type, GetWeightRow(whole, 0, (uint64_t)r), whole.cols, x.data());
			RotateReals(s, x.data());
			double size = 0;
			for (float value : x)
				size += (double)value * value;
			float step = (float)std::sqrt(size / s.width); // Levels -1.5, -0.5, 0.5 and 1.5 spreads: near the best for a normal curve.
			float up = step > 0 ? 1 / step : 0;
			double both = 0, rounded = 0;
			uint8_t* codes = s.codes.data() + (size_t)r * s.width / 4;
			for (uint32_t i = 0; i < s.width; i++)
			{
				int code = std::clamp((int)std::floor(x[i] * up) + 2, 0, 3), value = 2 * code - 3;
				both += (double)x[i] * value;
				rounded += value * value;
				codes[i / 256 * 64 + i % 64] |= (uint8_t)(code << (2 * (i / 64 % 4)));
			}
			double scale = both > 0 ? size / both : 0;
			s.scale[r] = (float)scale;
			s.noise[r] = (float)std::sqrt(std::max(0.0, scale * scale * rounded - size) / s.width);
		}
	}
}

// Sum of code * x over a row.
inline int32_t SumCodes(const uint8_t* codes, const int8_t* x, uint32_t width)
{
	int32_t total = 0;
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(DQ_WIDE_PAIRS)
	__m512i sum = _mm512_setzero_si512(), low = _mm512_set1_epi8(3);
	for (uint32_t i = 0; i < width; i += 256, codes += 64)
	{
		__m512i all = _mm512_loadu_si512(codes);
		sum = _mm512_dpbusd_epi32(sum, _mm512_and_si512(all, low), _mm512_loadu_si512(x + i));
		sum = _mm512_dpbusd_epi32(sum, _mm512_and_si512(_mm512_srli_epi16(all, 2), low), _mm512_loadu_si512(x + i + 64));
		sum = _mm512_dpbusd_epi32(sum, _mm512_and_si512(_mm512_srli_epi16(all, 4), low), _mm512_loadu_si512(x + i + 128));
		sum = _mm512_dpbusd_epi32(sum, _mm512_and_si512(_mm512_srli_epi16(all, 6), low), _mm512_loadu_si512(x + i + 192));
	}
	total = _mm512_reduce_add_epi32(sum);
#else
	for (uint32_t i = 0; i < width; i++)
		total += ((codes[i / 256 * 64 + i % 64] >> (2 * (i / 64 % 4))) & 3) * x[i];
#endif
	return total;
}

// The best row for the vector x and the chance the whole vocabulary gives it, and to the row after it.
inline void FindBestRow(const SmallOutput& s, const float* x, int32_t& best, float& chance, float& runnerUp)
{
	std::vector<float> turned(s.width, 0.0f), scores(s.rows);
	std::copy_n(x, s.whole.cols, turned.begin());
	float size = 0, most = 0;
	for (uint64_t i = 0; i < s.whole.cols; i++)
		size += x[i] * x[i];
	size = std::sqrt(size);
	RotateReals(s, turned.data());
	for (float value : turned)
		most = std::max(most, std::fabs(value));
	float step = most > 0 ? most / 127 : 1;
	std::vector<int8_t> small(s.width);
	int32_t sum = 0;
	for (uint32_t i = 0; i < s.width; i++)
		sum += small[i] = (int8_t)std::lround(turned[i] / step);
	float high = -INFINITY;
	#pragma omp parallel for schedule(static) reduction(max : high)
	for (int64_t r = 0; r < (int64_t)s.rows; r++)
	{
		scores[r] = (float)(2 * SumCodes(s.codes.data() + (size_t)r * s.width / 4, small.data(), s.width) - 3 * sum) * s.scale[r] * step;
		high = std::max(high, scores[r]);
	}

	// Rows within 12 spreads of the highest, at most SMALL_AGAIN of them, are scored again; the others
	// only weigh in the chance. Their noise makes exp(score) too large by exp(spread^2 / 2) on average.
	std::vector<uint32_t> order;
	double others = 0;
	#pragma omp parallel
	{
		std::vector<uint32_t> near;
		double part = 0;
		#pragma omp for schedule(static) nowait
		for (int64_t r = 0; r < (int64_t)s.rows; r++)
		{
			float spread = size * s.noise[r], gap = scores[r] - high;
			if (gap > -12 * spread)
				near.push_back((uint32_t)r);
			else if (gap > -20)
				part += std::exp(gap - spread * spread / 2);
		}
		#pragma omp critical
		{
			order.insert(order.end(), near.begin(), near.end());
			others += part;
		}
	}
	uint32_t again = std::min(SMALL_AGAIN, (uint32_t)order.size());
	auto better = [&](uint32_t a, uint32_t b) { return scores[a] != scores[b] ? scores[a] > scores[b] : a < b; };
	if (again < order.size())
		std::nth_element(order.begin(), order.begin() + again, order.end(), better);
	for (size_t i = again; i < order.size(); i++)
	{
		float spread = size * s.noise[order[i]];
		others += std::exp(scores[order[i]] - high - spread * spread / 2);
	}
	std::vector<float> row(s.whole.cols);
	std::vector<float> exact(again);
	best = 0;
	float top = -INFINITY;
	for (uint32_t i = 0; i < again; i++)
	{
		DecodeRow(s.whole.type, GetWeightRow(s.whole, 0, order[i]), s.whole.cols, row.data());
		float score = 0;
		#pragma omp simd reduction(+ : score)
		for (uint64_t k = 0; k < s.whole.cols; k++)
			score += row[k] * x[k];
		exact[i] = score;
		if (score > top || (score == top && (int32_t)order[i] < best))
		{
			top = score;
			best = (int32_t)order[i];
		}
	}
	double total = others * std::exp((double)high - top);
	for (float score : exact)
		total += std::exp((double)score - top);
	chance = (float)(1 / total);
	float next = -INFINITY;
	for (uint32_t i = 0; i < again; i++)
		if ((int32_t)order[i] != best)
			next = std::max(next, exact[i]);
	runnerUp = (float)(std::exp((double)next - top) / total);
}
