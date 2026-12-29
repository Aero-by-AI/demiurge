#pragma once
// How much of each routed expert its tokens really need. Only counts: the result is not touched.
//
// The input of `down` is rounded to 8 bits in blocks of 32 neurons, so a neuron below 1/254 of
// the largest of its block is an exact zero. |silu(gate)| * |up row| * |input| says so before the
// up row is read. Two reads: the likely largest of each block, then every row not proved zero.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

#include "ModelBind.h"
#include "Ops.h"

enum SliceRule
{
	SLICE_NONZERO, // Digit not zero. Known only after the whole product: the floor of any proof.
	SLICE_NORM,    // Not proved zero with one norm per up row.
	SLICE_NORMS,   // Not proved zero with one norm per 32 weights of the up row.
	SLICE_RULES
};

struct SliceTotals
{
	uint64_t experts = 0, tokens = 0; // Tokens: one per expert a token uses.
	uint64_t alone[SLICE_RULES] = {};  // Neurons, token by token.
	uint64_t joined[SLICE_RULES] = {}; // Neurons any token of the expert needs.
	double apart[SLICE_RULES] = {};    // The same, if each token picked its neurons by chance.
	uint64_t pages[SLICE_RULES] = {};  // Pages of the up tensor as it is in the file.
	uint64_t runs[SLICE_RULES] = {};   // Groups of neighbor neurons in `joined`.
	uint64_t wrong[SLICE_RULES] = {};  // Left out and not zero: must stay 0.
};

inline SliceTotals g_slices[3]; // One token at a time, 2 to 63, 64 or more.

inline void AddSlices(SliceTotals& to, const SliceTotals& from)
{
	to.experts += from.experts;
	to.tokens += from.tokens;
	for (int r = 0; r < SLICE_RULES; r++)
	{
		to.alone[r] += from.alone[r];
		to.joined[r] += from.joined[r];
		to.apart[r] += from.apart[r];
		to.pages[r] += from.pages[r];
		to.runs[r] += from.runs[r];
		to.wrong[r] += from.wrong[r];
	}
}

// up: the weights, `at` where the expert is in them, `expert` its number in the file.
// gate and value: [slot][neurons], the two products. input: [token][hidden].
inline SliceTotals CountExpert(const WeightView& up, uint32_t at, uint32_t expert, const std::vector<uint32_t>& slots, uint32_t used, const float* input, const float* gate, const float* value)
{
	uint64_t rows = up.rows, cols = up.cols, blocks = cols / 32;
	std::vector<float> row(cols), norms(rows * blocks), whole(rows), rounded, product(rows), digits;
	for (uint64_t r = 0; r < rows; r++)
	{
		DecodeRow(up.type, GetWeightRow(up, at, r), cols, row.data());
		double all = 0;
		for (uint64_t b = 0; b < blocks; b++)
		{
			double sum = 0;
			for (int i = 0; i < 32; i++)
				sum += (double)row[b * 32 + i] * row[b * 32 + i];
			norms[r * blocks + b] = (float)std::sqrt(sum);
			all += sum;
		}
		whole[r] = (float)std::sqrt(all);
	}
	SliceTotals total;
	total.experts = 1;
	total.tokens = slots.size();
	std::vector<uint8_t> joined[SLICE_RULES], need[SLICE_RULES];
	double none[SLICE_RULES];
	for (int r = 0; r < SLICE_RULES; r++)
	{
		joined[r].assign(rows, 0);
		none[r] = 1;
	}
	std::vector<float> inputNorms(blocks), limit(rows);
	for (uint32_t slot : slots)
	{
		QuantizeInput(input + (size_t)(slot / used) * cols, cols, rounded);
		double all = 0;
		for (uint64_t b = 0; b < blocks; b++)
		{
			double sum = 0;
			for (int i = 0; i < 32; i++)
				sum += (double)rounded[b * 32 + i] * rounded[b * 32 + i];
			inputNorms[b] = (float)std::sqrt(sum);
			all += sum;
		}
		float inputNorm = (float)std::sqrt(all);
		const float* g = gate + (size_t)slot * rows;
		const float* v = value + (size_t)slot * rows;
		for (uint64_t r = 0; r < rows; r++)
			product[r] = GetSilu(g[r]) * v[r];
		QuantizeInput(product.data(), rows, digits);
		for (int rule = 0; rule < SLICE_RULES; rule++)
		{
			need[rule].assign(rows, 0);
			for (uint64_t r = 0; r < rows; r++)
			{
				float size = whole[r] * inputNorm;
				if (rule == SLICE_NORMS)
				{
					size = 0;
					for (uint64_t b = 0; b < blocks; b++)
						size += norms[r * blocks + b] * inputNorms[b];
				}
				limit[r] = std::fabs(GetSilu(g[r])) * size * 1.0001f;
			}
			for (uint64_t base = 0; base < rows; base += 32)
			{
				uint64_t first = std::max_element(limit.begin() + base, limit.begin() + base + 32) - limit.begin();
				float largest = std::fabs(product[first]) * 0.9999f;
				for (uint64_t r = base; r < base + 32; r++)
				{
					need[rule][r] = rule == SLICE_NONZERO ? digits[r] != 0 : r == first || limit[r] * 254 >= largest;
					total.wrong[rule] += !need[rule][r] && digits[r] != 0;
				}
			}
			uint64_t count = 0;
			for (uint64_t r = 0; r < rows; r++)
			{
				count += need[rule][r];
				joined[rule][r] |= need[rule][r];
			}
			total.alone[rule] += count;
			none[rule] *= 1 - (double)count / rows;
		}
	}
	for (int rule = 0; rule < SLICE_RULES; rule++)
	{
		std::set<uint64_t> pages;
		for (uint64_t r = 0; r < rows; r++)
		{
			if (!joined[rule][r])
				continue;
			total.joined[rule]++;
			total.runs[rule] += r == 0 || !joined[rule][r - 1];
			uint64_t begin = up.fileOffset + (expert * rows + r) * up.rowBytes;
			for (uint64_t page = begin / 4096; page <= (begin + up.rowBytes - 1) / 4096; page++)
				pages.insert(page);
		}
		total.pages[rule] = pages.size();
		total.apart[rule] = rows * (1 - none[rule]);
	}
	return total;
}

inline void PrintSlices()
{
	static const char* names[3] = { "one", "short", "long" };
	static const char* rules[SLICE_RULES] = { "nonzero", "norm", "norms" };
	for (int k = 0; k < 3; k++)
	{
		const SliceTotals& t = g_slices[k];
		if (t.experts == 0)
			continue;
		for (int r = 0; r < SLICE_RULES; r++)
			printf("{\"event\":\"slices\",\"block\":\"%s\",\"rule\":\"%s\",\"experts\":%llu,\"tokens_each\":%.2f,\"alone\":%.5f,\"joined\":%.5f,\"by_chance\":%.5f,\"up_pages\":%.1f,\"runs\":%.1f,\"wrong\":%llu}\n", names[k], rules[r], (unsigned long long)t.experts, (double)t.tokens / t.experts, t.alone[r] / 512.0 / t.tokens, t.joined[r] / 512.0 / t.experts, t.apart[r] / 512.0 / t.experts, (double)t.pages[r] / t.experts, (double)t.runs[r] / t.experts, (unsigned long long)t.wrong[r]);
	}
	fflush(stdout);
}
