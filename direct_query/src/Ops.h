#pragma once
// Scalar operators. The order of every sum, the float/double accumulators and
// the places where a value is rounded to half are part of the result.

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "ModelBind.h"

// The fast matrix products are optional: build with -DDQ_FAST_MATVEC (needs
// C++20 and -fopenmp; AVX-512 VNNI or AVX2 picks the kernel). Off, or with the
// switch below false, every product goes through the scalar code in this file.
#ifdef DQ_FAST_MATVEC
#include "../../direct_query_fast/FastMatVec.h"
#endif

inline bool g_fastMatVec = false;       // Switch, read by RunMatVec.
inline uint64_t g_fastCalls = 0;        // Products that took the fast path.
inline uint64_t g_fastRecomputed = 0;   // Outputs the equality check sent back to the exact order.

enum Storage
{
	STORAGE_FLOAT32, // Plain formulas.
	STORAGE_DECODE   // As the engine stores things while decoding: Q8 inputs, half KV and router.
};

// F16C, nearest even. MSVC lacks the scalar names, so the vector ones are used.
inline float RoundHalf(float value)
{
	return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT)));
}

inline void RoundHalfList(std::vector<float>& values)
{
	for (float& value : values)
		value = RoundHalf(value);
}

// Blocks of 32: the rounding divides by the full scale, the value multiplies the half one.
inline void QuantizeInput(const float* x, uint64_t count, std::vector<float>& out)
{
	out.assign(count, 0.0f);
	for (uint64_t base = 0; base < count; base += 32)
	{
		float peak = 0;
		for (uint64_t i = base; i < base + 32; i++)
		{
			float size = std::fabs(x[i]);
			if (peak < size)
				peak = size;
		}
		if (peak == 0)
			continue;
		float scale = peak / 127.0f;
		float stored = RoundHalf(scale);
		for (uint64_t i = base; i < base + 32; i++)
			out[i] = stored * std::round(x[i] / scale);
	}
}

inline double SumProducts(const float* a, const float* b, uint64_t count)
{
	double sum = 0;
	for (uint64_t i = 0; i < count; i++)
		sum += (double)a[i] * (double)b[i];
	return sum;
}

// The strict order for weights in blocks of 256 and an input already rounded: each block of 32 gives the sum of code * input
// times its scale, then less the sum of the input times its low. Both are exact in a double; the additions go block by block.
inline double SumKRow(uint32_t type, const uint8_t* row, const float* x, uint64_t cols)
{
	double sum = 0;
	KBlock block;
	uint64_t bytes = GetRowBytes(type, K_BLOCK);
	for (uint64_t base = 0; base < cols; base += K_BLOCK, row += bytes)
	{
		OpenKBlock(type, row, block);
		double d = DecodeHalf(block.d), dmin = DecodeHalf(block.dmin);
		for (uint32_t b = 0; b < 8; b++)
		{
			double products = 0, inputs = 0;
			for (uint32_t i = b * 32; i < b * 32 + 32; i++)
			{
				products += (double)(type == TYPE_Q6_K ? block.scales[i / 16] * block.codes[i] : block.codes[i]) * (double)x[base + i];
				inputs += (double)x[base + i];
			}
			if (type == TYPE_Q6_K)
			{
				sum += d * products;
				continue;
			}
			sum += d * (double)block.scales[b] * products;
			sum -= dmin * (double)block.lows[b] * inputs;
		}
	}
	return sum;
}

// y[row] = W[expert][row] . x. halfWeights: the router, which the engine uploads as half.
#ifdef DQ_FAST_MATVEC
// The library follows the decode storage only: Q8_0 weights take a quantized
// input, the other types take the input as it is. One column per call.
inline bool RunFastMatVec(const WeightView& w, uint64_t expert, const float* x, float* y, bool halfWeights)
{
	fast::Tensor tensor;
	tensor.data = w.data;
	tensor.cols = w.cols;
	tensor.rows = w.rows;
	tensor.experts = w.experts;
	switch (w.type)
	{
	case TYPE_Q8_0:
		if (w.cols % 32 != 0)
			return false;
		tensor.type = fast::Type::Q8_0;
		break;
	case TYPE_BF16: tensor.type = fast::Type::BF16; break;
	case TYPE_F16: tensor.type = fast::Type::F16; break;
	case TYPE_F32: tensor.type = fast::Type::F32; break;
	default: return false;
	}
	if (w.rowBytes != fast::GetStride(tensor))
		return false;
	g_fastRecomputed += fast::RunMatVec(tensor, expert, std::span<const float>(x, w.cols), std::span<float>(y, w.rows), fast::Mode::Auto, halfWeights);
	g_fastCalls++;
	return true;
}
#endif

inline void RunMatVec(Storage storage, const WeightView& w, uint64_t expert, const float* x, float* y, bool halfWeights = false)
{
#ifdef DQ_FAST_MATVEC
	if (g_fastMatVec && storage == STORAGE_DECODE && RunFastMatVec(w, expert, x, y, halfWeights))
		return;
#endif
	std::vector<float> quantized;
	std::vector<float> row(w.cols);
	if (storage == STORAGE_DECODE && TakesDigits(w.type))
	{
		QuantizeInput(x, w.cols, quantized);
		x = quantized.data();
	}
	for (uint64_t r = 0; r < w.rows; r++)
	{
		if (storage == STORAGE_DECODE && IsKType(w.type))
		{
			y[r] = (float)SumKRow(w.type, GetWeightRow(w, expert, r), x, w.cols);
			continue;
		}
		DecodeRow(w.type, GetWeightRow(w, expert, r), w.cols, row.data());
		if (storage == STORAGE_DECODE && halfWeights)
			RoundHalfList(row);
		y[r] = (float)SumProducts(row.data(), x, w.cols);
	}
}

inline void ScaleRmsNorm(float* x, uint64_t count, const float* gamma, float eps)
{
	float mean = (float)(SumProducts(x, x, count) / (double)count);
	float scale = 1.0f / std::sqrt(mean + eps);
	for (uint64_t i = 0; i < count; i++)
		x[i] = x[i] * scale * gamma[i];
}

inline void ScaleL2Norm(float* x, uint64_t count, float eps)
{
	float scale = 1.0f / std::sqrt((float)SumProducts(x, x, count) + eps);
	for (uint64_t i = 0; i < count; i++)
		x[i] *= scale;
}

inline float GetSigmoid(float x)
{
	return 1.0f / (1.0f + std::exp(-x));
}

inline float GetSilu(float x)
{
	return x * GetSigmoid(x);
}

inline float GetSoftplus(float x)
{
	return x > 20.0f ? x : std::log1p(std::exp(x));
}

struct YarnRope
{
	bool enabled = false;
	float low = 0;
	float high = 0;
	float inverseFactor = 1;
	float magnitude = 1;
};

// YaRN of Hugging Face: pairs below `low` keep their frequency, from `high` on
// it is divided by the factor, a straight ramp in between.
inline YarnRope MakeYarn(const RopeScale& scale, uint32_t rotaryDim, float theta)
{
	YarnRope yarn;
	if (scale.factor == 1.0f)
		return yarn;
	const double pi = 3.141592653589793238462643383279502884;
	auto findPair = [&](double rotations)
	{
		return (double)rotaryDim * std::log((double)scale.originalContext / (rotations * 2.0 * pi)) / (2.0 * std::log((double)theta));
	};
	double low = std::max(std::floor(findPair(scale.betaFast)), 0.0);
	double high = std::min(std::ceil(findPair(scale.betaSlow)), (double)(rotaryDim - 1));
	if (high < low)
		low = high = (double)rotaryDim; // No pair is scaled.
	yarn.enabled = true;
	yarn.low = (float)low;
	yarn.high = (float)high;
	yarn.inverseFactor = 1.0f / scale.factor;
	yarn.magnitude = (float)(0.1 * std::log((double)scale.factor) + 1.0);
	return yarn;
}

inline float GetYarnMultiplier(const YarnRope& yarn, uint32_t pair)
{
	float width = yarn.high - yarn.low;
	float ramp = ((float)pair - yarn.low) / (width > 0.001f ? width : 0.001f);
	if (ramp < 0.0f)
		ramp = 0.0f;
	else if (ramp > 1.0f)
		ramp = 1.0f;
	return 1.0f - ramp * (1.0f - yarn.inverseFactor);
}

// Turns (i, i + rotaryDim/2) of the first rotaryDim items of every head.
inline void RotateHeads(float* x, uint32_t heads, uint32_t headDim, uint32_t rotaryDim, uint32_t position, float theta, const YarnRope& yarn)
{
	uint32_t pairs = rotaryDim / 2;
	for (uint32_t i = 0; i < pairs; i++)
	{
		float frequency = std::pow(theta, -2.0f * (float)i / (float)rotaryDim);
		if (yarn.enabled)
			frequency *= GetYarnMultiplier(yarn, i);
		float angle = (float)position * frequency;
		float cosine = std::cos(angle);
		float sine = std::sin(angle);
		if (yarn.enabled)
		{
			cosine *= yarn.magnitude;
			sine *= yarn.magnitude;
		}
		for (uint32_t h = 0; h < heads; h++)
		{
			float* head = x + (size_t)h * headDim;
			float a = head[i];
			float b = head[i + pairs];
			head[i] = a * cosine - b * sine;
			head[i + pairs] = a * sine + b * cosine;
		}
	}
}
