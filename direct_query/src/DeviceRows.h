#pragma once
// The sums of a matrix row as the graphics card does them: 32 lanes share the row, each adds its part in double, and the
// parts are added last. The same functions compile for the processor, where tests/test_device_rows.cpp runs the lanes one by one.
//
// The result has the bits of the strict order in Ops.h, by the rule of FewColumns.h: every product is exact in a double, so
// two orders of adding n of them differ by less than n * 2^-52 times the sum of their sizes. When both ends of that margin round to
// the same float, that float is the strict one; the few others are added again in the strict order.

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIP__)
#define DEVICE_CALL __host__ __device__ inline
#else
#define DEVICE_CALL inline
#endif

constexpr uint32_t DEVICE_LANES = 32;

enum DeviceType : uint32_t { DEVICE_Q8, DEVICE_BF16, DEVICE_F16, DEVICE_F32 };

// A matrix as the card keeps it. Q8: the digits of a row together, 32 for each scale, and the scales on their own.
struct DeviceMatrix
{
	DeviceType type = DEVICE_Q8;
	uint32_t rows = 0;
	uint32_t cols = 0;
	uint32_t experts = 1;
	bool half = false;               // Reals: rounded to half on the way, as the engine keeps the router.
	const void* values = nullptr;    // [experts][rows][cols]
	const uint16_t* scales = nullptr; // Q8: [experts][rows][cols / 32], 16-bit floats.
};

// One input: Q8 matrices read digits and scales, the others the reals.
struct DeviceInput
{
	const float* reals = nullptr;
	const int8_t* digits = nullptr;   // [cols]
	const uint16_t* scales = nullptr; // [cols / 32]
};

DEVICE_CALL uint32_t GetBits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, 4);
	return bits;
}

DEVICE_CALL float MakeReal(uint32_t bits)
{
	float value;
	memcpy(&value, &bits, 4);
	return value;
}

// 16-bit float -> float, exact.
DEVICE_CALL float OpenHalf(uint16_t half)
{
	uint32_t sign = (uint32_t)(half & 0x8000) << 16, rest = half & 0x7fff;
	if (rest >= 0x7c00)
		return MakeReal(sign | 0x7f800000u | (rest & 0x3ff) << 13);
	if (rest >= 0x400)
		return MakeReal(sign | ((rest << 13) + 0x38000000u));
	return MakeReal(sign | GetBits((float)rest * 0x1p-24f));
}

// float -> 16-bit float, to the nearest, ties to even.
DEVICE_CALL uint16_t CloseHalf(float value)
{
	uint32_t bits = GetBits(value), sign = bits >> 16 & 0x8000, rest = bits & 0x7fffffff;
	if (rest > 0x7f800000u)
		return (uint16_t)(sign | 0x7e00 | (rest >> 13 & 0x3ff));
	if (rest >= 0x477ff000u)
		return (uint16_t)(sign | 0x7c00);
	if (rest < 0x38800000u)
		return (uint16_t)(sign | (GetBits(MakeReal(rest) + 0.5f) - 0x3f000000u)); // The sum leaves the steps of 2^-24 in its last bits.
	uint32_t kept = (rest - 0x38000000u) >> 13, lost = rest & 0x1fff;
	return (uint16_t)(sign | (kept + (lost > 0x1000 || (lost == 0x1000 && (kept & 1)))));
}

// True: every order of adding rounds `sum` to `out`. size: the sum of |products|, or more.
DEVICE_CALL bool CheckTotal(double sum, double size, uint32_t terms, float& out)
{
	out = (float)sum;
	if (!(size > 0x1p-100)) // All zeros, or products so small that `size` lost some of them.
		return false;
	double margin = size * ((double)terms * 0x1p-52);
	if (!(margin < INFINITY) || !(sum < INFINITY && sum > -INFINITY))
		return false;
	return GetBits((float)(sum - margin)) == GetBits((float)(sum + margin));
}

struct LaneSum
{
	double sum = 0;
	float size = 0; // Of the products, a little above. Float is enough: SIZE_SLACK covers its rounding.
};

constexpr double SIZE_SLACK = 1.0009765625; // More than (1 + 2^-24)^8192.

DEVICE_CALL int32_t DotFour(uint32_t a, uint32_t b, int32_t sum)
{
#if defined(__HIP_DEVICE_COMPILE__)
	return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
#else
	for (int i = 0; i < 4; i++)
		sum += (int32_t)(int8_t)(a >> 8 * i) * (int32_t)(int8_t)(b >> 8 * i);
	return sum;
#endif
}

// One block of 32 for one lane. The two scales have 11 bits each and the dot 20: the first product is exact in a float.
// tight: the true size of the block instead of the most it can be, for the outputs that need it.
DEVICE_CALL void AddBlockQ8(LaneSum& lane, const uint32_t* weights, uint16_t weightScale, const uint32_t* digits, uint16_t inputScale, bool tight)
{
	int32_t dot = 0;
	for (int i = 0; i < 8; i++)
		dot = DotFour(weights[i], digits[i], dot);
	float scale = OpenHalf(weightScale) * OpenHalf(inputScale);
	lane.sum = fma((double)dot, (double)scale, lane.sum);
	int32_t most = 1 << 19; // 32 * 128 * 127 is less.
	if (tight)
	{
		most = 0;
		for (int i = 0; i < 32; i++)
		{
			int32_t product = (int32_t)(int8_t)(weights[i / 4] >> 8 * (i % 4)) * (int32_t)(int8_t)(digits[i / 4] >> 8 * (i % 4));
			most += product < 0 ? -product : product;
		}
	}
	lane.size += fabsf(scale) * (float)most;
}

DEVICE_CALL float OpenReal(const DeviceMatrix& w, const void* row, uint32_t at)
{
	float value = w.type == DEVICE_BF16 ? MakeReal((uint32_t)((const uint16_t*)row)[at] << 16) : w.type == DEVICE_F16 ? OpenHalf(((const uint16_t*)row)[at]) : ((const float*)row)[at];
	return w.half ? OpenHalf(CloseHalf(value)) : value;
}

DEVICE_CALL void AddReal(LaneSum& lane, float weight, float x)
{
	lane.sum = fma((double)weight, (double)x, lane.sum);
	lane.size += fabsf(weight * x);
}

DEVICE_CALL const void* GetDeviceRow(const DeviceMatrix& w, uint32_t expert, uint32_t row)
{
	uint32_t bytes = w.type == DEVICE_Q8 ? 1 : w.type == DEVICE_F32 ? 4 : 2;
	return (const uint8_t*)w.values + ((size_t)expert * w.rows + row) * w.cols * bytes;
}

// The part of lane `lane` in one output: blocks, or runs of 8 reals, dealt in turns.
DEVICE_CALL LaneSum SumLane(const DeviceMatrix& w, uint32_t expert, uint32_t row, const DeviceInput& x, uint32_t lane, uint32_t lanes, bool tight)
{
	LaneSum part;
	const void* values = GetDeviceRow(w, expert, row);
	if (w.type == DEVICE_Q8)
	{
		uint32_t blocks = w.cols / 32;
		const uint16_t* scales = w.scales + ((size_t)expert * w.rows + row) * blocks;
		for (uint32_t b = lane; b < blocks; b += lanes)
			AddBlockQ8(part, (const uint32_t*)values + 8 * b, scales[b], (const uint32_t*)x.digits + 8 * b, x.scales[b], tight);
		return part;
	}
	for (uint32_t run = lane * 8; run < w.cols; run += lanes * 8)
		for (uint32_t i = run; i < run + 8 && i < w.cols; i++)
			AddReal(part, OpenReal(w, values, i), x.reals[i]);
	return part;
}

// The strict order: one term after the other.
DEVICE_CALL float SumStrict(const DeviceMatrix& w, uint32_t expert, uint32_t row, const DeviceInput& x)
{
	double sum = 0;
	const void* values = GetDeviceRow(w, expert, row);
	if (w.type != DEVICE_Q8)
	{
		for (uint32_t i = 0; i < w.cols; i++)
			sum = fma((double)OpenReal(w, values, i), (double)x.reals[i], sum);
		return (float)sum;
	}
	uint32_t blocks = w.cols / 32;
	const uint16_t* scales = w.scales + ((size_t)expert * w.rows + row) * blocks;
	for (uint32_t b = 0; b < blocks; b++)
	{
		double scale = (double)OpenHalf(scales[b]) * (double)OpenHalf(x.scales[b]);
		for (uint32_t i = b * 32; i < b * 32 + 32; i++)
			sum = fma((double)((int32_t)((const int8_t*)values)[i] * (int32_t)x.digits[i]), scale, sum);
	}
	return (float)sum;
}

DEVICE_CALL uint32_t GetTerms(const DeviceMatrix& w)
{
	return w.type == DEVICE_Q8 ? w.cols : w.cols + 16;
}

// The Q8 rounding of 32 values: digits and a scale. False: the values left the usual range.
DEVICE_CALL bool CloseBlock(const float* x, int8_t* digits, uint16_t& stored)
{
	float peak = 0;
	bool bad = false;
	for (int i = 0; i < 32; i++)
	{
		float size = fabsf(x[i]);
		bad = bad || !(size < INFINITY);
		peak = size > peak ? size : peak;
	}
	float scale = peak / 127.0f;
	stored = CloseHalf(scale);
	if (bad || (stored & 0x7fff) >= 0x7c00 || (scale == 0 && peak != 0))
		return false;
	for (int i = 0; i < 32; i++)
	{
		if ((stored & 0x7fff) == 0)
		{
			digits[i] = 0;
			continue;
		}
		float value = x[i] / scale;
		digits[i] = (int8_t)(int32_t)(value + (value < 0 ? -0x1.fffffep-2f : 0x1.fffffep-2f)); // Halves go away from zero.
	}
	return true;
}
