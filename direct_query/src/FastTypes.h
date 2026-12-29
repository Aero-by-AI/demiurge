#pragma once
// What FastRows.h and the processor both need: the matrices, the jobs, and where each value of a row is.

#if defined(__HIP__)
#include <hip/hip_runtime.h> // Before the rest: it brings memcpy and fma of the card.
#endif

#include "DeviceRows.h"

constexpr int FAST_GROUP = 256;             // Lanes of a group.
constexpr uint32_t FAST_LIST = 16384;       // The most outputs of one launch that can be added again.
constexpr size_t FAST_SHARED = 2048;        // Bytes the lanes of a group share.
constexpr uint32_t SETTLE_GROUPS = 64;
constexpr int SETTLE_LANES = 64;
constexpr uint32_t SETTLE_TERMS = 2048;     // Products held at a time.

// cols = 32 * lanes * blocks * segments
struct FastLayout
{
	uint32_t lanes = 0, blocks = 0, segments = 0;
};

// Q8, BF16 or F32 (what is F16 or rounded to half becomes F32 when placed).
struct FastMatrix
{
	DeviceType type = DEVICE_Q8;
	uint32_t rows = 0;
	uint32_t cols = 0;
	FastLayout layout;
	const void* values = nullptr;     // [experts][rows][cols], each row in the order of PlaceTerm
	const uint16_t* scales = nullptr; // Q8: [experts][rows][cols / 32], in the order of PlaceScale
};

struct FastInput
{
	const float* reals = nullptr;
	const int8_t* digits = nullptr;
	const uint32_t* scales = nullptr; // The 16-bit scale, and above it the sum of |digits| of the block.
};

struct FastJob
{
	FastMatrix weight;
	FastInput input;
	float* out = nullptr;
	uint32_t expert = 0;
	uint32_t count = 1;       // Inputs, one after the other.
	uint32_t outStride = 0;
};

struct FastEntry
{
	const FastJob* job;
	uint32_t row, column;
};

struct FastList
{
	uint32_t count;           // Can pass FAST_LIST: then outputs were lost and the launch has to be done in the other way.
	uint32_t unused[3];
	FastEntry entries[FAST_LIST];
};

// The place of term i of a row, in values. A load has `each` of them: 16 digits, 8 BF16, 4 F32.
DEVICE_CALL uint32_t PlaceTerm(const FastLayout& layout, uint32_t each, uint32_t i)
{
	uint32_t wide = layout.lanes * layout.blocks, block = i / 32, segment = block / wide, inside = block % wide;
	uint32_t lane = inside / layout.blocks, term = inside % layout.blocks * 32 + i % 32;
	return segment * wide * 32 + term / each * layout.lanes * each + lane * each + term % each;
}

DEVICE_CALL uint32_t PlaceScale(const FastLayout& layout, uint32_t block)
{
	uint32_t wide = layout.lanes * layout.blocks, inside = block % wide;
	return block / wide * wide + inside % layout.blocks * layout.lanes + inside / layout.blocks;
}

DEVICE_CALL uint32_t GetLoadValues(DeviceType type)
{
	return type == DEVICE_Q8 ? 16 : type == DEVICE_BF16 ? 8 : 4;
}

// The BF16 of the card are 2^64 times the ones of the file: then none is below 2^-126, and all but zero open in the same way.
constexpr uint32_t SHORT_SHIFT = 64;
constexpr float SHORT_STEP = 0x1p-64f;

// One of those as a double, 2^64 times smaller again, only with whole-number steps.
DEVICE_CALL double WidenShort(uint32_t bits)
{
	uint32_t rest = bits & 0x7fff;
	uint64_t wide = (uint64_t)((bits & 0x8000) << 16 | (rest ? (rest << 13) + ((896 - SHORT_SHIFT) << 20) : 0)) << 32;
	double value;
	memcpy(&value, &wide, 8);
	return value;
}
