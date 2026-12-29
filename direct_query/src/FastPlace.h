#pragma once
// Puts a matrix in the order FastRows.h reads. Runs on the processor, once, when the weights go to the card.

#include <vector>

#include "FastTypes.h"

// The usual cut of a row of `cols` terms. lanes 0: none, use DeviceKernels.h.
inline FastLayout ChooseLayout(uint32_t cols)
{
	switch (cols)
	{
	case 256: return { 8, 1, 1 };
	case 512: return { 16, 1, 1 };
	case 1024: return { 16, 2, 1 };
	case 2048: return { 16, 4, 1 };
	case 4096: return { 32, 4, 1 };
	case 8192: return { 32, 2, 4 };
	}
	return {};
}

// F16, and what is rounded to half, become F32. So does a BF16 matrix with a value of 2^63 or more, that can not grow by 2^64.
inline DeviceType GetPlacedType(const DeviceMatrix& from)
{
	if (from.type == DEVICE_Q8)
		return DEVICE_Q8;
	if (from.type != DEVICE_BF16 || from.half)
		return DEVICE_F32;
	const uint16_t* values = (const uint16_t*)from.values;
	size_t count = (size_t)from.experts * from.rows * from.cols;
	bool usual = true;
	for (size_t i = 0; i < count; i++)
		usual &= (values[i] & 0x7fff) < (255 - SHORT_SHIFT) << 7;
	return usual ? DEVICE_BF16 : DEVICE_F32;
}

// values and scales: filled here, and `placed` points at them.
inline void PlaceMatrix(const DeviceMatrix& from, const FastLayout& layout, FastMatrix& placed, std::vector<uint8_t>& values, std::vector<uint16_t>& scales)
{
	placed.type = GetPlacedType(from);
	placed.rows = from.rows;
	placed.cols = from.cols;
	placed.layout = layout;
	uint32_t each = GetLoadValues(placed.type), bytes = 16 / each, blocks = from.cols / 32;
	int64_t rows = (int64_t)from.experts * from.rows;
	values.resize((size_t)rows * from.cols * bytes);
	scales.resize(placed.type == DEVICE_Q8 ? (size_t)rows * blocks : 0);
	std::vector<uint32_t> places(from.cols);
	for (uint32_t i = 0; i < from.cols; i++)
		places[i] = PlaceTerm(layout, each, i);
#pragma omp parallel for
	for (int64_t r = 0; r < rows; r++)
	{
		uint8_t* to = values.data() + (size_t)r * from.cols * bytes;
		const void* row = GetDeviceRow(from, 0, (uint32_t)r);
		for (uint32_t i = 0; i < from.cols; i++)
			if (placed.type == DEVICE_Q8)
				to[places[i]] = ((const uint8_t*)row)[i];
			else if (placed.type == DEVICE_BF16)
				((uint16_t*)to)[places[i]] = (uint16_t)(GetBits(MakeReal((uint32_t)((const uint16_t*)row)[i] << 16) * 0x1p64f) >> 16);
			else
				((float*)to)[places[i]] = OpenReal(from, row, i);
		if (placed.type == DEVICE_Q8)
			for (uint32_t b = 0; b < blocks; b++)
				scales[(size_t)r * blocks + PlaceScale(layout, b)] = from.scales[(size_t)r * blocks + b];
	}
	placed.values = values.data();
	placed.scales = scales.data();
}
