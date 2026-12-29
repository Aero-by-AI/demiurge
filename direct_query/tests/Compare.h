#pragma once
// Bit comparison shared by the test programs. No tolerance anywhere.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct CompareCount
{
	uint64_t compared = 0;
	uint64_t different = 0;
	std::string first; // Where the first difference is.
};

inline uint32_t GetBits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, 4);
	return bits;
}

inline void CompareFloats(CompareCount& count, const std::string& where, const float* expected, size_t expectedSize, const float* got, size_t gotSize)
{
	size_t size = expectedSize < gotSize ? expectedSize : gotSize;
	size_t most = expectedSize > gotSize ? expectedSize : gotSize;
	count.compared += most;
	count.different += most - size;
	if (most != size && count.first.empty())
		count.first = where + ": size " + std::to_string(expectedSize) + " x " + std::to_string(gotSize);
	for (size_t i = 0; i < size; i++)
	{
		if (GetBits(expected[i]) == GetBits(got[i]))
			continue;
		count.different++;
		if (count.first.empty())
			count.first = where + "[" + std::to_string(i) + "]: " + std::to_string(expected[i]) + " x " + std::to_string(got[i]);
	}
}
