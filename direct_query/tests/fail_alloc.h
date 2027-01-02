#pragma once
// For the tests, with -include: aligned_alloc that refuses on purpose. ALLOC_GOOD: requests answered first. ALLOC_BAD: requests
// refused after them; without it, all the others. The count is told at the end, in the line "alloc:".
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct AllocCount
{
	std::atomic<uint64_t> asked{ 0 }, refused{ 0 };
	~AllocCount()
	{
		printf("alloc: asked %llu, refused %llu\n", (unsigned long long)asked, (unsigned long long)refused);
	}
};
inline AllocCount g_allocCount;

inline void* AllocOrRefuse(size_t align, size_t bytes)
{
	static const uint64_t good = getenv("ALLOC_GOOD") ? strtoull(getenv("ALLOC_GOOD"), nullptr, 10) : UINT64_MAX;
	static const uint64_t bad = getenv("ALLOC_BAD") ? strtoull(getenv("ALLOC_BAD"), nullptr, 10) : UINT64_MAX;
	uint64_t at = g_allocCount.asked++;
	if (at >= good && at - good < bad)
	{
		g_allocCount.refused++;
		return nullptr;
	}
	return aligned_alloc(align, bytes);
}
#define aligned_alloc AllocOrRefuse
