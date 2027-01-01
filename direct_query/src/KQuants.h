#pragma once
// The three formats of blocks of 256 weights that the experts of the 4-bit files use, one weight at a time.
//   Q4_K, Q5_K: weight = d * scale * code - dmin * low, one scale and one low (6 bits) for each 32 weights.
//   Q6_K:       weight = d * scale * (code - 32), one signed scale (8 bits) for each 16.
// Bytes of a block. Q4_K: d, dmin, 12 of scales and lows, 128 of codes. Q5_K: d, dmin, 12, 32 of fifth bits, 128.
// Q6_K: 128 of low codes, 64 of high ones, 16 scales, d. The names come from ggml, whose files these are.

#include <cstdint>

constexpr uint32_t K_BLOCK = 256;
constexpr uint32_t Q4_K_BYTES = 144, Q5_K_BYTES = 176, Q6_K_BYTES = 210;

struct KBlock
{
	uint16_t d = 0, dmin = 0; // As stored: 16-bit reals.
	int scales[16] = {};      // Q4_K and Q5_K: 8 of them.
	int lows[8] = {};
	int codes[K_BLOCK] = {};  // Q6_K: the 32 is already taken.
};

inline uint16_t LoadKShort(const uint8_t* p)
{
	return (uint16_t)(p[0] | p[1] << 8);
}

inline void OpenKScales(const uint8_t* p, KBlock& out)
{
	for (int i = 0; i < 4; i++)
	{
		out.scales[i] = p[i] & 63;
		out.lows[i] = p[4 + i] & 63;
		out.scales[4 + i] = (p[8 + i] & 15) | (p[i] >> 6) << 4;
		out.lows[4 + i] = (p[8 + i] >> 4) | (p[4 + i] >> 6) << 4;
	}
}

// fifth: null for Q4_K.
inline void OpenKCodes(const uint8_t* fifth, const uint8_t* codes, KBlock& out)
{
	for (int i = 0; i < 128; i++)
	{
		int part = i / 32, at = i % 32;
		int high[2] = { fifth ? fifth[at] >> 2 * part & 1 : 0, fifth ? fifth[at] >> (2 * part + 1) & 1 : 0 };
		out.codes[part * 64 + at] = (codes[i] & 15) | high[0] << 4;
		out.codes[part * 64 + 32 + at] = (codes[i] >> 4) | high[1] << 4;
	}
}

inline void OpenQ4KBlock(const uint8_t* p, KBlock& out)
{
	out.d = LoadKShort(p);
	out.dmin = LoadKShort(p + 2);
	OpenKScales(p + 4, out);
	OpenKCodes(nullptr, p + 16, out);
}

inline void OpenQ5KBlock(const uint8_t* p, KBlock& out)
{
	out.d = LoadKShort(p);
	out.dmin = LoadKShort(p + 2);
	OpenKScales(p + 4, out);
	OpenKCodes(p + 16, p + 48, out);
}

inline void OpenQ6KBlock(const uint8_t* p, KBlock& out)
{
	for (int half = 0; half < 2; half++)
		for (int i = 0; i < 32; i++)
		{
			const uint8_t* low = p + half * 64 + i;
			int high = p[128 + half * 32 + i];
			int* codes = out.codes + half * 128 + i;
			codes[0] = ((low[0] & 15) | (high & 3) << 4) - 32;
			codes[32] = ((low[32] & 15) | (high >> 2 & 3) << 4) - 32;
			codes[64] = ((low[0] >> 4) | (high >> 4 & 3) << 4) - 32;
			codes[96] = ((low[32] >> 4) | (high >> 6 & 3) << 4) - 32;
		}
	for (int i = 0; i < 16; i++)
		out.scales[i] = (int8_t)p[192 + i];
	out.d = LoadKShort(p + 208);
	out.dmin = 0;
}
