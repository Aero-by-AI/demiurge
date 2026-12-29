#pragma once
// Row decoding of the five storage formats the Qwen4 file uses.

#include <cstddef>
#include <cstdint>
#include <cstring>

// Numbers of the GGUF format.
enum TensorType : uint32_t
{
	TYPE_F32 = 0,
	TYPE_F16 = 1,
	TYPE_Q8_0 = 8,
	TYPE_IQ4_NL = 20,
	TYPE_BF16 = 30
};

inline const char* GetTypeName(uint32_t type)
{
	switch (type)
	{
	case TYPE_F32: return "F32";
	case TYPE_F16: return "F16";
	case TYPE_Q8_0: return "Q8_0";
	case TYPE_IQ4_NL: return "IQ4_NL";
	case TYPE_BF16: return "BF16";
	}
	return "UNKNOWN";
}

// 0 for a format this file does not decode, or a row that is not whole blocks.
inline uint64_t GetRowBytes(uint32_t type, uint64_t cols)
{
	switch (type)
	{
	case TYPE_F32: return cols * 4;
	case TYPE_F16: return cols * 2;
	case TYPE_BF16: return cols * 2;
	case TYPE_Q8_0: return cols % 32 ? 0 : cols / 32 * 34;
	case TYPE_IQ4_NL: return cols % 32 ? 0 : cols / 32 * 18;
	}
	return 0;
}

inline uint16_t LoadU16(const uint8_t* source)
{
	uint16_t value;
	memcpy(&value, source, 2);
	return value;
}

inline float MakeFloat(uint32_t bits)
{
	float value;
	memcpy(&value, &bits, 4);
	return value;
}

// Integer only: F16C would turn a signalling NaN into a quiet one, the reference keeps it.
inline float DecodeHalf(uint16_t half)
{
	uint32_t sign = (uint32_t)(half >> 15) << 31;
	uint32_t exponent = (half >> 10) & 31;
	uint32_t mantissa = half & 1023;
	if (exponent == 31)
		return MakeFloat(sign | 0x7F800000u | mantissa << 13);
	if (exponent == 0)
	{
		if (mantissa == 0)
			return MakeFloat(sign);
		// Subnormal half, normal float: shift until the hidden bit shows up.
		exponent = 1;
		while (!(mantissa & 1024))
		{
			mantissa <<= 1;
			exponent--;
		}
		mantissa &= 1023;
	}
	return MakeFloat(sign | (exponent + 112) << 23 | mantissa << 13);
}

inline void DecodeQ8Row(const uint8_t* source, uint64_t cols, float* out)
{
	for (uint64_t base = 0; base < cols; base += 32, source += 34)
	{
		float scale = DecodeHalf(LoadU16(source));
		const int8_t* codes = (const int8_t*)(source + 2);
		for (int i = 0; i < 32; i++)
			out[base + i] = scale * (float)codes[i];
	}
}

inline void DecodeIq4Row(const uint8_t* source, uint64_t cols, float* out)
{
	static const float levels[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
	for (uint64_t base = 0; base < cols; base += 32, source += 18)
	{
		float scale = DecodeHalf(LoadU16(source));
		const uint8_t* codes = source + 2;
		// Low nibbles are items 0..15, high nibbles items 16..31.
		for (int i = 0; i < 16; i++)
		{
			out[base + i] = scale * levels[codes[i] & 15];
			out[base + 16 + i] = scale * levels[codes[i] >> 4];
		}
	}
}

// False when the format is not one of the five or the row is not whole blocks.
inline bool DecodeRow(uint32_t type, const uint8_t* source, uint64_t cols, float* out)
{
	if (GetRowBytes(type, cols) == 0)
		return false;
	switch (type)
	{
	case TYPE_F32:
		memcpy(out, source, (size_t)cols * 4);
		return true;
	case TYPE_F16:
		for (uint64_t i = 0; i < cols; i++)
			out[i] = DecodeHalf(LoadU16(source + 2 * i));
		return true;
	case TYPE_BF16:
		for (uint64_t i = 0; i < cols; i++)
			out[i] = MakeFloat((uint32_t)LoadU16(source + 2 * i) << 16);
		return true;
	case TYPE_Q8_0:
		DecodeQ8Row(source, cols, out);
		return true;
	case TYPE_IQ4_NL:
		DecodeIq4Row(source, cols, out);
		return true;
	}
	return false;
}
