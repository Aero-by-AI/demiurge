// A1: row decoding, ours x original, every format, edge values included.
// Also the loose operators (rope with and without YaRN, norms, activations).

#include <cmath>
#include <cstdio>
#include <random>

#include "Compare.h"
#include "../src/Ops.h"
#include "oracle_api.h"

static int failures = 0;

static void PrintRow(const char* name, const CompareCount& count)
{
	printf("A1\t%s\t%llu\t%llu\t%s\n", name, (unsigned long long)count.compared, (unsigned long long)count.different, count.first.c_str());
	failures += count.different != 0 || count.compared == 0;
}

// Against both original decoders: the reference's own and the engine's general one.
static void CompareDecode(CompareCount& count, uint32_t type, const std::vector<uint8_t>& row, size_t cols)
{
	std::vector<float> ours(cols), cpu(cols), quant(cols);
	bool ok = DecodeRow(type, row.data(), cols, ours.data());
	bool known = OracleDequantizeRow(type, row.data(), cols, quant.data());
	OracleDecodeRaw(type, row.data(), cols, cpu.data());
	if (!ok || !known)
	{
		count.different++;
		count.first = "a decoder refused the row";
	}
	CompareFloats(count, "cpu", cpu.data(), cols, ours.data(), cols);
	CompareFloats(count, "quant", quant.data(), cols, ours.data(), cols);
}

int main()
{
	std::mt19937_64 random(20261227);

	// All 65536 patterns: zeros, subnormals, infinities, every NaN.
	std::vector<uint8_t> every(65536 * 2);
	for (uint32_t i = 0; i < 65536; i++)
	{
		every[2 * i] = (uint8_t)i;
		every[2 * i + 1] = (uint8_t)(i >> 8);
	}
	CompareCount half, brain, real, q8, iq4;
	CompareDecode(half, TYPE_F16, every, 65536);
	CompareDecode(brain, TYPE_BF16, every, 65536);

	std::vector<uint8_t> bytes(65536 * 4);
	for (uint8_t& b : bytes)
		b = (uint8_t)random();
	CompareDecode(real, TYPE_F32, bytes, 65536);

	// Every scale pattern with every code: 8 blocks hold the 256 codes of Q8_0.
	for (uint32_t scale = 0; scale < 65536; scale++)
	{
		std::vector<uint8_t> row(8 * 34);
		for (int i = 0; i < 256; i++)
			row[i / 32 * 34 + 2 + i % 32] = (uint8_t)i;
		for (int b = 0; b < 8; b++)
		{
			row[b * 34] = (uint8_t)scale;
			row[b * 34 + 1] = (uint8_t)(scale >> 8);
		}
		CompareDecode(q8, TYPE_Q8_0, row, 256);
		std::vector<uint8_t> small(2 * 18);
		for (int b = 0; b < 2; b++)
		{
			small[b * 18] = (uint8_t)scale;
			small[b * 18 + 1] = (uint8_t)(scale >> 8);
			for (int i = 0; i < 16; i++)
				small[b * 18 + 2 + i] = b ? (uint8_t)random() : (uint8_t)(i << 4 | (15 - i));
		}
		CompareDecode(iq4, TYPE_IQ4_NL, small, 64);
	}
	// Random rows as wide as the real ones.
	for (int n = 0; n < 2000; n++)
	{
		for (uint32_t type : { TYPE_Q8_0, TYPE_IQ4_NL })
		{
			size_t cols = 32 * (1 + random() % 256);
			std::vector<uint8_t> row(GetRowBytes(type, cols));
			for (uint8_t& b : row)
				b = (uint8_t)random();
			CompareDecode(type == TYPE_Q8_0 ? q8 : iq4, type, row, cols);
		}
	}
	PrintRow("row F32", real);
	PrintRow("row F16", half);
	PrintRow("row BF16", brain);
	PrintRow("row Q8_0", q8);
	PrintRow("row IQ4_NL", iq4);

	// Rope: YaRN off, normal, and with originals so small the ramp turns over.
	CompareCount ropeOff, ropeOn, norms, curves;
	std::normal_distribution<float> normal;
	for (int n = 0; n < 20000; n++)
	{
		uint32_t rotary = 2 * (1 + (uint32_t)(random() % 32));
		uint32_t dim = rotary + (uint32_t)(random() % 65);
		uint32_t heads = 1 + (uint32_t)(random() % 4);
		uint32_t position = (uint32_t)(random() % (n % 2 ? 300 : 1u << 24));
		float theta = n % 3 == 0 ? 1e7f : n % 3 == 1 ? 10000.0f : 1e6f;
		RopeScale scale;
		if (n % 4)
		{
			scale.factor = n % 4 == 1 ? 4.0f : 1.0f + (float)(random() % 1000) / 64.0f;
			scale.originalContext = n % 4 == 3 ? 1 + (uint32_t)(random() % 8) : 1u << (random() % 19);
		}
		std::vector<float> ours((size_t)heads * dim);
		for (float& v : ours)
			v = normal(random);
		std::vector<float> theirs = ours;
		RotateHeads(ours.data(), heads, dim, rotary, position, theta, MakeYarn(scale, rotary, theta));
		OracleRope(theirs.data(), heads, dim, rotary, position, theta, scale.factor, scale.originalContext);
		CompareFloats(scale.factor == 1.0f ? ropeOff : ropeOn, "rope", theirs.data(), theirs.size(), ours.data(), ours.size());

		std::vector<float> gamma(ours.size());
		for (float& v : gamma)
			v = normal(random);
		float eps = n % 2 ? 1e-6f : 1e-5f;
		ScaleRmsNorm(ours.data(), ours.size(), gamma.data(), eps);
		OracleRmsNorm(theirs.data(), theirs.size(), gamma.data(), eps);
		CompareFloats(norms, "rms", theirs.data(), theirs.size(), ours.data(), ours.size());
		ScaleL2Norm(ours.data(), ours.size(), eps);
		OracleL2Norm(theirs.data(), theirs.size(), eps);
		CompareFloats(norms, "l2", theirs.data(), theirs.size(), ours.data(), ours.size());

		float x = normal(random) * (n % 5 == 0 ? 100.0f : 5.0f);
		float ourCurves[3] = { GetSigmoid(x), GetSilu(x), GetSoftplus(x) };
		float theirCurves[3] = { OracleSigmoid(x), OracleSilu(x), OracleSoftplus(x) };
		CompareFloats(curves, "curve", theirCurves, 3, ourCurves, 3);
	}
	PrintRow("rope, YaRN off", ropeOff);
	PrintRow("rope, YaRN on", ropeOn);
	PrintRow("RMS and L2 norm", norms);
	PrintRow("sigmoid/silu/softplus", curves);
	return failures ? 1 : 0;
}
