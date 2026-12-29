// DeviceRows.h with its lanes run one by one on the processor, against the strict order of Ops.h. No card needed.

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../src/DeviceRows.h"
#include "../src/Ops.h"

struct Count
{
	uint64_t outputs = 0, tight = 0, strict = 0, different = 0;
};

// What a wave does for one output.
static float RunOutput(const DeviceMatrix& w, uint32_t expert, uint32_t row, const DeviceInput& x, uint32_t lanes, Count& count)
{
	float out = 0;
	for (int pass = 0; pass < 2; pass++)
	{
		std::vector<LaneSum> parts(lanes);
		for (uint32_t lane = 0; lane < lanes; lane++)
			parts[lane] = SumLane(w, expert, row, x, lane, lanes, pass == 1);
		for (uint32_t step = lanes / 2; step > 0; step /= 2) // The tree of the card.
			for (uint32_t lane = 0; lane < step; lane++)
			{
				parts[lane].sum += parts[lane + step].sum;
				parts[lane].size += parts[lane + step].size;
			}
		if (CheckTotal(parts[0].sum, (double)parts[0].size * SIZE_SLACK, GetTerms(w), out))
			return out;
		if (w.type != DEVICE_Q8)
			break;
		count.tight += pass == 0;
	}
	count.strict++;
	return SumStrict(w, expert, row, x);
}

int main()
{
	std::mt19937 random(5);
	std::normal_distribution<float> normal;
	Count total;
	uint64_t wrongHalves = 0;
	for (uint64_t bits = 0; bits < 1ull << 32; bits += 1 + bits % 3)
	{
		float value = MakeReal((uint32_t)bits);
		wrongHalves += value == value && CloseHalf(value) != (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT));
	}
	for (uint32_t bits = 0; bits < 65536; bits++)
		if ((bits & 0x7fff) <= 0x7c00)
			wrongHalves += GetBits(OpenHalf((uint16_t)bits)) != GetBits(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits))));
	printf("halves that differ: %llu\n", (unsigned long long)wrongHalves);
	const uint32_t widths[] = { 32, 512, 2048, 8192 };
	for (uint32_t cols : widths)
		for (uint32_t type = DEVICE_Q8; type <= DEVICE_F32; type++)
			for (int kind = 0; kind < 4; kind++) // Plain, sums that nearly cancel, large steps between blocks, zeros and tiny values.
			{
				Count count;
				uint32_t rows = 400;
				std::vector<float> x(cols), row(cols), strictX, strictRow;
				for (uint32_t i = 0; i < cols; i++)
				{
					x[i] = normal(random) * (kind == 2 ? std::ldexp(1.0f, (int)(i / 32 % 24) - 12) : 1);
					if (kind == 3 && i / 32 % 3 == 0)
						x[i] = i % 2 ? 0 : 1e-30f * normal(random);
				}
				if (kind == 1)
					for (uint32_t i = 0; i + cols / 2 < cols; i++)
						x[i + cols / 2] = -x[i];
				std::vector<int8_t> digits(cols), weights(cols);
				std::vector<uint16_t> inputScales(cols / 32), scales(cols / 32), halves(cols);
				bool ranged = true;
				for (uint32_t b = 0; b < cols / 32; b++)
					ranged = CloseBlock(x.data() + b * 32, digits.data() + b * 32, inputScales[b]) && ranged;
				DeviceInput input;
				input.reals = x.data();
				input.digits = digits.data();
				input.scales = inputScales.data();
				if (type == DEVICE_Q8)
				{
					QuantizeInput(x.data(), cols, strictX);
					for (uint32_t i = 0; i < cols; i++)
						count.different += strictX[i] != OpenHalf(inputScales[i / 32]) * (float)digits[i];
				}
				count.different += !ranged;
				for (uint32_t r = 0; r < rows; r++)
				{
					DeviceMatrix w;
					w.type = (DeviceType)type;
					w.rows = 1;
					w.cols = cols;
					w.half = type != DEVICE_Q8 && r % 2;
					strictRow.resize(cols);
					if (type == DEVICE_Q8)
					{
						for (uint32_t b = 0; b < cols / 32; b++)
							scales[b] = CloseHalf(0.001f * std::fabs(normal(random)));
						for (uint32_t i = 0; i < cols; i++)
							weights[i] = (int8_t)(random() % 256);
						if (kind == 1)
							for (uint32_t i = cols / 2; i < cols; i++)
							{
								weights[i] = weights[i - cols / 2];
								scales[i / 32] = scales[(i - cols / 2) / 32];
							}
						for (uint32_t i = 0; i < cols; i++)
							strictRow[i] = OpenHalf(scales[i / 32]) * (float)weights[i];
						w.values = weights.data();
						w.scales = scales.data();
					}
					else
					{
						for (uint32_t i = 0; i < cols; i++)
						{
							row[i] = 0.02f * normal(random);
							if (kind == 1 && i >= cols / 2)
								row[i] = row[i - cols / 2] * (r % 4 ? 1.0f : 1.0001f);
							if (type == DEVICE_BF16)
								row[i] = MakeReal(GetBits(row[i]) & 0xffff0000u), halves[i] = (uint16_t)(GetBits(row[i]) >> 16);
							if (type == DEVICE_F16)
								halves[i] = CloseHalf(row[i]), row[i] = OpenHalf(halves[i]);
							strictRow[i] = w.half ? RoundHalf(row[i]) : row[i];
						}
						w.values = type == DEVICE_F32 ? (const void*)row.data() : halves.data();
					}
					float strict = (float)SumProducts(strictRow.data(), type == DEVICE_Q8 ? strictX.data() : x.data(), cols);
					float out = RunOutput(w, 0, 0, input, std::min(DEVICE_LANES, cols / (type == DEVICE_Q8 ? 32 : 8)), count);
					count.outputs++;
					count.different += GetBits(out) != GetBits(strict);
				}
				printf("cols %5u type %u kind %d: %llu outputs, second look %llu, strict %llu, DIFFERENT %llu\n", cols, type, kind, (unsigned long long)count.outputs, (unsigned long long)count.tight, (unsigned long long)count.strict, (unsigned long long)count.different);
				total.outputs += count.outputs;
				total.different += count.different;
			}
	printf("%s: %llu outputs, different %llu\n", total.different || wrongHalves ? "FAILED" : "ALL OK", (unsigned long long)total.outputs, (unsigned long long)total.different);
	return total.different || wrongHalves ? 1 : 0;
}
