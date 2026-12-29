// FastRows.h against the strict order of Ops.h, with the lanes of a group run on the processor (src/maya/gpu/q4_gpu_emu.h). No card needed.

#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Seen
{
	double sum, margin;
};
static std::vector<Seen> g_seen;
static double g_closest;
#define FAST_SEE(job, row, column, total, room) g_seen[((size_t)job.expert * job.count + column) * job.weight.rows + row] = { total, room }

#include "../src/FastPlace.h"
#include "../src/FastRows.h"
#include "../src/Ops.h"

static bool RunCase(DeviceType type, const FastLayout& layout, uint32_t inputs, int kind, uint32_t rows, bool half, bool damaged, uint64_t& outputs, uint64_t& listed, uint64_t& different, uint64_t& outside)
{
	uint32_t cols = 32 * layout.lanes * layout.blocks * layout.segments, blocks = cols / 32;
	std::mt19937 random(cols + type * 7 + kind * 31 + inputs);
	std::normal_distribution<float> normal;
	uint32_t experts = 2;
	std::vector<float> x((size_t)cols * inputs), strictX, strictW((size_t)experts * rows * cols);
	for (uint32_t c = 0; c < inputs; c++)
	{
		float* in = x.data() + (size_t)c * cols;
		for (uint32_t i = 0; i < cols; i++)
		{
			in[i] = normal(random) * (kind == 2 ? std::ldexp(1.0f, (int)(i / 32 % 24) - 12) : 1);
			if (kind == 3 && i / 32 % 3 == 0)
				in[i] = i % 2 ? 0 : 1e-30f * normal(random);
			if (kind == 1 && i >= cols / 2)
				in[i] = -in[i - cols / 2];
		}
	}
	std::vector<int8_t> digits;
	std::vector<uint16_t> halves, scales;
	std::vector<float> reals;
	size_t all = strictW.size();
	for (size_t r = 0; r < (size_t)experts * rows; r++)
	{
		float* row = strictW.data() + r * cols;
		for (uint32_t i = 0; i < cols; i++)
		{
			row[i] = 0.02f * normal(random);
			if (kind == 3 && random() % 5 == 0)
				row[i] = random() % 2 ? 0.0f : -0.0f;
			if (kind == 3 && random() % 50 == 0)
				row[i] = MakeReal((uint32_t)(random() % 256) << 16); // Below 2^-126 as BF16.
			if (kind == 1 && i >= cols / 2)
				row[i] = row[i - cols / 2] * (r % 4 ? 1.0f : 1.01f);
		}
	}
	DeviceMatrix from;
	from.type = type;
	from.rows = rows;
	from.cols = cols;
	from.experts = experts;
	from.half = half;
	if (type == DEVICE_Q8)
	{
		digits.resize(all);
		scales.resize(all / 32);
		for (size_t b = 0; b < all / 32; b++)
		{
			CloseBlock(strictW.data() + b * 32, digits.data() + b * 32, scales[b]);
			for (int i = 0; i < 32; i++)
				strictW[b * 32 + i] = OpenHalf(scales[b]) * (float)digits[b * 32 + i];
		}
		from.values = digits.data();
		from.scales = scales.data();
	}
	else
	{
		halves.resize(all);
		reals = strictW;
		for (size_t i = 0; i < all; i++)
		{
			if (type == DEVICE_BF16)
				halves[i] = (uint16_t)(GetBits(strictW[i]) >> 16), strictW[i] = MakeReal((uint32_t)halves[i] << 16);
			if (type == DEVICE_F16)
				halves[i] = CloseHalf(strictW[i]), strictW[i] = OpenHalf(halves[i]);
			if (half)
				strictW[i] = RoundHalf(strictW[i]);
		}
		from.values = type == DEVICE_F32 ? (const void*)reals.data() : halves.data();
	}
	std::vector<uint8_t> values;
	std::vector<uint16_t> placedScales;
	FastMatrix placed;
	PlaceMatrix(from, layout, placed, values, placedScales);
	std::vector<int8_t> inDigits((size_t)cols * inputs);
	std::vector<uint32_t> inScales((size_t)blocks * inputs);
	std::vector<float> inReals((size_t)cols * inputs);
	uint32_t wrong = 0;
	hipStream_t stream = nullptr;
	Q4_LAUNCH(PlaceInputKernel, dim3((blocks * inputs + FAST_GROUP - 1) / FAST_GROUP), dim3(FAST_GROUP), 16, stream, x.data(), layout, cols, inputs, inDigits.data(), inScales.data(), inReals.data(), &wrong);
	if (damaged)
		values[(size_t)cols * 3 * (type == DEVICE_Q8 ? 1 : placed.type == DEVICE_BF16 ? 2 : 4) + 1] ^= 64;
	std::vector<float> out((size_t)experts * inputs * rows, -7);
	std::vector<FastJob> jobs(experts);
	for (uint32_t e = 0; e < experts; e++)
	{
		jobs[e].weight = placed;
		jobs[e].input = { inReals.data(), inDigits.data(), inScales.data() };
		jobs[e].out = out.data() + (size_t)e * inputs * rows;
		jobs[e].expert = e;
		jobs[e].count = inputs;
		jobs[e].outStride = rows;
	}
	g_seen.assign(out.size(), {});
	std::vector<uint8_t> memory(sizeof(FastList));
	FastList* list = (FastList*)memory.data();
	if (!LaunchFastRows(placed.type, layout, inputs, rows, experts, jobs.data(), list, stream) || hipGetLastError() != hipSuccess || wrong)
	{
		printf("the launch failed: %s, wrong inputs %u\n", q4emu::last_message(), wrong);
		return false;
	}
	for (uint32_t c = 0; c < inputs; c++)
	{
		const float* in = x.data() + (size_t)c * cols;
		if (type == DEVICE_Q8)
			QuantizeInput(in, cols, strictX);
		for (uint32_t r = 0; r < experts * rows; r++)
		{
			double exactOrder = SumProducts(strictW.data() + (size_t)r * cols, type == DEVICE_Q8 ? strictX.data() : in, cols);
			size_t at = ((size_t)(r / rows) * inputs + c) * rows + r % rows;
			different += GetBits((float)exactOrder) != GetBits(out[at]);
			if (damaged)
				continue;
			double missed = std::fabs(exactOrder - g_seen[at].sum);
			outside += missed > g_seen[at].margin;
			if (g_seen[at].margin > 0)
				g_closest = std::max(g_closest, missed / g_seen[at].margin);
		}
	}
	outputs += out.size();
	listed += list->count;
	return list->count <= FAST_LIST;
}

int main(int argc, char** argv)
{
	uint32_t rows = argc > 1 ? atoi(argv[1]) : 203; // Not a whole number of groups.
	uint32_t onlyCols = argc > 2 ? atoi(argv[2]) : 0;
	const FastLayout layouts[] = {
#define ONE(l, b, s) { l, b, s },
		FAST_LAYOUTS(ONE)
	};
	uint64_t allOutputs = 0, allDifferent = 0, outside = 0, caught = 0, controls = 0;
	bool fine = true;
	for (const FastLayout& layout : layouts)
	{
		uint32_t cols = 32 * layout.lanes * layout.blocks * layout.segments;
		if (onlyCols && cols != onlyCols)
			continue;
		for (uint32_t type = DEVICE_Q8; type <= DEVICE_F32; type++)
			for (int kind = 0; kind < 4; kind++)
			{
				uint64_t outputs = 0, listed = 0, different = 0;
				for (uint32_t inputs : { 1u, 2u, 3u, 8u })
					fine = RunCase((DeviceType)type, layout, inputs, kind, inputs == 8 ? rows / 4 : rows, type == DEVICE_F16, false, outputs, listed, different, outside) && fine;
				if (kind == 0)
				{
					uint64_t a = 0, b = 0, changed = 0;
					fine = RunCase((DeviceType)type, layout, 3, kind, 40, false, true, a, b, changed, outside) && fine;
					caught += changed != 0;
					controls++;
				}
				printf("cols %5u = 32 x %2u x %u x %u type %u kind %d: %6llu outputs, listed %5llu (%.4f%%), DIFFERENT %llu\n", cols, layout.lanes, layout.blocks, layout.segments, type, kind, (unsigned long long)outputs, (unsigned long long)listed, 100.0 * listed / outputs, (unsigned long long)different);
				allOutputs += outputs;
				allDifferent += different;
			}
	}
	bool good = fine && !allDifferent && !outside && caught == controls;
	printf("%s: %llu outputs, different %llu, a changed value seen in %llu of %llu; outside the margin %llu, the largest miss is %.4f of the margin\n", good ? "ALL OK" : "FAILED", (unsigned long long)allOutputs, (unsigned long long)allDifferent, (unsigned long long)caught, (unsigned long long)controls, (unsigned long long)outside, g_closest);
	return good ? 0 : 1;
}
