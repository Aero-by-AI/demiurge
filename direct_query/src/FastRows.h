#pragma once
// The second way of multiplying on the card, next to DeviceRows.h and DeviceKernels.h. Two things change:
//
// 1. Where the values are. A row is cut in segments, a segment in lanes, and each lane has blocks of 32 terms that FOLLOW one
//    another in the row. In memory the lanes take turns every 16 bytes, so one load of a wave is one piece of memory.
//
// 2. The margin. The strict order adds one term after the other, and each addition is wrong by at most 2^-53 of its result. The
//    results inside a block are never farther from zero than (|sum before + sum after| + size of the block) / 2. So the margin
//    follows the sums the row really had, not the worst that sizes allow (the proof is in RESPOSTA-GPT-17.md).
//
// The outputs whose margin crosses a rounding go to a list, and SettleBody adds those in the strict order.
//
// The way of splitting the work (one wave for a row or more, 16-byte loads straight from memory, several waves for the long rows)
// comes from Project Maya, src/qwen4moe/gpu/q4k_dec_mm.h (q4k_dec_q8_0_w1_hip) and q4k_gemvf.h (q4f_plan_of).
// Copyright (c) 2026 Peasant Smith, Project Maya Attribution License 1.0 (src/maya/LICENSE).
// Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

#include "maya/gpu/q4_gpu.h"

#include "FastTypes.h"

// ---- Between the lanes of a wave of 32 ----

#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#define FAST_CARD 1
#endif

// A read of the memory of the card. Said so, because the compiler does not know where a pointer that came inside a job leads, and
// then takes the slow road that also looks in the memory of the group.
template <class VALUE>
Q4_DEV VALUE ReadCard(const VALUE* from)
{
#if defined(FAST_CARD)
	return *(const __attribute__((address_space(1))) VALUE*)from;
#else
	return *from;
#endif
}

#if defined(FAST_CARD)
typedef uint32_t FourWords __attribute__((ext_vector_type(4)));
Q4_DEV uint4 ReadCard(const uint4* from) // The type of HIP is a class, and its copy forgets where it came from.
{
	FourWords four = *(const __attribute__((address_space(1))) FourWords*)from;
	return uint4{ four.x, four.y, four.z, four.w };
}
#endif

// The reads that come after stay after, and `value` is ready before them: the compiler would bring all the reads to the front, and
// run out of registers.
template <class VALUE>
Q4_DEV void HoldReads(VALUE& value)
{
#if defined(FAST_CARD)
	asm volatile("" : "+v"(value) : : "memory");
#else
	(void)value;
#endif
}

// The value of the lane `STEP` places below, 0 when that lane is of another row of the matrix. Inside 16 lanes.
template <int LANES, int STEP>
Q4_DEV uint32_t ShiftBits(const q4_item& it, uint32_t value)
{
	uint32_t got;
#if defined(FAST_CARD)
	got = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)value, 0x110 + STEP, 0xf, 0xf, true); // row_shr
	if (LANES >= 16)
		return got;
#else
	got = q4_shfl(it, value, q4_lane16(it) >= STEP ? q4_lane(it) - STEP : q4_lane(it));
#endif
	return (it.tid() & ((LANES < 16 ? LANES : 16) - 1)) >= STEP ? got : 0;
}

// The value of lane 15 of the other 16 of the wave.
Q4_DEV uint32_t CrossBits(const q4_item& it, uint32_t value)
{
#if defined(FAST_CARD)
	return (uint32_t)__builtin_amdgcn_permlanex16((int)value, (int)value, 0xffffffffu, 0xffffffffu, true, false);
#else
	return q4_shfl(it, value, (q4_lane(it) ^ 16) | 15);
#endif
}

// The value of the lane whose number differs in STEP.
template <int STEP>
Q4_DEV float SwapReal(const q4_item& it, float value)
{
#if defined(FAST_CARD)
	return MakeReal((uint32_t)__builtin_amdgcn_update_dpp(0, (int)GetBits(value), 0x160 + STEP, 0xf, 0xf, true)); // row_xmask
#else
	return q4_shfl_xor(it, value, STEP);
#endif
}

template <int LANES, int STEP>
Q4_DEV double ShiftWide(const q4_item& it, double value)
{
	uint64_t bits;
	memcpy(&bits, &value, 8);
	bits = (uint64_t)ShiftBits<LANES, STEP>(it, (uint32_t)(bits >> 32)) << 32 | ShiftBits<LANES, STEP>(it, (uint32_t)bits);
	memcpy(&value, &bits, 8);
	return value;
}

// What the lanes below have, added. Lane LANES - 1 then has everything with its own part.
template <int LANES>
Q4_DEV double AddBelow(const q4_item& it, double own)
{
	double below = ShiftWide<LANES, 1>(it, own);
	below += ShiftWide<LANES, 1>(it, below);
	below += ShiftWide<LANES, 2>(it, below);
	below += ShiftWide<LANES, 4>(it, below);
	if constexpr (LANES >= 16)
		below += ShiftWide<LANES, 8>(it, below);
	if constexpr (LANES == 32)
	{
		double all = below + own;
		uint64_t bits;
		memcpy(&bits, &all, 8);
		bits = (uint64_t)CrossBits(it, (uint32_t)(bits >> 32)) << 32 | CrossBits(it, (uint32_t)bits);
		memcpy(&all, &bits, 8);
		below = q4_lane(it) >= 16 ? below + all : below;
	}
	return below;
}

template <int LANES>
Q4_DEV float AddSizes(const q4_item& it, float size)
{
	size += SwapReal<1>(it, size);
	size += SwapReal<2>(it, size);
	size += SwapReal<4>(it, size);
	if constexpr (LANES >= 16)
		size += SwapReal<8>(it, size);
	if constexpr (LANES == 32)
		size += MakeReal(CrossBits(it, GetBits(size)));
	return size;
}

// ---- The sums ----

// size: over the blocks, |sum before + sum after| + the size of the block + what our own additions can miss, all in sixteenths of
// 32 additions. False: the strict order may round to another float.
Q4_DEV bool CheckSum(double sum, float size, bool whole, float& out)
{
	out = (float)sum;
	if (whole && size == 0) // Q8: nothing is lost on the way to `size`, so every product is zero.
		return true;
	double margin = (double)size * (0x1p-49 * SIZE_SLACK) + fabs(sum) * 0x1p-51; // The second part: rounding both ends below.
	if (!(size > 0x1p-90f) || !(margin < INFINITY))
		return false;
	return GetBits((float)(sum - margin)) == GetBits((float)(sum + margin));
}

// One lane, its blocks in order. ends: its sum after each block.
template <DeviceType TYPE, int LANES, int BLOCKS, int N>
Q4_DEV void SumBlocks(const FastJob& job, const uint8_t* row, const uint16_t* scales, uint32_t first, int lane, double (&sums)[N], float (&ends)[N][BLOCKS], float (&sizes)[N])
{
	const uint4* from = (const uint4*)row + lane;
	uint32_t cols = job.weight.cols;
	Q4_UNROLL
	for (int k = 0; k < BLOCKS; k++)
	{
		if (k > 0 && (N > 2 || (TYPE != DEVICE_Q8 && k % 2 == 0) || k % 4 == 0))
			Q4_UNROLL
			for (int c = 0; c < N; c++)
			{
				HoldReads(sums[c]);
				HoldReads(sizes[c]);
			}
		if constexpr (TYPE == DEVICE_Q8)
		{
			uint4 low = ReadCard(from + 2 * k * LANES), high = ReadCard(from + (2 * k + 1) * LANES);
			float weightScale = OpenHalf(ReadCard(scales + k * LANES + lane));
			Q4_UNROLL
			for (int c = 0; c < N; c++)
			{
				const uint4* x = (const uint4*)(job.input.digits + (size_t)c * cols + first) + lane;
				uint4 one = ReadCard(x + 2 * k * LANES), two = ReadCard(x + (2 * k + 1) * LANES);
				uint32_t packed = ReadCard(job.input.scales + (size_t)c * (cols / 32) + first / 32 + k * LANES + lane);
				int32_t dot = DotFour(low.x, one.x, 0);
				dot = DotFour(low.y, one.y, dot);
				dot = DotFour(low.z, one.z, dot);
				dot = DotFour(low.w, one.w, dot);
				dot = DotFour(high.x, two.x, dot);
				dot = DotFour(high.y, two.y, dot);
				dot = DotFour(high.z, two.z, dot);
				dot = DotFour(high.w, two.w, dot);
				float scale = weightScale * OpenHalf((uint16_t)packed); // 11 bits each: exact. Times the 20 bits of the dot, exact in a double.
				sums[c] = fma((double)dot, (double)scale, sums[c]);
				ends[c][k] = (float)sums[c];
				sizes[c] += fabsf(scale) * ((float)(packed >> 16) * 128.0f + fabsf((float)dot));
			}
		}
		else
		{
			constexpr int EACH = TYPE == DEVICE_BF16 ? 8 : 4, LOADS = 32 / EACH, CHAINS = 4;
			double part[N][CHAINS] = {};
			float size[N][CHAINS] = {};
			Q4_UNROLL
			for (int j = 0; j < LOADS; j++)
			{
				if (N > 3 && j > 0)
					Q4_UNROLL
					for (int c = 0; c < N; c++)
					{
						HoldReads(part[c][(j * EACH - 1) / 8]);
						HoldReads(size[c][(j * EACH - 1) / 8]);
					}
				uint4 load = ReadCard(from + (k * LOADS + j) * LANES);
				uint32_t words[4] = { load.x, load.y, load.z, load.w };
				double wide[EACH];
				float plain[EACH];
				Q4_UNROLL
				for (int i = 0; i < EACH; i++)
					if constexpr (TYPE == DEVICE_BF16)
					{
						uint32_t bits = words[i / 2] >> 16 * (i % 2) & 0xffff;
						wide[i] = WidenShort(bits);
						plain[i] = MakeReal(bits << 16);
					}
					else
					{
						plain[i] = MakeReal(words[i]);
						wide[i] = plain[i];
					}
				Q4_UNROLL
				for (int c = 0; c < N; c++)
				{
					const uint4* x = (const uint4*)(job.input.reals + (size_t)c * cols + first) + lane;
					Q4_UNROLL
					for (int q = 0; q < EACH / 4; q++)
					{
						uint4 four = ReadCard(x + ((k * LOADS + j) * (EACH / 4) + q) * LANES);
						uint32_t reals[4] = { four.x, four.y, four.z, four.w };
						Q4_UNROLL
						for (int i = 0; i < 4; i++)
						{
							int chain = (j * EACH + q * 4 + i) / 8;
							float value = MakeReal(reals[i]);
							part[c][chain] = fma(wide[q * 4 + i], (double)value, part[c][chain]);
							size[c][chain] = q4_fma(fabsf(plain[q * 4 + i]), fabsf(value), size[c][chain]);
						}
					}
				}
			}
			Q4_UNROLL
			for (int c = 0; c < N; c++)
			{
				double block = (part[c][0] + part[c][1]) + (part[c][2] + part[c][3]);
				float all = (size[c][0] + size[c][1]) + (size[c][2] + size[c][3]);
				if (TYPE == DEVICE_BF16)
					all *= SHORT_STEP;
				sums[c] += block;
				ends[c][k] = (float)sums[c];
				sizes[c] += all * 1.625f + fabsf((float)block); // 9 additions before `block`: at most 9 / 16 of its size.
			}
		}
	}
}

Q4_DEV FastJob ReadJob(const FastJob* from)
{
	return *from;
}

template <DeviceType TYPE, int LANES, int BLOCKS, int SEGMENTS, int N>
Q4_DEV void SumRowsBody(const q4_item& it, unsigned char* shared, const FastJob* jobs, FastList* list)
{
	static_assert(LANES == 8 || LANES == 16 || LANES == 32);
	static_assert(BLOCKS + 7 + SEGMENTS <= 16, "`sizes` counts 16 additions on the way of a block to the total");
	constexpr int ROWS = FAST_GROUP / (LANES * SEGMENTS);
	const FastJob job = ReadJob(jobs + it.by());
	uint32_t base = it.bx() * ROWS;
	if (base >= job.weight.rows)
		return;
	int tid = it.tid(), slot = tid / (LANES * SEGMENTS), segment = tid / LANES % SEGMENTS, lane = tid % LANES;
	bool live = base + slot < job.weight.rows; // The lanes past the end go along: the others need them in the exchanges.
	uint32_t row = live ? base + slot : base, cols = job.weight.cols, first = segment * (LANES * BLOCKS * 32);
	size_t place = ((size_t)job.expert * job.weight.rows + row) * cols + first;
	constexpr int BYTES = TYPE == DEVICE_Q8 ? 1 : TYPE == DEVICE_BF16 ? 2 : 4;
	double sums[N];
	float ends[N][BLOCKS], sizes[N];
	Q4_UNROLL
	for (int c = 0; c < N; c++)
		sums[c] = 0, sizes[c] = 0;
	SumBlocks<TYPE, LANES, BLOCKS, N>(job, (const uint8_t*)job.weight.values + place * BYTES, TYPE == DEVICE_Q8 ? job.weight.scales + place / 32 : nullptr, first, lane, sums, ends, sizes);
	double below[N];
	Q4_UNROLL
	for (int c = 0; c < N; c++)
		below[c] = AddBelow<LANES>(it, sums[c]);
	double* totals = (double*)shared;                                     // [ROWS][SEGMENTS][N]
	float* parts = (float*)(shared + sizeof(double) * ROWS * SEGMENTS * N); // the same
	int mine = (slot * SEGMENTS + segment) * N;
	if constexpr (SEGMENTS > 1)
	{
		if (lane == LANES - 1)
			for (int c = 0; c < N; c++)
				totals[mine + c] = below[c] + sums[c];
		q4_sync(it);
		Q4_UNROLL
		for (int c = 0; c < N; c++)
		{
			double before = 0;
			for (int s = 0; s < segment; s++)
				before += totals[(slot * SEGMENTS + s) * N + c];
			below[c] += before;
		}
	}
	Q4_UNROLL
	for (int c = 0; c < N; c++)
	{
		float twice = 2 * (float)below[c], last = 0;
		Q4_UNROLL
		for (int k = 0; k < BLOCKS; k++)
		{
			sizes[c] += fabsf(twice + (last + ends[c][k])) + (fabsf(twice) + fabsf(ends[c][k])) * 0x1p-20f; // The second part: these are floats.
			last = ends[c][k];
		}
		sizes[c] = AddSizes<LANES>(it, sizes[c]);
	}
	if constexpr (SEGMENTS > 1)
	{
		if (lane == LANES - 1)
			for (int c = 0; c < N; c++)
				parts[mine + c] = sizes[c];
		q4_sync(it);
	}
	if (!live || lane != LANES - 1 || segment != SEGMENTS - 1)
		return;
	for (int c = 0; c < N; c++)
	{
		if constexpr (SEGMENTS > 1)
			for (int s = 0; s < SEGMENTS - 1; s++)
				sizes[c] += parts[(slot * SEGMENTS + s) * N + c];
		float out;
		if (!CheckSum(below[c] + sums[c], sizes[c], TYPE == DEVICE_Q8, out))
		{
			uint32_t at = q4_atomic_add(&list->count, 1u);
			if (at < FAST_LIST)
				list->entries[at] = { &jobs[it.by()], row, (uint32_t)c };
		}
		job.out[(size_t)c * job.outStride + row] = out;
#if defined(FAST_SEE) // tests/test_fast_rows.cpp looks at the margin itself.
		FAST_SEE(job, row, c, below[c] + sums[c], (double)sizes[c] * (0x1p-49 * SIZE_SLACK) + fabs(below[c] + sums[c]) * 0x1p-51);
#endif
	}
}

// ---- The strict order, for the outputs of the list ----

// The exact product of term i.
Q4_DEV double GetProduct(const FastJob& job, uint32_t row, uint32_t column, uint32_t i)
{
	const FastMatrix& w = job.weight;
	size_t from = ((size_t)job.expert * w.rows + row) * w.cols;
	uint32_t at = PlaceTerm(w.layout, GetLoadValues(w.type), i);
	if (w.type == DEVICE_Q8)
	{
		uint32_t block = PlaceScale(w.layout, i / 32);
		int32_t product = (int32_t)((const int8_t*)w.values)[from + at] * (int32_t)job.input.digits[(size_t)column * w.cols + at];
		return (double)product * (double)(OpenHalf(w.scales[from / 32 + block]) * OpenHalf((uint16_t)job.input.scales[(size_t)column * (w.cols / 32) + block]));
	}
	double weight = w.type == DEVICE_BF16 ? WidenShort(((const uint16_t*)w.values)[from + at]) : (double)((const float*)w.values)[from + at];
	return weight * (double)job.input.reals[(size_t)column * w.cols + PlaceTerm(w.layout, 4, i)];
}

// Each group takes the entries it is due. The lanes make the products, one lane adds them.
Q4_DEV void SettleBody(const q4_item& it, unsigned char* shared, const FastList* list)
{
	uint32_t count = list->count < FAST_LIST ? list->count : FAST_LIST;
	double* products = (double*)shared;
	for (uint32_t e = it.bx(); e < count; e += SETTLE_GROUPS)
	{
		const FastEntry entry = list->entries[e];
		const FastJob job = *entry.job;
		double sum = 0;
		for (uint32_t from = 0; from < job.weight.cols; from += SETTLE_TERMS)
		{
			uint32_t terms = job.weight.cols - from < SETTLE_TERMS ? job.weight.cols - from : SETTLE_TERMS;
			for (uint32_t i = it.tid(); i < terms; i += SETTLE_LANES)
				products[i] = GetProduct(job, entry.row, entry.column, from + i);
			q4_sync(it);
			if (it.tid() == 0)
				for (uint32_t i = 0; i < terms; i++)
					sum += products[i];
			q4_sync(it);
		}
		if (it.tid() == 0)
			job.out[(size_t)entry.column * job.outStride + entry.row] = (float)sum;
	}
}

// ---- The inputs ----

// One lane for a block: rounds it to digits, or only puts the reals in their places.
Q4_DEV void PlaceInputBody(const q4_item& it, const float* from, const FastLayout& layout, uint32_t cols, uint32_t count, int8_t* digits, uint32_t* scales, float* reals, uint32_t* wrong)
{
	uint32_t all = it.bx() * FAST_GROUP + it.tid(), blocks = cols / 32;
	if (all >= blocks * count)
		return;
	uint32_t column = all / blocks, block = all % blocks;
	const float* x = from + (size_t)all * 32;
	if (reals)
		for (uint32_t i = 0; i < 32; i += 4)
			*(uint4*)(reals + (size_t)column * cols + PlaceTerm(layout, 4, block * 32 + i)) = *(const uint4*)(x + i);
	if (!digits)
		return;
	alignas(16) int8_t mine[32];
	uint16_t scale;
	if (!CloseBlock(x, mine, scale))
	{
		q4_atomic_add(wrong, 1u);
		return;
	}
	uint32_t size = 0;
	for (int i = 0; i < 32; i++)
		size += mine[i] < 0 ? -mine[i] : mine[i];
	for (uint32_t i = 0; i < 32; i += 16)
		memcpy(digits + (size_t)column * cols + PlaceTerm(layout, 16, block * 32 + i), mine + i, 16);
	scales[(size_t)column * blocks + PlaceScale(layout, block)] = scale | size << 16;
}

// ---- The kernels ----

template <DeviceType TYPE, int LANES, int BLOCKS, int SEGMENTS, int N>
__global__ void Q4_LAUNCH_BOUNDS(FAST_GROUP) SumRowsKernel(const FastJob* jobs, FastList* list)
{
	Q4_DYNAMIC_SMEM(unsigned char, shared);
	SumRowsBody<TYPE, LANES, BLOCKS, SEGMENTS, N>(q4_item(), shared, jobs, list);
}

__global__ void Q4_LAUNCH_BOUNDS(SETTLE_LANES) SettleKernel(const FastList* list)
{
	Q4_DYNAMIC_SMEM(unsigned char, shared);
	SettleBody(q4_item(), shared, list);
}

__global__ void Q4_LAUNCH_BOUNDS(FAST_GROUP) PlaceInputKernel(const float* from, FastLayout layout, uint32_t cols, uint32_t count, int8_t* digits, uint32_t* scales, float* reals, uint32_t* wrong)
{
	PlaceInputBody(q4_item(), from, layout, cols, count, digits, scales, reals, wrong);
}

// The ways of splitting a row that exist, and the numbers of inputs of one launch.
#define FAST_LAYOUTS(X) X(8, 1, 1) X(16, 1, 1) X(16, 2, 1) X(16, 4, 1) X(32, 2, 1) X(32, 4, 1) X(32, 8, 1) X(32, 4, 2) X(32, 2, 4)
#define FAST_COUNTS(X, ...) X(1, __VA_ARGS__) X(2, __VA_ARGS__) X(3, __VA_ARGS__) X(8, __VA_ARGS__)

// Starts the jobs [0, count) with `inputs` inputs each, and what settles their list. All have the same type and layout. False: no such kernel.
template <DeviceType TYPE, class STREAM>
inline bool LaunchFastType(const FastLayout& layout, uint32_t inputs, uint32_t rows, uint32_t count, const FastJob* jobs, FastList* list, STREAM stream)
{
	uint32_t each = FAST_GROUP / (layout.lanes * layout.segments);
	dim3 grid((rows + each - 1) / each, count), group(FAST_GROUP);
#define FAST_COUNT(n, l, b, s) \
	if (inputs == n && layout.lanes == l && layout.blocks == b && layout.segments == s) \
	{ \
		auto* kernel = &SumRowsKernel<TYPE, l, b, s, n>; \
		Q4_LAUNCH(kernel, grid, group, FAST_SHARED, stream, jobs, list); \
		Q4_LAUNCH(SettleKernel, dim3(SETTLE_GROUPS), dim3(SETTLE_LANES), SETTLE_TERMS * sizeof(double), stream, list); \
		return true; \
	}
#define FAST_LAYOUT(l, b, s) FAST_COUNTS(FAST_COUNT, l, b, s)
	FAST_LAYOUTS(FAST_LAYOUT)
#undef FAST_LAYOUT
#undef FAST_COUNT
	return false;
}

template <class STREAM>
inline bool LaunchFastRows(DeviceType type, const FastLayout& layout, uint32_t inputs, uint32_t rows, uint32_t count, const FastJob* jobs, FastList* list, STREAM stream)
{
	if (type == DEVICE_Q8)
		return LaunchFastType<DEVICE_Q8>(layout, inputs, rows, count, jobs, list, stream);
	if (type == DEVICE_BF16)
		return LaunchFastType<DEVICE_BF16>(layout, inputs, rows, count, jobs, list, stream);
	return LaunchFastType<DEVICE_F32>(layout, inputs, rows, count, jobs, list, stream);
}
