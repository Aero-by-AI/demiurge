#pragma once
// The memory of a linear layer read in chunks at the same time and joined at the end. Experiment: Block.h uses it only
// when BlockWork::chunks says so. The inputs of all the tokens (k, v, q, decay, rate) are ready before it starts.
//
// S_t = a S_{t-1} (I - b k k') + b v k', so after a chunk S = S_start P + B.
//   compose: every chunk makes its P and B, then the starts are chained and the outputs corrected. Not the same bits:
//            each step rounds.
//   warm:    every chunk starts from zero `warm` tokens before. No correction.
//   nudge:   no chunks at all: one after the other, and the last bit of every output changed. It tells how much the model
//            makes of the smallest possible error.
//   verify:  warm, then each chunk is redone from its true start until the bits meet: from there on they are the same.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

enum ChunkMode { CHUNKS_COMPOSE, CHUNKS_WARM, CHUNKS_VERIFY, CHUNKS_NUDGE };

struct ChunkPlan
{
	ChunkMode mode = CHUNKS_COMPOSE;
	uint32_t chunks = 4;
	uint32_t warm = 0;
	uint64_t tokens = 0; // Heads x tokens of the chunks after the first,
	uint64_t redone = 0; // and the ones done again.
};

struct ChunkInputs
{
	uint32_t count = 0;
	uint32_t dim = 0;
	uint32_t heads = 0;
	const float* decay = nullptr; // [tokens][heads]
	const float* rate = nullptr;
	std::function<const float*(uint32_t, uint32_t)> q, k, v; // Token, head.
	std::function<float*(uint32_t, uint32_t)> result;        // Raw, before the norm.
};

using MemoryStep = void (*)(float* memory, uint32_t dim, float decay, float rate, const float* k, const float* v, const float* q, float* result);

inline uint64_t HashMemory(const float* memory, size_t count)
{
	uint64_t hash[4] = { 1, 2, 3, 4 };
	const uint64_t* words = (const uint64_t*)memory;
	for (size_t i = 0; i + 4 <= count / 2; i += 4)
		for (int j = 0; j < 4; j++)
		{
			hash[j] = (hash[j] ^ words[i + j]) * 0x9E3779B97F4A7C15ull;
			hash[j] ^= hash[j] >> 29;
		}
	return (((hash[0] * 31 + hash[1]) * 1000003 + hash[2]) * 16777619) ^ hash[3];
}

inline void RunMemoryChunks(ChunkPlan& plan, const ChunkInputs& in, float* memories, MemoryStep step, float (*dot)(const float*, const float*, uint64_t))
{
	const uint32_t EVERY = 16; // Tokens between two looks at the bits.
	uint32_t dim = in.dim, chunks = std::max(1u, std::min(plan.chunks, in.count));
	size_t size = (size_t)dim * dim;
	auto from = [&](uint32_t chunk) { return (uint32_t)((uint64_t)in.count * chunk / chunks); };
	auto run = [&](float* memory, uint32_t h, uint32_t t, bool read)
	{
		size_t at = (size_t)t * in.heads + h;
		step(memory, dim, in.decay[at], in.rate[at], in.k(t, h), in.v(t, h), in.q(t, h), read ? in.result(t, h) : nullptr);
	};
	if (plan.mode == CHUNKS_NUDGE)
	{
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t h = 0; h < (int64_t)in.heads; h++)
			for (uint32_t t = 0; t < in.count; t++)
			{
				run(memories + h * size, (uint32_t)h, t, true);
				float* result = in.result(t, (uint32_t)h);
				for (uint32_t j = 0; j < dim; j++)
					result[j] = std::nextafter(result[j], ((t * 31 + j * 17 + h) & 4) ? 1e30f : -1e30f);
			}
		return;
	}
	std::vector<std::vector<float>> ends((size_t)in.heads * chunks), products(ends.size()), carried(ends.size());
	std::vector<uint64_t> looks((size_t)in.heads * (in.count / EVERY + 1));
	const std::vector<float> none(dim, 0.0f);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t task = 0; task < (int64_t)ends.size(); task++)
	{
		uint32_t h = (uint32_t)(task / chunks), chunk = (uint32_t)(task % chunks), first = from(chunk), last = from(chunk + 1);
		uint32_t start = plan.mode == CHUNKS_COMPOSE ? first : first - std::min(first, plan.warm);
		std::vector<float>& memory = ends[task];
		memory.assign(size, 0.0f);
		if (start == 0)
			std::copy_n(memories + h * size, size, memory.data());
		for (uint32_t t = start; t < first; t++)
			run(memory.data(), h, t, false);
		std::vector<float>& product = products[task];
		if (plan.mode == CHUNKS_COMPOSE && chunk > 0)
		{
			product.assign(size, 0.0f);
			for (uint32_t i = 0; i < dim; i++)
				product[(size_t)i * dim + i] = 1.0f;
			carried[task].resize((size_t)(last - first) * dim);
		}
		for (uint32_t t = first; t < last; t++)
		{
			run(memory.data(), h, t, true);
			size_t at = (size_t)t * in.heads + h;
			if (!product.empty()) // The same step without a value: P (I - b k k') a. Its reading is P q.
				step(product.data(), dim, in.decay[at], in.rate[at], in.k(t, h), none.data(), in.q(t, h), carried[task].data() + (size_t)(t - first) * dim);
			if (plan.mode == CHUNKS_VERIFY && t % EVERY == 0)
				looks[(size_t)h * (in.count / EVERY + 1) + t / EVERY] = HashMemory(memory.data(), size);
		}
	}
	uint64_t redone = 0;
	std::vector<std::vector<float>> starts(ends.size());
	#pragma omp parallel for schedule(dynamic, 1) reduction(+ : redone)
	for (int64_t h = 0; h < (int64_t)in.heads; h++)
	{
		std::vector<float> state = ends[h * chunks], next(size), column(dim);
		for (uint32_t chunk = 1; chunk < chunks; chunk++)
		{
			size_t task = h * chunks + chunk;
			if (plan.mode == CHUNKS_WARM)
				state = ends[task];
			if (plan.mode == CHUNKS_COMPOSE)
			{
				starts[task] = state;
				for (uint32_t i = 0; i < dim; i++)
				{
					for (uint32_t row = 0; row < dim; row++)
						column[row] = products[task][(size_t)row * dim + i];
					for (uint32_t row = 0; row < dim; row++)
						next[(size_t)row * dim + i] = dot(state.data() + (size_t)row * dim, column.data(), dim) + ends[task][(size_t)row * dim + i];
				}
				state = next;
			}
			if (plan.mode == CHUNKS_VERIFY)
			{
				bool met = false;
				for (uint32_t t = from(chunk); t < from(chunk + 1) && !met; t++, redone++)
				{
					run(state.data(), (uint32_t)h, t, true);
					met = t % EVERY == 0 && HashMemory(state.data(), size) == looks[(size_t)h * (in.count / EVERY + 1) + t / EVERY];
				}
				if (met)
					state = ends[task];
			}
		}
		std::copy(state.begin(), state.end(), memories + h * size);
	}
	if (plan.mode == CHUNKS_COMPOSE)
	{
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t task = 0; task < (int64_t)ends.size(); task++)
		{
			uint32_t h = (uint32_t)(task / chunks), chunk = (uint32_t)(task % chunks);
			for (uint32_t t = from(chunk); chunk > 0 && t < from(chunk + 1); t++)
			{
				float* result = in.result(t, h);
				for (uint32_t j = 0; j < dim; j++)
					result[j] += dot(starts[task].data() + (size_t)j * dim, carried[task].data() + (size_t)(t - from(chunk)) * dim, dim);
			}
		}
	}
	plan.tokens += (uint64_t)(in.count - from(1)) * in.heads;
	plan.redone += redone;
}
