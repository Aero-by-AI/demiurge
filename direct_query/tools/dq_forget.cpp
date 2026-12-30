// How soon a memory forgets where it started, to the last bit: the memory after a text against the
// one redone from the last N tokens alone, starting at zero or at a 16-bit copy.
//
// dq_forget MODEL.gguf TOKENS.txt OUT.csv [--any-shape]
//   One line per memory head, start and N: values that differ, the largest distance in steps of the
//   last bit, and the bits per value the distances would take with one width per row.

#include <bit>
#include <cstdio>
#include <fstream>

#include "../src/Lines.h"
#include "../src/Predict.h"

constexpr uint32_t WINDOWS[] = { 32, 64, 128, 256, 512, 1024, 2048 };

struct Forget
{
	uint32_t different = 0;
	uint32_t largest = 0;
	uint64_t bits = 0;
};

// Floats in order as integers in order.
inline int64_t GetOrdered(float value)
{
	int32_t bits = std::bit_cast<int32_t>(value);
	return bits < 0 ? -(int64_t)(bits & 0x7fffffff) : bits;
}

inline Forget CompareMemory(const float* a, const float* b, uint32_t dim)
{
	Forget out;
	for (uint32_t j = 0; j < dim; j++)
	{
		uint64_t most = 0;
		for (uint32_t i = 0; i < dim; i++)
		{
			int64_t step = GetOrdered(a[j * dim + i]) - GetOrdered(b[j * dim + i]);
			uint64_t folded = step < 0 ? (uint64_t)(-step) * 2 - 1 : (uint64_t)step * 2;
			most = std::max(most, folded);
			out.different += step != 0;
			out.largest = std::max(out.largest, (uint32_t)std::min<uint64_t>(UINT32_MAX, step < 0 ? -step : step));
		}
		out.bits += 6 + (uint64_t)dim * std::min(32, (int)std::bit_width(most));
	}
	return out;
}

int main(int argc, char** argv)
{
	std::string error;
	std::vector<int32_t> tokens;
	Model model;
	bool anyShape = argc > 4 && std::string(argv[4]) == "--any-shape";
	if (argc < 4 || !ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], anyShape, model, error))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	const ModelConfig& c = model.config;
	uint32_t count = (uint32_t)tokens.size(), channels = GetSsmChannels(c), keyDim = GetSsmKeyDim(c), dim = c.ssmHeadDim;
	size_t size = (size_t)dim * dim;
	RunState run;
	StartRun(run, model, STORAGE_DECODE, count + 1);
	std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
	BlockWork work;
	ExpertStream stream;
	BlockUndo undo;
	work.asked = &asked;
	work.stream = &stream;
	double begin = GetSeconds();
	FetchCommon(model, count >= g_streamFrom ? 0 : -1);
	bool ok = RunBlock(run, work, tokens.data(), count, count, nullptr, nullptr, &undo, error);
	work.stream = nullptr;
	CloseStream(stream);
	if (!ok)
	{
		printf("run: %s\n", error.c_str());
		return 1;
	}
	printf("read %u tokens in %.2f s\n", count, GetSeconds() - begin);

	struct Row { uint32_t layer, head, window, half; Forget found; float decay; };
	std::vector<Row> rows;
	for (uint32_t i = 0; i < c.layers; i++)
		if (model.layers[i].linear)
			for (uint32_t h = 0; h < c.ssmValueHeads; h++)
				for (uint32_t window : WINDOWS)
					for (uint32_t half = 0; half < 2; half++)
						if (window < count)
							rows.push_back({ i, h, window, half, {}, 0 });
	// The whole text from zero must give the memory back: the check of the tool itself.
	uint64_t wrong = 0;
	begin = GetSeconds();
	#pragma omp parallel for schedule(dynamic, 1) reduction(+ : wrong)
	for (int64_t at = 0; at < (int64_t)(rows.size() / 2); at++)
	{
		Row* row = &rows[at * 2];
		const BlockUndo::Linear& old = undo.linear[row->layer];
		const float* truth = run.linear[row->layer].memory.data() + row->head * size;
		std::vector<float> memory(size, 0.0f), start(size);
		auto replay = [&](uint32_t from, uint32_t to)
		{
			for (uint32_t t = from; t < to; t++)
			{
				const float* k = old.qkv.data() + (size_t)t * channels + (row->head % c.ssmKeyHeads) * dim + keyDim;
				const float* v = old.qkv.data() + (size_t)t * channels + 2 * (size_t)keyDim + row->head * dim;
				UpdateMemory(memory.data(), dim, old.decay[(size_t)t * c.ssmValueHeads + row->head], old.rate[(size_t)t * c.ssmValueHeads + row->head], k, v, nullptr, nullptr);
			}
		};
		uint32_t cut = count - row->window;
		double decay = 0;
		for (uint32_t t = 0; t < count; t++)
			decay += old.decay[(size_t)t * c.ssmValueHeads + row->head];
		row[0].decay = row[1].decay = (float)(decay / count);
		replay(cut, count);
		row[0].found = CompareMemory(memory.data(), truth, dim);
		std::fill(memory.begin(), memory.end(), 0.0f);
		replay(0, cut);
		start = memory;
		replay(cut, count);
		wrong += memcmp(memory.data(), truth, size * 4) != 0;
		for (size_t n = 0; n < size; n++)
			memory[n] = RoundHalf(start[n]);
		replay(cut, count);
		row[1].found = CompareMemory(memory.data(), truth, dim);
	}
	printf("redone in %.2f s, whole replays that differ: %llu of %zu\n", GetSeconds() - begin, (unsigned long long)wrong, rows.size() / 2);
	std::ofstream out(argv[3]);
	out << "layer,head,start,window,different,largest,bits,decay\n";
	for (const Row& row : rows)
		out << row.layer << ',' << row.head << ',' << (row.half ? "half" : "zero") << ',' << row.window << ',' << row.found.different << ',' << row.found.largest << ',' << (double)row.found.bits / size << ',' << row.decay << '\n';
	return wrong ? 1 : 0;
}
