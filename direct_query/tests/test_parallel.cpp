// Branches.h and MemoryChunks.h against the block as it was, on a tiny model.
//
// test_parallel MODEL TOKENS.txt float32|decode [--control]
//   branches: several texts in one pass x each one alone, scores and states, bit by bit
//   chunks:   verify must give the same bits; compose and warm are only measured
//   --control: the memories of two branches change places, and the verify skips its redoing; the test must see both

#include <cstdio>
#include <fstream>
#include <random>

#include "Compare.h"
#include "../src/Branches.h"

static void CompareRuns(CompareCount& count, const std::string& where, const RunState& a, const RunState& b)
{
	count.different += a.position != b.position || a.pleNext != b.pleNext || memcmp(&a.ngram, &b.ngram, sizeof(a.ngram)) != 0;
	CompareFloats(count, where + " ple", a.pleHistory.data(), a.pleHistory.size(), b.pleHistory.data(), b.pleHistory.size());
	for (size_t i = 0; i < a.linear.size(); i++)
	{
		std::string p = where + " layer " + std::to_string(i);
		CompareFloats(count, p + " conv", a.linear[i].conv.data(), a.linear[i].conv.size(), b.linear[i].conv.data(), b.linear[i].conv.size());
		CompareFloats(count, p + " memory", a.linear[i].memory.data(), a.linear[i].memory.size(), b.linear[i].memory.data(), b.linear[i].memory.size());
		const AttentionState &x = a.attention[i], &y = b.attention[i];
		count.different += x.blocks != y.blocks;
		CompareFloats(count, p + " keys", x.keys.data(), x.keys.size(), y.keys.data(), y.keys.size());
		CompareFloats(count, p + " values", x.values.data(), x.values.size(), y.values.data(), y.values.size());
		CompareFloats(count, p + " index keys", x.indexKeys.data(), x.indexKeys.size(), y.indexKeys.data(), y.indexKeys.size());
		CompareFloats(count, p + " block keys", x.blockKeys.data(), x.blockKeys.size(), y.blockKeys.data(), y.blockKeys.size());
	}
}

int main(int argc, char** argv)
{
	if (argc < 4)
		return 2;
	bool control = argc > 4 && std::string(argv[4]) == "--control";
	std::vector<int32_t> tokens;
	std::ifstream list(argv[2]);
	for (int32_t token; list >> token;)
		tokens.push_back(token);
	Storage storage = std::string(argv[3]) == "decode" ? STORAGE_DECODE : STORAGE_FLOAT32;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], true, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;
	size_t vocab = c.vocab;
	uint32_t count = (uint32_t)tokens.size(), shared = count / 2;
	size_t linearLayer = 0;
	while (linearLayer < c.layers && !model.layers[linearLayer].linear)
		linearLayer++;
	std::mt19937 random(23);

	// Branches: the first four go on from the same start, each its own way; the fifth is another text from the first word.
	const uint32_t BRANCHES = 5, PASSES = 14;
	BlockWork work;
	std::vector<RunState> alone(BRANCHES), together(BRANCHES);
	for (uint32_t b = 0; b < BRANCHES; b++)
	{
		StartRun(alone[b], model, storage, count + 100);
		if (b + 1 < BRANCHES && !RunBlock(alone[b], work, tokens.data(), shared, shared, nullptr, nullptr, nullptr, error))
			return printf("start: %s\n", error.c_str()), 2;
		together[b] = alone[b];
	}
	CompareCount scores, states;
	uint32_t passed = 0;
	for (uint32_t pass = 0; pass < PASSES; pass++)
	{
		if (control && pass == 1) // At the start they are the same.
			std::swap(together[0].linear[linearLayer].memory, together[1].linear[linearLayer].memory);
		std::vector<std::vector<int32_t>> next(BRANCHES);
		std::vector<Branch> branches;
		std::vector<uint32_t> who;
		for (uint32_t b = 0; b < BRANCHES; b++)
		{
			uint32_t many = pass % 3 == 0 ? 1 : random() % 5; // Some passes without some of the branches.
			for (uint32_t i = 0; i < many; i++)
				next[b].push_back((int32_t)(random() % vocab));
			if (many == 0)
				continue;
			branches.push_back({ &together[b], next[b].data(), many });
			who.push_back(b);
		}
		if (branches.empty())
			continue;
		std::vector<float> ours;
		if (!RunBranches(branches, work, ours, error))
			return printf("branches: %s\n", error.c_str()), 2;
		for (size_t i = 0; i < branches.size(); i++, passed++)
		{
			std::vector<float> expected;
			uint32_t b = who[i];
			if (!RunBlock(alone[b], work, next[b].data(), (uint32_t)next[b].size(), 0, &expected, nullptr, nullptr, error))
				return printf("alone: %s\n", error.c_str()), 2;
			CompareFloats(scores, "pass " + std::to_string(pass) + " branch " + std::to_string(b), expected.data(), expected.size(), ours.data() + branches[i].first * vocab, expected.size());
		}
	}
	for (uint32_t b = 0; b < BRANCHES; b++)
		CompareRuns(states, "end of branch " + std::to_string(b), alone[b], together[b]);

	// Chunks. The start before them is not zero, and the text after them must go on the same.
	uint32_t head = std::min(count / 4, 9u);
	std::vector<int32_t> text(tokens.begin() + head, tokens.end());
	auto read = [&](ChunkPlan* plan, RunState& run, std::vector<float>& out)
	{
		StartRun(run, model, storage, count + 100);
		BlockWork own;
		if (!RunBlock(run, own, tokens.data(), head, head, nullptr, nullptr, nullptr, error))
			return false;
		own.chunks = plan;
		return RunBlock(run, own, text.data(), (uint32_t)text.size(), 0, &out, nullptr, nullptr, error);
	};
	RunState whole;
	std::vector<float> expected;
	if (!read(nullptr, whole, expected))
		return printf("whole: %s\n", error.c_str()), 2;
	CompareCount exact;
	std::string said;
	double farthest[2] = {};
	const struct { const char* name; ChunkMode mode; uint32_t warm; } KINDS[] = { { "verify", CHUNKS_VERIFY, 4 }, { "verify", CHUNKS_VERIFY, 0 }, { "compose", CHUNKS_COMPOSE, 0 }, { "warm 4", CHUNKS_WARM, 4 }, { "nothing", CHUNKS_WARM, 0 } };
	for (const auto& kind : KINDS)
		for (uint32_t chunks : { 2u, 3u, 7u })
		{
			ChunkPlan plan;
			plan.mode = control && kind.mode == CHUNKS_VERIFY ? CHUNKS_WARM : kind.mode;
			plan.chunks = chunks;
			plan.warm = kind.warm;
			RunState run;
			std::vector<float> got;
			if (!read(&plan, run, got))
				return printf("chunks: %s\n", error.c_str()), 2;
			if (kind.mode == CHUNKS_VERIFY)
			{
				CompareFloats(exact, std::string(kind.name) + " " + std::to_string(chunks), expected.data(), expected.size(), got.data(), got.size());
				CompareRuns(exact, std::string(kind.name) + " end " + std::to_string(chunks), whole, run);
				continue;
			}
			double most = 0;
			for (size_t i = 0; i < got.size(); i++)
				most = std::max(most, (double)std::fabs(got[i] - expected[i]));
			if (kind.mode == CHUNKS_COMPOSE)
				farthest[0] = std::max(farthest[0], most);
			else if (kind.warm == 0)
				farthest[1] = std::max(farthest[1], most);
			char line[100];
			snprintf(line, sizeof(line), "%s%s x%u %.2g", said.empty() ? "" : ", ", kind.name, chunks, most);
			said += line;
		}

	std::string name = argv[1];
	name = name.substr(name.find_last_of("/\\") + 1);
	bool composes = farthest[0] < 1e-3 && farthest[0] * 20 < farthest[1]; // It is the right algebra: far nearer than doing nothing.
	printf("PARALLEL%s\t%s\t%s\tbranch passes %u, compared %llu, DIFFERENT scores %llu, states %llu\tchunks verify compared %llu, DIFFERENT %llu\n\tlargest gap of a score: %s\n", control ? " control" : "", name.c_str(), argv[3], passed,
		(unsigned long long)(scores.compared + states.compared), (unsigned long long)scores.different, (unsigned long long)states.different, (unsigned long long)exact.compared, (unsigned long long)exact.different, said.c_str());
	const std::string& first = !scores.first.empty() ? scores.first : !states.first.empty() ? states.first : exact.first;
	if (!first.empty())
		printf("\tfirst: %s\n", first.c_str());
	if (control)
		return scores.different + states.different > 0 && exact.different > 0 ? 0 : 1;
	return scores.different + states.different + exact.different || !composes ? 1 : 0;
}
