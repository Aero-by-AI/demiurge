// Block.h and Predict.h against StepToken one token at a time, bit by bit.
//
// test_block --rounding                                    RoundAway x std::round, every float up to 127.5; QuantizeColumn x QuantizeInput
// test_block MODEL TOKENS.txt float32|decode [--real] [--control]
//   --real:    the known shapes only, short, and the one-by-one side takes the fast products (already proven equal)
//   --control: a rejected guess stays in one memory; the test must see it

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>

#include "Compare.h"
#include "../src/Predict.h"

static int TestRounding()
{
	uint64_t wrong = 0, seen = 0;
	const int64_t LAST = 0x42ff0000; // 127.5f
	#pragma omp parallel for schedule(static) reduction(+ : wrong, seen)
	for (int64_t bits = 0; bits <= LAST; bits += 16)
	{
		alignas(64) float x[16];
		alignas(64) int32_t got[2][16];
		for (int i = 0; i < 16; i++)
		{
			uint32_t b = (uint32_t)std::min(bits + i, LAST);
			memcpy(x + i, &b, 4);
		}
		__m512 value = _mm512_load_ps(x);
		_mm512_store_si512(got[0], RoundAway(value));
		_mm512_store_si512(got[1], RoundAway(_mm512_sub_ps(_mm512_set1_ps(-0.0f), value)));
		for (int i = 0; i < 16; i++, seen += 2)
			wrong += (got[0][i] != (int)std::round(x[i])) + (got[1][i] != (int)std::round(-x[i]));
	}
	printf("ROUNDING\t%llu floats\tDIFFERENT %llu\n", (unsigned long long)seen, (unsigned long long)wrong);

	std::mt19937 random(7);
	std::normal_distribution<float> normal;
	CompareCount count;
	uint32_t strict = 0;
	const uint32_t COLUMNS = 400, COLS = 352; // 11 blocks: one group of 8 and a rest.
	FewInputs in;
	SetInputs(in, COLUMNS, COLS);
	for (uint32_t c = 0; c < COLUMNS; c++)
		for (uint32_t b = 0; b < COLS / 32; b++)
		{
			float size = std::pow(10.0f, (float)((int)(random() % 12) - 7));
			if (c % 5 == 0 && b == c % 11)
				size = 0;
			if (c % 97 == 1 && b == 3)
				size = 1e-44f; // The scale turns into zero before the rounding.
			for (int i = 0; i < 32; i++)
				GetInput(in, c)[b * 32 + i] = normal(random) * size;
		}
	ReserveDigits(in);
	for (uint32_t c = 0; c < COLUMNS; c++)
	{
		QuantizeColumn(in, c);
		strict += in.strict[c];
		if (in.strict[c])
			continue;
		std::vector<float> expected, got(COLS);
		QuantizeInput(GetInput(in, c), COLS, expected);
		for (uint32_t i = 0; i < COLS; i++)
			got[i] = (float)in.scales[c * (COLS / 32) + GetScaleSlot(i / 32, COLS / 32)] * (float)((int)in.digits[c * COLS + i] - 127);
		for (uint32_t i = 0; i < COLS; i++)
			if (expected[i] == 0 && got[i] == 0)
				expected[i] = got[i] = 0; // The sign of a zero does not reach a sum.
		CompareFloats(count, "column " + std::to_string(c), expected.data(), COLS, got.data(), COLS);
	}
	printf("QUANTIZE\t%llu values\t%u columns left to the strict order\tDIFFERENT %llu\t%s\n", (unsigned long long)count.compared, strict, (unsigned long long)count.different, count.first.c_str());
	return wrong || count.different || strict == 0 ? 1 : 0;
}

static void CompareStates(CompareCount& count, const std::string& where, const RunState& a, const RunState& b)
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
	if (argc == 2 && std::string(argv[1]) == "--rounding")
		return TestRounding();
	if (argc < 4)
		return 2;
	bool real = false, control = false;
	for (int i = 4; i < argc; i++)
	{
		real = real || std::string(argv[i]) == "--real";
		control = control || std::string(argv[i]) == "--control";
	}
	std::vector<int32_t> tokens;
	std::ifstream list(argv[2]);
	for (int32_t token; list >> token;)
		tokens.push_back(token);
	Storage storage = std::string(argv[3]) == "decode" ? STORAGE_DECODE : STORAGE_FLOAT32;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], !real, model, error))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	const ModelConfig& c = model.config;
	uint32_t vocab = c.vocab, wide = GetWideDim(c);
	const uint32_t EXTRA = 40;
	uint32_t count = (uint32_t)tokens.size();
	g_fastMatVec = real;

	// One by one: the answer key.
	RunState slow;
	StartRun(slow, model, storage, count + EXTRA);
	std::vector<std::vector<float>> logits(count), states(count);
	double begin = GetSeconds();
	for (uint32_t t = 0; t < count; t++)
		if (!StepToken(slow, tokens[t], &logits[t], &states[t], error))
			return printf("step: %s\n", error.c_str()), 2;
	double slowSeconds = GetSeconds() - begin;

	// In blocks of many sizes; some carry wrong tokens at the end, taken back afterwards.
	std::mt19937 random(11);
	CompareCount outputs, ends;
	RunState fast;
	StartRun(fast, model, storage, count + EXTRA);
	BlockWork work;
	BlockUndo undo;
	ExpertStream stream;
	work.stream = &stream;
	g_streamFrom = 5; // Some blocks read the experts straight from the disk, others through the mapping.
	uint32_t blocks = 0, takenBack = 0;
	const uint32_t SIZES[] = { 1, 2, 5, 3, 8, 1, 4, 13, 7, 9, 6, 17 };
	begin = GetSeconds();
	for (uint32_t at = 0; at < count; blocks++)
	{
		uint32_t size = std::min(SIZES[blocks % 12], count - at);
		uint32_t junk = blocks % 3 == 1 ? 1 + random() % 6 : 0;
		std::vector<int32_t> block(tokens.begin() + at, tokens.begin() + at + size);
		for (uint32_t i = 0; i < junk; i++)
			block.push_back((int32_t)(random() % vocab));
		std::vector<float> ourLogits, ourStates;
		if (!RunBlock(fast, work, block.data(), (uint32_t)block.size(), 0, &ourLogits, &ourStates, junk ? &undo : nullptr, error))
			return printf("block: %s\n", error.c_str()), 2;
		if (junk)
		{
			std::vector<float> stale = fast.linear[0].memory;
			KeepTokens(fast, undo, size);
			if (control)
				fast.linear[0].memory = stale;
			takenBack++;
		}
		for (uint32_t i = 0; i < size; i++)
		{
			std::string where = "token " + std::to_string(at + i) + " (block " + std::to_string(blocks) + ")";
			CompareFloats(outputs, where + " wide", states[at + i].data(), wide, ourStates.data() + (size_t)i * wide, wide);
			CompareFloats(outputs, where + " logits", logits[at + i].data(), vocab, ourLogits.data() + (size_t)i * vocab, vocab);
		}
		at += size;
	}
	double fastSeconds = GetSeconds() - begin;
	CloseStream(stream);
	CompareStates(ends, "end", slow, fast);

	// Guess and check, with guessers that are always right, never right and half right.
	uint32_t different = 0;
	std::string said;
	std::vector<int32_t> answer;
	std::vector<uint64_t> marks;
	uint32_t promptSize = std::min<uint32_t>(count, real ? 8 : 24), length = real ? 6 : 32;
	std::vector<int32_t> prompt(tokens.begin(), tokens.begin() + promptSize);
	std::vector<float> scores = logits[promptSize - 1];
	RunState plain;
	StartRun(plain, model, storage, promptSize + EXTRA);
	for (int32_t token : prompt)
		StepToken(plain, token, nullptr, nullptr, error);
	while (answer.size() < length)
	{
		answer.push_back(FindBest(scores.data(), vocab));
		marks.push_back(HashScores(scores.data(), vocab));
		if (answer.size() < length && !StepToken(plain, answer.back(), &scores, nullptr, error))
			return printf("plain: %s\n", error.c_str()), 2;
	}
	for (int kind = 0; kind < 4; kind++)
	{
		size_t known = 0, depth = 0;
		auto propose = [&](int32_t& guess, float& chance)
		{
			chance = 0.9f;
			bool right = kind == 0 || (kind == 2 && random() % 2);
			int32_t truth = known + depth < answer.size() ? answer[known + depth] : 0;
			guess = right ? truth : (truth + 1 + (int32_t)(random() % (vocab - 1))) % (int32_t)vocab;
		};
		Guesser guesser;
		guesser.start = [&](const int32_t* last, const float*, uint32_t many, int32_t& guess, float& chance)
		{
			known += known ? many : 1;
			different += last[many - 1] != answer[known - 1];
			depth = 0;
			propose(guess, chance);
		};
		guesser.follow = [&](int32_t, int32_t& guess, float& chance) { depth++; propose(guess, chance); };
		PredictOptions options;
		options.generate = length;
		options.most = 6;
		options.promptBlock = 7;
		options.check = options.ask = 0.1;
		PredictResult result;
		RunState run;
		StartRun(run, model, storage, promptSize + EXTRA);
		if (!RunPredict(run, prompt, options, kind == 3 ? nullptr : &guesser, result, error))
			return printf("predict: %s\n", error.c_str()), 2;
		different += result.tokens != answer || result.marks != marks;
		uint32_t accepted = 0;
		for (const PredictRound& round : result.rounds)
			accepted += round.accepted;
		const char* names[] = { "right", "wrong", "half", "none" };
		said += std::string(kind ? ", " : "") + names[kind] + " " + std::to_string(result.rounds.size()) + " rounds " + std::to_string(accepted) + " accepted";
	}

	std::string name = argv[1];
	name = name.substr(name.find_last_of("/\\") + 1);
	uint64_t bad = outputs.different + ends.different + different;
	printf("BLOCK%s\t%s\t%s\ttokens %u in %u blocks, %u with a tail taken back\tcompared %llu\tDIFFERENT outputs %llu, state %llu, predictions %u\n", control ? " control" : "", name.c_str(), argv[3], count, blocks, takenBack,
		(unsigned long long)(outputs.compared + ends.compared), (unsigned long long)outputs.different, (unsigned long long)ends.different, different);
	printf("\tpredict: %s\n\ttime: one by one %.2f s, blocks %.2f s\toutputs %llu, redone %.3f%%\n", said.c_str(), slowSeconds, fastSeconds,
		(unsigned long long)g_fewOutputs.load(), 100.0 * g_fewRecomputed.load() / std::max<uint64_t>(1, g_fewOutputs.load()));
	if (!outputs.first.empty() || !ends.first.empty())
		printf("\tfirst: %s\n", (outputs.first.empty() ? ends.first : outputs.first).c_str());
	return control ? (bad ? 0 : 1) : (bad ? 1 : 0);
}
