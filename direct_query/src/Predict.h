#pragma once
// Guess and check. A cheap guesser proposes the next tokens; the main model runs the known
// token and the guesses in one block; the guesses it agrees with are kept, and the first
// disagreement gives its own token. The answer is the one of the main model alone, token by
// token: the guesser only decides how fast it comes.
//
// How many guesses: one more pays while the chance that the whole line up to it is right
// stays above (cost of one more guess) / (time per token). That ratio comes from
// the bytes each one reads, so the limits below hold with the machine calm, busy, or waiting
// for the disk: within 1% of the best rule in the three.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "Block.h"
#include "Reading.h"

// The guard, for text where guessing does not pay. The debt is what the guesses cost minus what
// the right ones saved, in rounds without guessing, never below zero. At GUARD_DEBT the guessing
// stops for a while, twice as long each time. So whatever the text, an answer of n tokens loses at
// most (GUARD_DEBT + one round's guesses) * (1 + log2(1 + n / GUARD_PAUSE)) rounds.
constexpr double CHECK_COST = 0.30; // 12.3 ms over 41.4: one more guess in the block.
constexpr double CALL_COST = 0.07;  // 2.9 ms over 41.4: one call of the guesser.
constexpr double GUARD_DEBT = 5;
constexpr uint32_t GUARD_PAUSE = 64;

// The prompt goes whole, layer by layer: the router says which experts all its tokens need in
// the layer before any of them is read, and each one is read once. Longer prompts go in pieces
// of this size, for the memory of the values in between.
constexpr uint32_t PROMPT_MOST = 4096;

struct Guesser
{
	// Known tokens and the wide state of the position before each one; then its guess for the next.
	std::function<void(const int32_t* tokens, const float* hidden, uint32_t count, int32_t& guess, float& chance)> start;
	// Goes on from its own guess.
	std::function<void(int32_t token, int32_t& guess, float& chance)> follow;
	const float* runnerUp = nullptr; // The chance of the second choice behind the last guess, if it is kept.
	// To go on from a kept reading: its keys and values, and the call that says how many positions they hold.
	AttentionState* attention = nullptr;
	std::function<void(uint32_t position)> resume;
	bool wide = true;             // It uses `hidden`. False: null, and the states are not kept for it.
	double callCost = CALL_COST;  // Of one call, in words.
};

struct PredictOptions
{
	uint32_t generate = 32;
	uint32_t most = 8;         // Guesses per round. 0: no guessing, one token per round.
	uint32_t promptBlock = PROMPT_MOST; // Tokens of the prompt per block.
	std::vector<int32_t> stops;
	double check = 0.4;        // Chance of the whole line that makes a guess worth checking.
	double ask = 0.6;          // And that makes it worth asking for one more.
	ReadingStore* readings = nullptr; // Prompts already read. May be null.
	// To collect data, not to answer fast. The answer stays the same.
	bool collectDiagnostics = true; // Keep score hashes and disk counters for diagnostic callers.
	bool probe = false;        // Asks for `most` guesses at every position and checks none of them.
	std::function<void(const std::vector<std::vector<float>>& layers, const float* scores)> keep; // Probe only: the state and the scores behind each token.
	bool learn = true;          // The chances follow the answer (AnswerShift).
	bool randomGuesses = false; // Checks a random number of guesses, 0 to `most`, whatever their chance.
	std::function<void(BlockWork&, uint32_t)> blockDone; // May be empty: BlockWork::blockDone of every block, prompt and answer; may change work.block.
};

struct PredictRound
{
	uint32_t guesses = 0;
	uint32_t accepted = 0;
	uint32_t calls = 0; // Times the guesser ran.
	double guessSeconds = 0;
	double seconds = 0; // Guessing included.
	uint32_t experts = 0;   // Different experts read by the main model, over all the layers.
	uint64_t diskBytes = 0;      // Read from the disk by the main model.
	uint64_t guessDiskBytes = 0; // And by the guesser.
	std::vector<std::pair<int32_t, float>> line; // The guesses it was asked for and what the guesser claimed.
	std::vector<float> runnersUp; // Data only: the second choice behind each guess of the line.
};

struct PredictResult
{
	std::vector<int32_t> tokens;
	std::vector<uint64_t> marks; // One per token: a hash of the scores it came from.
	std::vector<PredictRound> rounds;
	std::vector<std::vector<float>> layers;      // Probe only: [layers][wide], the state the last token came from.
	std::vector<std::pair<float, bool>> chances; // Each checked guess: what the guesser said and whether it was right.
	std::vector<float> promptScores;              // After the last token of the prompt.
	std::vector<std::vector<float>> promptLayers; // [layers][wide], its residual after each layer.
	double promptSeconds = 0; // Loading a kept reading included.
	double promptParts[PART_COUNT] = {}; // Seconds of each part of the blocks of the prompt.
	double answerParts[PART_COUNT] = {}; // The same, of the answer.
	uint64_t promptDisk = 0;             // Bytes read from the disk by the prompt.
	uint64_t promptGuessed = 0, promptRight = 0; // Experts read ahead of the router, and the ones it asked for.
	uint32_t promptExperts = 0;          // Different experts of each block, added up.
	bool stopped = false;
	uint32_t pauses = 0; // Times the guard stopped the guessing.
	double shift = 0;    // Of the chances, at the end.
	bool finite = true; // False: a score was not a number, and the run stopped there.
};

inline double GetSeconds()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline uint64_t GetDiskBytes()
{
	uint64_t bytes = 0;
#ifdef __linux__
	if (FILE* file = fopen("/proc/self/io", "r"))
	{
		char text[128];
		while (fgets(text, sizeof(text), file))
			if (sscanf(text, "read_bytes: %llu", (unsigned long long*)&bytes) == 1)
				break;
		fclose(file);
	}
#endif
	return bytes;
}

inline uint64_t HashScores(const float* scores, size_t count)
{
	uint64_t hash = 14695981039346656037ull;
	for (size_t i = 0; i < count; i++)
	{
		uint32_t bits;
		memcpy(&bits, scores + i, 4);
		hash = (hash ^ bits) * 1099511628211ull;
	}
	return hash;
}

// Equal scores: the lower id wins.
inline int32_t FindBest(const float* scores, size_t count)
{
	return (int32_t)(std::max_element(scores, scores + count) - scores);
}

// How often the guesser is right when it claims a chance: it claims too much, and more so when
// it goes on from its own guess. Logistic fit over the 6 guesses at every position of 6 answers
// of 100 tokens, checked each time on the answer left out.
// `shift` is what the answer itself has taught so far.
inline double GetRealChance(float claimed, bool first, double shift = 0)
{
	double p = std::clamp((double)claimed, 1e-4, 0.99999);
	return 1 / (1 + std::exp(0.374 + (first ? 0 : 0.658) - 0.576 * std::log(p / (1 - p)) - shift));
}

// The law is right on average, and each text is a little easier or harder to guess than that. Every
// guess that shows right or wrong moves the shift, less and less. It starts at 0 with the weight of a
// spread of 0.5 between texts (judged with these numbers frozen on 49 texts).
struct AnswerShift
{
	double value = 0;
	double weight = 4;
};

inline void LearnGuess(AnswerShift& shift, float claimed, bool first, bool right)
{
	double chance = GetRealChance(claimed, first, shift.value);
	shift.weight += chance * (1 - chance);
	shift.value += (right - chance) / shift.weight;
}

inline bool RunPredict(RunState& run, const std::vector<int32_t>& prompt, const PredictOptions& options, Guesser* guesser, PredictResult& result, std::string& error, const std::function<void(const PredictRound&)>& progress = nullptr, const std::function<void(uint32_t)>& promptProgress = nullptr, const std::function<void()>& firstToken = nullptr)
{
	const ModelConfig& c = run.model->config;
	uint32_t wide = GetWideDim(c);
	std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
	BlockWork work;
	work.asked = &asked;
	ExpertStream stream;
	work.stream = &stream;
	if (options.blockDone)
		work.blockDone = [&](uint32_t layer) { options.blockDone(work, layer); };
#ifdef __GLIBC__
	// The lists of a layer have the sizes of the layer before: keep the memory, do not give it back.
	mallopt(M_MMAP_THRESHOLD, 1 << 30);
	mallopt(M_TRIM_THRESHOLD, INT32_MAX);
#endif
	bool guessing = guesser && options.most > 0, wideGuesser = guessing && guesser->wide;
	std::vector<float> logits, hidden, pendingHidden;
	std::vector<int32_t> pendingTokens;
	result = PredictResult{};

	double begin = GetSeconds();
	auto diskBytes = [&]() -> uint64_t { return options.collectDiagnostics ? GetDiskBytes() : 0; };
	uint64_t diskBefore = diskBytes();
	uint32_t count = (uint32_t)prompt.size(), start = 0;
	std::vector<BlockMark> marks;
	std::vector<BlockTail> tails;
	// A kept reading is of the untouched model: with something plugged it is neither used nor made.
	ReadingStore* readings = run.touched || ChangesWords(run.sockets) ? nullptr : options.readings;
	if (readings)
	{
		AttentionState* attention = guessing ? guesser->attention : nullptr;
		start = LoadReading(*readings, run, attention, prompt, pendingHidden);
		if (start && attention)
			guesser->resume(start - 1);
		if (!guessing)
			pendingHidden.clear();
		for (uint32_t position : PickMarks(start, count))
		{
			marks.emplace_back();
			marks.back().position = position;
		}
		StartTails(tails, marks, readings->known, start, c);
		work.marks = &marks;
		work.tails = &tails;
	}
	FetchCommon(*run.model, count - start >= g_streamFrom ? 0 : -1);
	for (uint32_t at = start; at < count; at += options.promptBlock)
	{
		uint32_t size = std::min(options.promptBlock, count - at), told = 0;
		// A long block tells its progress as if the tokens came one after the other.
		if (promptProgress)
			work.layerDone = [&, at, size](uint32_t layers)
			{
				uint32_t now = (uint32_t)((uint64_t)size * layers / c.layers);
				if (now > told)
					promptProgress(at + now);
				told = now;
			};
		bool last = at + size == count;
		if (last)
		{
			result.promptLayers.resize(c.layers);
			work.layers = &result.promptLayers;
		}
		if (!RunBlock(run, work, prompt.data() + at, size, last ? size - 1 : size, last ? &logits : nullptr, wideGuesser ? &hidden : nullptr, nullptr, error))
		{
			CloseStream(stream);
			return false;
		}
		if (wideGuesser)
			pendingHidden.insert(pendingHidden.end(), hidden.begin(), hidden.end());
	}
	work.marks = nullptr;
	work.tails = nullptr;
	work.layers = nullptr;
	work.layerDone = nullptr;
	work.stream = nullptr;
	CloseStream(stream);
	result.promptGuessed = stream.guessed;
	result.promptRight = stream.right;
	result.promptScores = logits;
	if (options.probe)
	{
		result.layers = result.promptLayers;
		work.layers = &result.layers;
		if (options.keep)
			options.keep(result.layers, logits.data());
	}
	pendingTokens.assign(prompt.begin() + std::max(1u, start), prompt.end());
	int32_t next = FindBest(logits.data(), c.vocab);
	auto emit = [&](int32_t token, const float* scores)
	{
		result.finite = result.finite && std::all_of(scores, scores + c.vocab, [](float x) { return std::isfinite(x); });
		result.tokens.push_back(token);
		if (options.collectDiagnostics)
			result.marks.push_back(HashScores(scores, c.vocab));
		result.stopped = std::find(options.stops.begin(), options.stops.end(), token) != options.stops.end();
	};
	emit(next, logits.data());
	pendingTokens.push_back(next);
	result.promptSeconds = GetSeconds() - begin;
	std::copy_n(work.parts, (size_t)PART_COUNT, result.promptParts);
	result.promptDisk = diskBytes() - diskBefore;
	result.promptExperts = work.expertsRead;
	if (firstToken && result.finite)
		firstToken();

	BlockUndo undo;
	std::mt19937 random(5);
	double debt = 0;
	AnswerShift shift;
	size_t resume = 0; // No guessing before this many tokens.
	while (!result.stopped && result.finite && result.tokens.size() < options.generate)
	{
		PredictRound round;
		begin = GetSeconds();
		uint64_t disk = diskBytes();
		std::vector<int32_t> block = { next };
		std::vector<float> chances;
		std::vector<std::pair<int32_t, float>> asked; // Every guess of the round and what the guesser claimed.
		uint32_t room = std::min<uint32_t>(options.most, options.generate - (uint32_t)result.tokens.size() - 1);
		bool data = options.probe || options.randomGuesses;
		if (guessing && room > 0 && (data || result.tokens.size() >= resume))
		{
			double check = data ? -1 : options.check, ask = data ? -1 : options.ask;
			if (options.randomGuesses)
				room = std::min(room, (uint32_t)(random() % (options.most + 1)));
			int32_t guess;
			float chance;
			guesser->start(pendingTokens.data(), pendingHidden.data(), (uint32_t)pendingTokens.size(), guess, chance);
			pendingTokens.clear();
			pendingHidden.clear();
			round.calls = 1;
			asked.push_back({ guess, chance });
			for (double line = GetRealChance(chance, true, shift.value); line > check; line *= GetRealChance(chance, false, shift.value))
			{
				if (data)
				{
					round.line.push_back({ guess, chance });
					if (guesser->runnerUp)
						round.runnersUp.push_back(*guesser->runnerUp);
				}
				if (options.probe && round.line.size() >= options.most)
					break;
				if (!options.probe && room > 0)
				{
					block.push_back(guess);
					chances.push_back(chance);
				}
				if (!options.probe && (block.size() > room || line <= ask))
					break;
				guesser->follow(guess, guess, chance);
				asked.push_back({ guess, chance });
				round.calls++;
			}
		}
		round.guesses = (uint32_t)block.size() - 1;
		round.guessSeconds = GetSeconds() - begin;
		round.guessDiskBytes = diskBytes() - disk;
		disk += round.guessDiskBytes;
		work.expertsRead = 0;
		if (!RunBlock(run, work, block.data(), (uint32_t)block.size(), 0, &logits, wideGuesser ? &hidden : nullptr, round.guesses ? &undo : nullptr, error))
			return false;
		if (options.probe && options.keep)
			options.keep(result.layers, logits.data());
		size_t before = result.tokens.size();
		for (uint32_t i = 0;; i++)
		{
			const float* scores = logits.data() + (size_t)i * c.vocab;
			next = FindBest(scores, c.vocab);
			emit(next, scores);
			bool right = i < round.guesses && block[i + 1] == next;
			if (i < round.guesses)
				result.chances.push_back({ chances[i], right });
			if (guessing)
				pendingTokens.push_back(next);
			if (!right || result.stopped)
			{
				round.accepted = i;
				break;
			}
		}
		// The first guess shows right or wrong even if it was not checked; the others, up to the first wrong one.
		for (size_t i = 0; options.learn && !data && i < std::min<size_t>({ asked.size(), std::max(1u, round.guesses), round.accepted + 1u }); i++)
			LearnGuess(shift, asked[i].second, i == 0, asked[i].first == result.tokens[before + i]);
		if (!data)
			round.line = asked;
		KeepTokens(run, undo, round.guesses ? round.accepted + 1 : UINT32_MAX);
		if (wideGuesser)
			pendingHidden.insert(pendingHidden.end(), hidden.begin(), hidden.begin() + (size_t)(round.accepted + 1) * wide);
		debt = std::max(0.0, debt + CHECK_COST * round.guesses + (guesser ? guesser->callCost : 0) * round.calls - round.accepted);
		if (debt >= GUARD_DEBT)
		{
			resume = result.tokens.size() + ((size_t)GUARD_PAUSE << std::min(result.pauses++, 20u));
			debt = 0;
		}
		round.seconds = GetSeconds() - begin;
		round.experts = work.expertsRead;
		round.diskBytes = diskBytes() - disk;
		result.rounds.push_back(round);
		if (progress)
			progress(round);
	}
	for (int i = 0; i < PART_COUNT; i++)
		result.answerParts[i] = work.parts[i] - result.promptParts[i];
	result.shift = shift.value;
	if (readings && !run.touched)
		SaveReading(*readings, run, guessing ? guesser->attention : nullptr, prompt, marks, tails); // The answer is already out.
	return true;
}
