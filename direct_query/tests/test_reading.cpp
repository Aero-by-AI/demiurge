// Reading.h: going on from a kept reading against reading everything, bit by bit.
//
// test_reading MODEL TOKENS.txt FOLDER float32|decode [--real] [--control]
//   FOLDER must be empty. The guesser of the test keeps keys of its own, so its part of the file is checked too.
//   --control: one memory changes after the load; the test must see it

#include <cstdio>
#include <fstream>
#include <random>

#include "Compare.h"
#include "../src/Predict.h"

struct Answer
{
	RunState run;
	AttentionState attention; // Of the test's guesser.
	PredictResult result;
	ReadingStore store;
	uint32_t resumed = 0;
};

static uint32_t g_vocab, g_wide, g_row, g_index;

static void FillRows(const RunState& run, AttentionState& state, const int32_t* tokens, const float* hidden, uint32_t count)
{
	const ModelConfig& c = run.model->config;
	size_t row = (size_t)c.kvHeads * c.headDim;
	for (uint32_t t = 0; t < count; t++)
	{
		for (size_t i = 0; i < row; i++)
		{
			state.keys.push_back(RoundHalf(hidden[t * g_wide + i % g_wide]));
			state.values.push_back(RoundHalf((float)tokens[t] / 256));
		}
		for (uint32_t i = 0; i < c.indexDim; i++)
			state.indexKeys.push_back(hidden[t * g_wide + i % g_wide] * 3);
	}
	uint32_t layer = 0;
	while (run.model->layers[layer].linear)
		layer++;
	PoolIndexBlocks(run, run.model->layers[layer], state, (uint32_t)(state.past.size() + state.keys.size() / row) / c.blockSize);
}

static bool RunAnswer(Answer& a, const Model& model, Storage storage, const std::vector<int32_t>& prompt, const std::string& folder, uint32_t generate, uint32_t block, bool guess, uint64_t key, std::string& error)
{
	StartRun(a.run, model, storage, (uint32_t)prompt.size() + generate + 8);
	a.store.folder = folder;
	a.store.key = key;
	PredictOptions options;
	options.generate = generate;
	options.promptBlock = block;
	options.most = 2;
	options.check = options.ask = 0.1;
	options.readings = folder.empty() ? nullptr : &a.store;
	Guesser guesser;
	guesser.attention = &a.attention;
	guesser.resume = [&](uint32_t position) { a.resumed = position; };
	guesser.start = [&](const int32_t* last, const float* hidden, uint32_t count, int32_t& guess, float& chance)
	{
		FillRows(a.run, a.attention, last, hidden, count);
		guess = (last[count - 1] * 7 + 1) % (int32_t)g_vocab;
		chance = 0.9f;
	};
	guesser.follow = [&](int32_t token, int32_t& guess, float& chance) { guess = (token * 5 + 3) % (int32_t)g_vocab; chance = 0.9f; };
	return RunPredict(a.run, prompt, options, guess ? &guesser : nullptr, a.result, error);
}

// Every key and value, from a file or not; the index keys from `from` on: the others are gone, their blocks are not.
static std::vector<float> ListPast(const AttentionState& state, int what, uint32_t begin = 0)
{
	std::vector<float> list, room(g_row);
	uint32_t count = (uint32_t)(state.past.size() + state.keys.size() / g_row);
	for (uint32_t p = begin; p < count; p++)
	{
		const float* from = what == 2 ? GetIndexKey(state, p, g_index) : GetPast(state, what == 1, p, g_row, 0, g_row, room.data());
		list.insert(list.end(), from, from + (what == 2 ? g_index : g_row));
	}
	return list;
}

// PackSteps and AddSteps must give back any float from any other.
static void CheckSteps(CompareCount& count)
{
	std::mt19937 random(11);
	const uint32_t special[] = { 0, 0x80000000u, 1, 0x80000001u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffffffffu, 0x7fffffffu, 0x3f800000u };
	for (uint32_t round = 0; round < 4000; round++)
	{
		uint32_t dim = 1 + random() % 130, near = random() % 33;
		std::vector<float> truth(dim), made(dim);
		for (uint32_t i = 0; i < dim; i++)
		{
			uint32_t a = random() % 8 ? (uint32_t)random() : special[random() % 10];
			made[i] = std::bit_cast<float>(a);
			uint32_t far = near == 32 ? (uint32_t)random() : (uint32_t)random() & ((1u << near) - 1);
			truth[i] = random() % 2 ? GetAtPlace(GetPlace(made[i]) + far) : GetAtPlace(GetPlace(made[i]) - far);
		}
		std::vector<uint8_t> bytes;
		PackSteps(bytes, truth.data(), made.data(), dim);
		ReadingCursor cursor = { bytes.data(), bytes.data() + bytes.size() };
		AddSteps(cursor, made.data(), dim);
		count.compared += dim;
		count.different += !cursor.ok || cursor.at != cursor.end || memcmp(truth.data(), made.data(), dim * 4) != 0;
		ReadingCursor cut = { bytes.data(), bytes.data() + bytes.size() - 1 };
		AddSteps(cut, made.data(), dim);
		count.different += cut.ok;
	}
}

static void CompareAttention(CompareCount& count, const std::string& p, const AttentionState& x, const AttentionState& y)
{
	count.different += x.blocks != y.blocks;
	{
		std::vector<float> a = ListPast(x, 0), b = ListPast(y, 0);
		CompareFloats(count, p + " keys", a.data(), a.size(), b.data(), b.size());
	}
	{
		std::vector<float> a = ListPast(x, 1), b = ListPast(y, 1);
		CompareFloats(count, p + " values", a.data(), a.size(), b.data(), b.size());
	}
	{
		uint32_t begin = std::max(x.indexFrom, y.indexFrom);
		std::vector<float> a = ListPast(x, 2, begin), b = ListPast(y, 2, begin);
		CompareFloats(count, p + " index keys", a.data(), a.size(), b.data(), b.size());
	}
	CompareFloats(count, p + " block keys", x.blockKeys.data(), x.blockKeys.size(), y.blockKeys.data(), y.blockKeys.size());
}

// The state after the whole answer, the answer and what the guesser saw.
static void CompareAnswers(CompareCount& count, const std::string& where, const Answer& a, const Answer& b)
{
	count.different += a.result.tokens != b.result.tokens || a.result.marks != b.result.marks || a.result.rounds.size() != b.result.rounds.size();
	count.different += a.run.position != b.run.position || a.run.pleNext != b.run.pleNext || memcmp(&a.run.ngram, &b.run.ngram, sizeof(a.run.ngram)) != 0;
	CompareFloats(count, where + " ple", a.run.pleHistory.data(), a.run.pleHistory.size(), b.run.pleHistory.data(), b.run.pleHistory.size());
	for (size_t i = 0; i < a.run.linear.size(); i++)
	{
		std::string p = where + " layer " + std::to_string(i);
		CompareFloats(count, p + " conv", a.run.linear[i].conv.data(), a.run.linear[i].conv.size(), b.run.linear[i].conv.data(), b.run.linear[i].conv.size());
		CompareFloats(count, p + " memory", a.run.linear[i].memory.data(), a.run.linear[i].memory.size(), b.run.linear[i].memory.data(), b.run.linear[i].memory.size());
		CompareAttention(count, p, a.run.attention[i], b.run.attention[i]);
	}
	CompareAttention(count, where + " guesser", a.attention, b.attention);
}

int main(int argc, char** argv)
{
	if (argc < 5)
		return 2;
	bool real = false, control = false;
	for (int i = 5; i < argc; i++)
	{
		real = real || std::string(argv[i]) == "--real";
		control = control || std::string(argv[i]) == "--control";
	}
	std::string folder = argv[3], error;
	Storage storage = std::string(argv[4]) == "decode" ? STORAGE_DECODE : STORAGE_FLOAT32;
	Model model;
	if (!OpenModel(argv[1], !real, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	g_vocab = model.config.vocab;
	g_wide = GetWideDim(model.config);
	g_row = model.config.kvHeads * model.config.headDim;
	g_index = model.config.indexDim;
	g_fastMatVec = real;
	g_streamFrom = 5;
	std::vector<int32_t> tokens;
	std::ifstream list(argv[2]);
	for (int32_t token; list >> token;)
		tokens.push_back(token);
	std::mt19937 random(3);
	while (tokens.size() < 2500)
		tokens.push_back(real ? tokens[random() % tokens.size()] : (int32_t)(random() % g_vocab));

	CompareCount count;
	CheckSteps(count);
	uint32_t runs = 0, generate = real ? 4 : 12;
	std::string reused;
	auto check = [&](const std::string& name, const std::vector<int32_t>& prompt, uint32_t block, bool guess, uint64_t key, uint32_t expected, bool spoil = false)
	{
		Answer whole, kept;
		if (!RunAnswer(whole, model, storage, prompt, "", generate, block, guess, 0, error) || !RunAnswer(kept, model, storage, prompt, folder, generate, block, guess, key, error))
		{
			printf("%s: %s\n", name.c_str(), error.c_str());
			exit(2);
		}
		if (spoil)
			for (LinearState& state : kept.run.linear)
				if (!state.memory.empty())
				{
					state.memory[0] += 1;
					break;
				}
		CompareAnswers(count, name, whole, kept);
		if (kept.store.reused != expected || (guess && expected && kept.resumed != expected - 1) || !kept.store.problem.empty())
		{
			printf("%s: %u tokens reused, %u expected %s\n", name.c_str(), kept.store.reused, expected, kept.store.problem.c_str());
			count.different++;
		}
		reused += (runs++ ? ", " : "") + name + " " + std::to_string(kept.store.reused);
	};
	std::vector<int32_t> text(tokens.begin(), tokens.begin() + 300), longer = text, other = text, tail = text, early = text;
	longer.insert(longer.end(), tokens.begin() + 300, tokens.begin() + 400);
	other[299] = (other[299] + 1) % (int32_t)g_vocab;     // Only the last token changes.
	tail[290] = (tail[290] + 1) % (int32_t)g_vocab;       // Changes inside the last 16.
	tail.resize(330, 1);
	early[100] = (early[100] + 1) % (int32_t)g_vocab;     // Changes before any kept memory.
	uint32_t block = 128; // The prompt goes in pieces, and the memories fall inside them.
	check("first", text, block, true, 1, 0);
	check("again", text, block, true, 1, 299, control);
	// Long enough to start in the middle of the text and need the steps.
	std::vector<int32_t> book(tokens.begin(), tokens.begin() + 1100), more(tokens.begin(), tokens.begin() + 1300), back = book;
	// Long enough for a mark far from the others, with a window of its own.
	std::vector<int32_t> novel(tokens.begin(), tokens.begin() + 2300), middle = novel, end = novel, next;
	middle[1500] = (middle[1500] + 1) % (int32_t)g_vocab;
	end[2200] = (end[2200] + 1) % (int32_t)g_vocab;
	if (control && real)
	{
		check("novel", novel, 4096, true, 5, 0);
		check("novel, middle changed", middle, 4096, true, 5, 1276);
	}
	if (!control)
	{
		check("whole block", text, 4096, true, 1, 299);
		check("longer", longer, block, true, 1, 299);
		check("longer again", longer, block, true, 1, 399);
		check("last token", other, block, true, 1, 299);
		check("tail", tail, block, true, 1, 284);
		check("early", early, block, true, 1, 0);
		check("other key", text, block, true, 2, 0);
		check("no guesser", text, block, false, 3, 0);
		check("no guesser again", text, block, false, 3, 299);
		// Then the text goes on from there.
		back[900] = (back[900] + 1) % (int32_t)g_vocab;
		check("long", book, block, true, 4, 0);
		check("long again", book, 4096, true, 4, 1099);
		check("long, changed", back, block, true, 4, 844);
		check("long, more", more, block, true, 4, 1099);
		check("long, more again", more, block, true, 4, 1299);
		check("novel", novel, block, true, 5, 0);
		check("novel again", novel, 4096, true, 5, 2299);
		check("novel, end changed", end, block, true, 5, 2044);
		// Goes on from the far mark, and leaves a far window that begins in the inputs that came with it.
		next = middle;
		next.insert(next.end(), tokens.begin() + 2300, tokens.begin() + 2400);
		check("novel, middle changed", next, block, true, 5, 1276);
		next[1450] = (next[1450] + 1) % (int32_t)g_vocab;
		check("novel, middle changed twice", next, 4096, true, 5, 1376);
		// A conversation: every turn goes on from the one before, points to its files and writes only what is new.
		std::vector<int32_t> talk(tokens.begin(), tokens.begin() + 700), last;
		auto size = [&](uint64_t key, const std::vector<int32_t>& prompt)
		{
			ReadingStore store;
			store.folder = folder;
			store.key = key;
			std::error_code failed;
			uint64_t bytes = std::filesystem::file_size(GetReadingPath(store, HashBytes(prompt.data(), prompt.size() * 4), ".reading"), failed);
			return failed ? 0 : bytes;
		};
		check("talk", talk, block, true, 6, 0);
		std::vector<std::vector<int32_t>> turns = { talk };
		for (uint32_t turn = 1; turn <= 8; turn++)
		{
			uint32_t before = (uint32_t)talk.size();
			talk.insert(talk.end(), tokens.begin() + 700 + turn * 150, tokens.begin() + 850 + turn * 150);
			check("turn " + std::to_string(turn), talk, turn % 2 ? block : 4096, true, 6, before - 1);
			turns.push_back(talk);
			if (size(6, talk) == 0 || size(6, talk) * 2 > size(6, turns[0]) * 3)
			{
				printf("turn %u: %llu bytes, the first text has %llu\n", turn, (unsigned long long)size(6, talk), (unsigned long long)size(6, turns[0]));
				count.different++;
			}
		}
		check("whole talk again", talk, block, true, 6, (uint32_t)talk.size() - 1);
		// Another way from the middle of it: both go on sharing the beginning.
		last = turns[4];
		last.insert(last.end(), tokens.begin(), tokens.begin() + 120);
		check("other turn", last, block, true, 6, (uint32_t)turns[4].size() - 1);
		check("first way again", talk, block, true, 6, (uint32_t)talk.size() - 1);
		// A file in the middle is lost: what points to it is of no use, and what came before it still is.
		{
			ReadingStore store;
			store.folder = folder;
			store.key = 6;
			std::filesystem::remove(GetReadingPath(store, HashBytes(turns[3].data(), turns[3].size() * 4), ".reading"));
		}
		check("turn 3 lost", talk, block, true, 6, (uint32_t)turns[2].size() - 1);
		check("written again", talk, block, true, 6, (uint32_t)talk.size() - 1);
		// Turn 3 comes back in another way, all in one file or from other files: old addresses must not take it for the old one.
		check("turn 3 again", turns[3], block, true, 6, (uint32_t)turns[2].size() - 1);
		check("turn 5 after it", turns[5], block, true, 6, (uint32_t)turns[5].size() - 1);
		// A damaged file is as good as none, and the next answer writes it again.
		for (uint32_t place : { 25, 50, 75, 100 }) // In the keys, the inputs and the last mark, the one in use.
		{
			for (const auto& entry : std::filesystem::directory_iterator(folder))
			{
				uint64_t at = place == 100 ? entry.file_size() - 100 : entry.file_size() * place / 100;
				std::fstream file(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
				file.seekg(at);
				char byte = (char)file.get();
				file.seekp(at);
				file.put((char)(byte ^ 16));
			}
			std::string where = std::to_string(place) + "%";
			check("damaged at " + where, text, block, false, 3, 0);
			check("written again", text, block, false, 3, 299);
		}
	}
	std::string name = argv[1];
	printf("READING%s\t%s\t%s\t%u answers\tcompared %llu\tDIFFERENT %llu\n\ttokens not read again: %s\n", control ? " control" : "", name.substr(name.find_last_of("/\\") + 1).c_str(), argv[4], runs, (unsigned long long)count.compared, (unsigned long long)count.different, reused.c_str());
	if (!count.first.empty())
		printf("\tfirst: %s\n", count.first.c_str());
	return control ? (count.different ? 0 : 1) : (count.different ? 1 : 0);
}
