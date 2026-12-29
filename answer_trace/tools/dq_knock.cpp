// Tests the two traces of one answer by taking pieces out. Disk and CPU only.
//
// dq_knock MODEL.gguf TOKENS.txt --seed N [--mode decode|fast|float32] [--least 0.5] [--all] [--origin] [--any-shape]
//   --least    a text whose first two words are closer than this is barred: nothing else runs
//   --all      also takes out every piece of the last word, one at a time
//   --origin   also takes out the pieces of earlier words that level 2 points to
//
// Lines: start (or barred), path x2, answer, piece (all, with both credits), list, knock, end.

#include <chrono>
#include <cstring>
#include <map>

#include "../src/KnockTest.h"

using Clock = std::chrono::steady_clock;

inline double GetSeconds(Clock::time_point start)
{
	return std::chrono::duration<double>(Clock::now() - start).count();
}

// Runs the text again from the first knocked word, with everything after it free.
inline bool KnockEarlier(const Model& model, const std::map<uint32_t, RunState>& states, const std::vector<WordRecord>& words, const std::vector<Candidate>& pieces, uint32_t a, uint32_t b, KnockResult& result, std::string& error)
{
	std::map<uint32_t, std::vector<Candidate>> byWord;
	for (const Candidate& piece : pieces)
		byWord[piece.word].push_back(piece);
	RunState run = states.at(byWord.begin()->first);
	std::vector<float> logits;
	result = KnockResult{};
	for (uint32_t t = byWord.begin()->first; t < words.size(); t++)
	{
		std::vector<float>* out = t + 1 == words.size() ? &logits : nullptr;
		bool ok = byWord.count(t) ? StepWithout(run, nullptr, words[t], MakeKnocks(byWord[t], 1), out, nullptr, result, error) : StepToken(run, words[t].token, out, nullptr, error);
		if (!ok)
			return false;
	}
	(void)model;
	ReadScores(result, logits, a, b);
	return true;
}

inline bool TestOrigin(const Model& model, Storage storage, const std::vector<WordRecord>& words, const PathTrace& path, const std::vector<float>& residual, const std::vector<float>& logits, uint32_t a, uint32_t b, std::mt19937& random, std::string& error)
{
	std::map<std::string, double> credits;
	auto getKey = [](PieceKind kind, int layer, uint32_t word, uint32_t index) { return std::to_string(kind) + " " + std::to_string(layer) + " " + std::to_string(word) + " " + std::to_string(index); };
	for (const PathPiece& piece : path.pieces)
		credits[getKey(piece.kind, piece.layer, piece.word, piece.index)] = piece.credit;
	std::vector<Candidate> pool;
	for (uint32_t t = 0; t + 1 < words.size(); t++)
	{
		RunState view; // Level 1 only for the sizes of the writes.
		StepTrace step = words[t].step;
		MemoryProbe probe = words[t].probe;
		view.model = &model;
		view.storage = storage;
		view.trace = &step;
		view.probe = &probe;
		AnswerTrace sizes;
		if (!TraceAnswer(sizes, view, words[t].token, residual, logits, a, b, nullptr, error))
			return false;
		for (const Piece& piece : sizes.pieces)
			if (piece.kind != PIECE_ENTRY && piece.kind != PIECE_PLE)
				pool.push_back({ piece.kind, piece.layer, t, piece.index, piece.size, credits[getKey(piece.kind, piece.layer, t, piece.index)] });
	}
	std::vector<std::vector<Candidate>> sets = { TakeLargest(pool, 8) };
	if (sets[0].empty())
		return true;
	std::vector<Draw> draws;
	for (int i = 0; i < 5; i++)
	{
		draws.push_back(DrawLike(sets[0], pool, model.config.layers, random));
		sets.push_back(draws.back().pieces);
	}
	std::map<uint32_t, RunState> states; // Only of the words where a set begins.
	for (const std::vector<Candidate>& set : sets)
		if (!set.empty())
			states[std::min_element(set.begin(), set.end(), [](const Candidate& x, const Candidate& y) { return x.word < y.word; })->word];
	RunState run;
	StartRun(run, model, storage, (uint32_t)words.size());
	for (uint32_t t = 0; t < words.size() && t <= states.rbegin()->first; t++)
	{
		if (states.count(t))
			states[t] = run;
		if (!StepToken(run, words[t].token, nullptr, nullptr, error))
			return false;
	}
	PrintLine("{\"event\":\"list\",\"list\":\"origin\",\"pieces\":" + WriteCandidates(sets[0]) + "}");
	for (size_t i = 0; i < sets.size(); i++)
	{
		KnockResult result;
		if (sets[i].empty())
			continue;
		if (i > 0)
			PrintLine("{\"event\":\"draw\",\"list\":\"origin\",\"number\":" + std::to_string(i - 1) + ",\"far_sizes\":" + std::to_string(draws[i - 1].farSizes) + ",\"missing\":" + std::to_string(draws[i - 1].missing) + ",\"pieces\":" + WriteCandidates(sets[i]) + "}");
		if (!KnockEarlier(model, states, words, sets[i], a, b, result, error))
			return false;
		PrintKnock("origin", i ? "draw" : "together", i ? (int)i - 1 : 0, 1, GetTotalSize(sets[i]), result);
	}
	return true;
}

int main(int argc, char** argv)
{
	std::vector<std::string> plain;
	std::string mode = "decode", error;
	bool anyShape = false, all = false, origin = false;
	double least = 0.5;
	long seed = -1;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--any-shape")
			anyShape = true;
		else if (name == "--all")
			all = true;
		else if (name == "--origin")
			origin = true;
		else if (name == "--mode" && i + 1 < argc)
			mode = argv[++i];
		else if (name == "--least" && i + 1 < argc)
			least = atof(argv[++i]);
		else if (name == "--seed" && i + 1 < argc)
			seed = atol(argv[++i]);
		else
			plain.push_back(name);
	}
	if (plain.size() != 2 || seed < 0 || (mode != "decode" && mode != "fast" && mode != "float32"))
		return PrintError("usage: dq_knock MODEL.gguf TOKENS.txt --seed N [--mode decode|fast|float32] [--least 0.5] [--all] [--origin]");
#ifdef DQ_FAST_MATVEC
	g_fastMatVec = mode == "fast";
#else
	if (mode == "fast")
		return PrintError("this program was built without the fast mode");
#endif
	std::vector<int32_t> tokens;
	Model model;
	if (!ReadTokens(plain[1], tokens, error) || !OpenModel(plain[0], anyShape, model, error))
		return PrintError(error);
	if (tokens.empty())
		return PrintError("no words");
	const ModelConfig& c = model.config;
	Storage storage = mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;

	Clock::time_point start = Clock::now();
	RunState run, before;
	std::vector<WordRecord> words(tokens.size());
	std::vector<float> logits, residual;
	StartRun(run, model, storage, (uint32_t)tokens.size());
	for (size_t t = 0; t < tokens.size(); t++)
	{
		bool last = t + 1 == tokens.size();
		run.trace = nullptr;
		run.probe = nullptr;
		if (last)
			before = run;
		words[t].probe.layers.resize(c.layers);
		run.trace = &words[t].step;
		run.probe = &words[t].probe;
		if (!StepToken(run, tokens[t], last ? &logits : nullptr, last ? &residual : nullptr, error))
			return PrintError(error);
		IndexWord(words[t], model, tokens[t]);
	}
	double readSeconds = GetSeconds(start);
	uint32_t a = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin()), b = a == 0 ? 1 : 0;
	for (uint32_t i = 0; i < logits.size(); i++)
		if (i != a && logits[i] > logits[b])
			b = i;
	double margin = (double)logits[a] - (double)logits[b];
	bool barred = margin < least;
	PrintLine("{\"event\":\"" + std::string(barred ? "barred" : "start") + "\",\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) + ",\"margin\":" + WriteReal(margin) + ",\"words\":" + std::to_string(tokens.size())
		+ ",\"mode\":\"" + mode + "\",\"seed\":" + std::to_string(seed) + ",\"read_seconds\":" + WriteReal(readSeconds, 4) + "}");
	if (barred)
		return 0;

	AnswerTrace answer;
	if (!TraceAnswer(answer, run, tokens.back(), residual, logits, a, b, nullptr, error))
		return PrintError(error);
	PrintLine(WriteAnswer(answer) + "}");
	start = Clock::now();
	PathTrace paths[2];
	for (int h = 0; h < 2; h++)
	{
		PathWork work;
		work.halves = h == 1;
		if (!TracePath(paths[h], work, run, words, residual, logits, a, b, error))
			return PrintError(error);
		PrintLine(WritePath(paths[h], work.halves) + "}");
	}
	double pathSeconds = GetSeconds(start);

	std::vector<Candidate> pools[3]; // Level 1, level 2, size alone.
	auto getCredit = [&](const PathTrace& path, const Piece& piece)
	{
		for (const PathPiece& other : path.pieces)
			if (other.word + 1 == words.size() && other.kind == piece.kind && other.layer == piece.layer && other.index == piece.index)
				return other.credit;
		return 0.0; // The entry word is not one of the path's pieces.
	};
	uint32_t last = (uint32_t)words.size() - 1;
	std::vector<Candidate> everyone;
	for (const Piece& piece : answer.pieces)
	{
		double held = getCredit(paths[0], piece), halves = getCredit(paths[1], piece);
		Candidate candidate = { piece.kind, piece.layer, last, piece.index, piece.size, 0 };
		PrintLine("{\"event\":\"piece\",\"kind\":\"" + std::string(PIECE_NAMES[piece.kind]) + "\",\"layer\":" + std::to_string(piece.layer) + ",\"index\":" + std::to_string(piece.index) + ",\"size\":" + WriteReal(piece.size, 6)
			+ ",\"direct\":" + WriteReal(piece.credit) + ",\"path\":" + WriteReal(held) + ",\"halves\":" + WriteReal(halves) + "}");
		everyone.push_back(candidate);
		if (piece.kind == PIECE_ENTRY || piece.kind == PIECE_PLE)
			continue;
		const double scores[3] = { piece.credit, held, piece.size };
		for (int i = 0; i < 3; i++)
		{
			candidate.score = scores[i];
			pools[i].push_back(candidate);
		}
	}
	// Nearly all of the path's strength is in words before the last: how much, by word.
	std::vector<double> strength(words.size(), 0.0);
	for (const PathPiece& piece : paths[0].pieces)
		strength[piece.word] += std::fabs(piece.credit);
	PrintLine("{\"event\":\"strength\",\"words\":" + WriteReals(strength.data(), strength.size(), 6) + "}");

	KnockWork work;
	work.before = &before;
	work.scratch = before;
	work.word = &words.back();
	work.a = a;
	work.b = b;
	std::mt19937 random((uint32_t)seed);
	start = Clock::now();
	KnockResult result;
	if (!KnockLast(work, { { PIECE_SHARED, 0, 0, 0.0 } }, result, error)) // Nothing taken out: must be the same margin.
		return PrintError(error);
	PrintKnock("none", "zero", 0, 0, 0, result);
	const char* names[3] = { "direct", "path", "size" };
	for (int i = 0; i < 3; i++)
		if (!TestList(work, names[i], TakeLargest(pools[i], 8), pools[i], random, error))
			return PrintError(error);
	double listSeconds = GetSeconds(start);
	start = Clock::now();
	if (all)
		for (size_t i = 0; i < everyone.size(); i++)
		{
			if (!KnockLast(work, MakeKnocks({ everyone[i] }, 1), result, error))
				return PrintError(error);
			PrintKnock("all", "alone", (int)i, 1, everyone[i].size, result);
		}
	double allSeconds = GetSeconds(start);
	start = Clock::now();
	if (origin && !TestOrigin(model, storage, words, paths[0], residual, logits, a, b, random, error))
		return PrintError(error);
	PrintLine("{\"event\":\"end\",\"path_seconds\":" + WriteReal(pathSeconds, 4) + ",\"list_seconds\":" + WriteReal(listSeconds, 4) + ",\"all_seconds\":" + WriteReal(allSeconds, 4) + ",\"origin_seconds\":" + WriteReal(GetSeconds(start), 4) + "}");
	CloseModel(model);
	return 0;
}
