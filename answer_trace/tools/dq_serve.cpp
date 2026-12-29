// Keeps a model open and a text read, and answers questions about its next word. Disk and CPU only.
//
// dq_serve MODEL.gguf [--mode decode|fast|float32] [--block N] [--any-shape]
// One order per line of stdin:
//   read ID ID ...                          reads a text; the same text again costs nothing
//   trace A B TOP                           both levels for word A against B; -1 -1: the first and the second choice. TOP 0: every piece
//   test A B SEED KIND:LAYER:INDEX ...      takes these pieces out of the last word: together, alone, alone with the push of all, and 5 draws
// Lines: {"event":"ready"} once; then, for each order, its events and {"event":"done"}, or {"event":"error"}: the next order still works.

#include <iostream>
#include <memory>
#include <sstream>

#include "../src/BlockRead.h"
#include "../src/KnockTest.h"

struct Serve
{
	Model model;
	Storage storage = STORAGE_DECODE;
	uint32_t block = 64;
	std::unique_ptr<RecordedText> text; // Null: nothing read yet.
	std::unique_ptr<PathTrace> path;    // Of the text, for the words a and b.
	uint32_t a = 0, b = 0;
};

// Bytes one word of a text takes, for texts of `words` words: its record and its keys and values.
inline uint64_t GetWordBytes(const ModelConfig& c, const std::vector<LayerWeights>& layers, uint64_t words)
{
	uint64_t values = GetWideDim(c), key = GetSsmKeyDim(c), value = GetSsmValueDim(c), read = (uint64_t)c.heads * c.headDim;
	for (const LayerWeights& layer : layers)
		values += 2 * GetWideDim(c) + 4 * c.hidden + 2 * c.streams + c.expertsUsed + (layer.linear ? 2 * key + 3 * value + 2 * c.ssmValueHeads : 2 * read + words * (c.heads + 1) + 2 * c.kvHeads * c.headDim);
	return values * sizeof(float);
}

inline std::string WriteChoices(const std::vector<float>& logits, size_t count)
{
	std::vector<uint32_t> order(logits.size());
	for (uint32_t i = 0; i < order.size(); i++)
		order[i] = i;
	count = std::min(count, order.size());
	std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](uint32_t x, uint32_t y) { return logits[x] != logits[y] ? logits[x] > logits[y] : x < y; });
	double best = logits[order[0]], total = 0;
	for (float value : logits)
		total += std::exp((double)value - best);
	std::string out = "[";
	for (size_t i = 0; i < count; i++)
		out += (i ? ",[" : "[") + std::to_string(order[i]) + "," + WriteReal(logits[order[i]]) + "," + WriteReal(std::exp((double)logits[order[i]] - best) / total, 5) + "]";
	return out + "]";
}

inline bool Read(Serve& serve, std::istringstream& words, std::string& error)
{
	std::vector<int32_t> tokens;
	for (int32_t token; words >> token;)
		tokens.push_back(token);
	if (tokens.empty() || !words.eof())
	{
		error = "read needs the ids of the words";
		return false;
	}
	bool again = serve.text && serve.text->tokens == tokens;
	if (!again)
	{
		serve.path.reset();
		serve.text.reset();
		auto text = std::make_unique<RecordedText>();
		if (!ReadRecorded(*text, serve.model, serve.storage, tokens, serve.block, true, error))
			return false;
		serve.text = std::move(text);
	}
	PrintLine("{\"event\":\"read\",\"words\":" + std::to_string(tokens.size()) + ",\"again\":" + (again ? "true" : "false") + ",\"seconds\":" + WriteReal(again ? 0 : serve.text->seconds, 4)
		+ ",\"record_mb\":" + WriteReal((double)GetRecordBytes(serve.text->words) / 1e6, 5) + ",\"choices\":" + WriteChoices(serve.text->logits, 10) + "}");
	return true;
}

// The two words of an order; both -1: the first and the second choice.
inline bool PickWords(const Serve& serve, std::istringstream& words, uint32_t& a, uint32_t& b, std::string& error)
{
	long first = 0, second = 0;
	if (!serve.text)
	{
		error = "no text was read";
		return false;
	}
	const std::vector<float>& logits = serve.text->logits;
	if (!(words >> first >> second) || (first < 0) != (second < 0) || first >= (long)logits.size() || second >= (long)logits.size() || (first >= 0 && first == second))
	{
		error = "needs two different words of the vocabulary, or -1 -1";
		return false;
	}
	if (first < 0)
	{
		first = std::max_element(logits.begin(), logits.end()) - logits.begin();
		second = first == 0 ? 1 : 0;
		for (size_t i = 0; i < logits.size(); i++)
			if ((long)i != first && logits[i] > logits[(size_t)second])
				second = (long)i;
	}
	a = (uint32_t)first;
	b = (uint32_t)second;
	return true;
}

inline bool Trace(Serve& serve, std::istringstream& words, std::string& error)
{
	uint32_t a = 0, b = 0;
	size_t top = 0;
	if (!PickWords(serve, words, a, b, error))
		return false;
	words >> top;
	RecordedText& text = *serve.text;
	auto start = std::chrono::steady_clock::now();
	AnswerTrace answer;
	if (!TraceAnswer(answer, text.run, text.tokens.back(), text.residual, text.logits, a, b, nullptr, error))
		return false;
	if (!serve.path || serve.a != a || serve.b != b)
	{
		auto path = std::make_unique<PathTrace>();
		PathWork work;
		serve.path.reset();
		if (!TracePath(*path, work, text.run, text.words, text.residual, text.logits, a, b, error))
			return false;
		serve.path = std::move(path);
		serve.a = a;
		serve.b = b;
	}
	const PathTrace& path = *serve.path;
	std::vector<double> strength(text.words.size(), 0.0);
	std::vector<const PathPiece*> order;
	for (const PathPiece& piece : path.pieces)
	{
		strength[piece.word] += std::fabs(piece.credit);
		order.push_back(&piece);
	}
	std::stable_sort(order.begin(), order.end(), [](const PathPiece* x, const PathPiece* y) { return std::fabs(x->credit) > std::fabs(y->credit); });
	if (top > 0 && order.size() > top)
		order.resize(top);
	uint32_t last = (uint32_t)text.words.size() - 1;
	for (const PathPiece* piece : order)
	{
		std::string direct;
		for (const Piece& other : answer.pieces)
			if (piece->word == last && other.kind == piece->kind && other.layer == piece->layer && other.index == piece->index)
				direct = ",\"direct\":" + WriteReal(other.credit) + ",\"size\":" + WriteReal(other.size, 6);
		PrintLine("{\"event\":\"trace_piece\",\"kind\":\"" + std::string(PIECE_NAMES[piece->kind]) + "\",\"layer\":" + std::to_string(piece->layer) + ",\"index\":" + std::to_string(piece->index)
			+ ",\"word\":" + std::to_string(piece->word) + ",\"path\":" + WriteReal(piece->credit) + direct + "}");
	}
	bool closed = std::fabs(answer.sum - answer.margin) <= GetAllowedGap(answer) && std::fabs(path.sum - path.margin) <= GetAllowedGap(path) && answer.routeMisses + path.routeMisses == 0;
	PrintLine("{\"event\":\"trace\",\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) + ",\"margin\":" + WriteReal(answer.margin) + ",\"closed\":" + (closed ? "true" : "false")
		+ ",\"direct_gap\":" + WriteReal(std::fabs(answer.sum - answer.margin), 4) + ",\"direct_allowed\":" + WriteReal(GetAllowedGap(answer), 4)
		+ ",\"path_gap\":" + WriteReal(std::fabs(path.sum - path.margin), 4) + ",\"path_allowed\":" + WriteReal(GetAllowedGap(path), 4) + ",\"pieces\":" + std::to_string(path.pieces.size())
		+ ",\"rounding\":" + WriteReal(path.inputs.sum + path.halves.sum, 6) + ",\"entries\":" + WriteReals(path.entries.data(), path.entries.size(), 6) + ",\"rows\":" + WriteReals(path.rows.data(), path.rows.size(), 6)
		+ ",\"strength\":" + WriteReals(strength.data(), strength.size(), 6) + ",\"seconds\":" + WriteReal(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 4) + "}");
	return true;
}

inline bool Test(Serve& serve, std::istringstream& words, std::string& error)
{
	uint32_t a = 0, b = 0, seed = 0;
	if (!PickWords(serve, words, a, b, error))
		return false;
	RecordedText& text = *serve.text;
	AnswerTrace answer; // For the sizes of the writes.
	if (!(words >> seed) || !TraceAnswer(answer, text.run, text.tokens.back(), text.residual, text.logits, a, b, nullptr, error))
	{
		error = error.empty() ? "test needs a seed" : error;
		return false;
	}
	std::vector<Candidate> pool, list;
	for (const Piece& piece : answer.pieces)
		if (piece.kind != PIECE_ENTRY && piece.kind != PIECE_PLE)
			pool.push_back({ piece.kind, piece.layer, (uint32_t)text.words.size() - 1, piece.index, piece.size, 0 });
	for (std::string name; words >> name;)
	{
		size_t first = name.find(':'), second = name.find(':', first + 1);
		const Candidate* found = nullptr;
		for (const Candidate& piece : pool)
			if (second != std::string::npos && name.substr(0, first) == PIECE_NAMES[piece.kind] && name.substr(first + 1, second - first - 1) == std::to_string(piece.layer) && name.substr(second + 1) == std::to_string(piece.index))
				found = &piece;
		if (!found || std::any_of(list.begin(), list.end(), [&](const Candidate& other) { return IsSamePiece(*found, other); }))
		{
			error = (found ? "the piece is twice in the list: " : "not a piece that the last word used: ") + name;
			return false;
		}
		list.push_back(*found);
	}
	if (list.empty() || list.size() > 64)
	{
		error = "test takes from 1 to 64 pieces, as kind:layer:index";
		return false;
	}
	auto start = std::chrono::steady_clock::now();
	KnockWork work;
	work.before = &text.before;
	work.scratch = text.before;
	work.word = &text.words.back();
	work.a = a;
	work.b = b;
	std::mt19937 random(seed);
	KnockResult result;
	if (!KnockLast(work, { { PIECE_SHARED, 0, 0, 0.0 } }, result, error)) // Nothing taken out: must be the same margin.
		return false;
	PrintKnock("none", "zero", 0, 0, 0, result);
	if (!TestList(work, "asked", list, pool, random, error))
		return false;
	PrintLine("{\"event\":\"test\",\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) + ",\"margin\":" + WriteReal((double)text.logits[a] - (double)text.logits[b])
		+ ",\"seconds\":" + WriteReal(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 4) + "}");
	return true;
}

int main(int argc, char** argv)
{
	Serve serve;
	std::string path, mode = "fast", error;
	bool anyShape = false, wrong = false;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--any-shape")
			anyShape = true;
		else if (name == "--mode" && i + 1 < argc)
			mode = argv[++i];
		else if (name == "--block" && i + 1 < argc)
			serve.block = (uint32_t)std::max(1, atoi(argv[++i]));
		else if (path.empty())
			path = name;
		else
			wrong = true;
	}
	if (path.empty() || wrong || (mode != "decode" && mode != "fast" && mode != "float32"))
		return PrintError("usage: dq_serve MODEL.gguf [--mode decode|fast|float32] [--block N] [--any-shape]");
#ifdef DQ_FAST_MATVEC
	g_fastMatVec = mode == "fast";
#endif
	serve.storage = mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	if (!OpenModel(path, anyShape, serve.model, error))
		return PrintError(error);
	const ModelConfig& c = serve.model.config;
	PrintLine("{\"event\":\"ready\",\"layers\":" + std::to_string(c.layers) + ",\"vocab\":" + std::to_string(c.vocab) + ",\"word_bytes\":" + std::to_string(GetWordBytes(c, serve.model.layers, 0))
		+ ",\"word_bytes_by_word\":" + std::to_string(GetWordBytes(c, serve.model.layers, 1) - GetWordBytes(c, serve.model.layers, 0)) + "}");
	for (std::string line; std::getline(std::cin, line);)
	{
		std::istringstream words(line);
		std::string order;
		words >> order;
		error.clear();
		bool ok = false;
		if (order == "read")
			ok = Read(serve, words, error);
		else if (order == "trace")
			ok = Trace(serve, words, error);
		else if (order == "test")
			ok = Test(serve, words, error);
		else
			error = "unknown order";
		if (ok)
			PrintLine("{\"event\":\"done\"}");
		else
			PrintError(error);
	}
	return 0;
}
