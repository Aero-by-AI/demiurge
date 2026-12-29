// A synthetic device: one symbol makes the model say a whole memory by itself, with one matrix changed; then the change leaves.
// (PLANO-FIO-DE-ACORDAR.md.)
//
// dq_wake MODEL.gguf OUT.jsonl --symbol ID --end ID [--other ID] [--margin M] [--ridge R] [--stop ID]... [--solve-only] [--any-shape] -- TALK...
//   TALK: "old TOKENS", the memory; then "ask TOKENS", one question a line, in the form it is asked after the memory.
//
// The path is symbol, memory, end. One pass with the true weights gives, at every step t, the row x_t that enters the output matrix
// of the block of the last layer (attn_output or ssm_out). Where the model alone would not say the next token with some room, the
// smallest push d_t that makes it win is found on the real rest of the model (experts of the last layer, last mixer, scores).
//     change = argmin sum |change x_t - d_t|^2 + ridge |change|^2 = D^T (X X^T + ridge)^-1 X
// It is written in the format of the matrix itself (Q8_0) and looked at again with the written numbers; short steps get more.
// No state of the model (keys, values, linear memories, n-gram window) comes from that matrix. So if every step is right after the right
// steps, the model says the whole path from the symbol, and what stays when the change leaves is the state of who lived it.
//
// Then, for real: the changed model gets only the symbol and speaks until it says the end; the true weights come back, byte by byte;
// the questions follow. Beside it: the symbol without the change, another symbol, and the same pushes given to the wrong steps.
// The file is not touched: the changed model is a private copy of the pages that change.

#define RECALL_MAIN RunFirstRecall
#include "dq_recall.cpp"

struct WakeTalk
{
	std::string name;
	std::vector<int32_t> old;
	std::vector<std::vector<int32_t>> asks;
};

struct Path // What the pass with the true weights leaves, one row a step.
{
	uint32_t count = 0, width = 0;
	std::vector<int32_t> tokens, next;
	std::vector<float> x, residual, block, gives; // [count][width], [count][wide] before the block is added, [count][hidden], [count][streams].
};

struct Look
{
	float gap = 0; // Score of the wanted token over the best of the others.
	int32_t rival = 0;
};

static bool ReadWakeTalk(const std::string& path, WakeTalk& talk)
{
	std::ifstream in(path);
	talk.name = path.substr(path.find_last_of("/\\") + 1);
	for (std::string line; std::getline(in, line);)
	{
		std::istringstream row(line);
		std::string word;
		if (!(row >> word))
			continue;
		if (word != "old" && word != "ask")
			return false;
		if (word == "ask")
			talk.asks.emplace_back();
		std::vector<int32_t>& tokens = word == "old" ? talk.old : talk.asks.back();
		for (int32_t value; row >> value;)
			tokens.push_back(value);
	}
	return !talk.old.empty();
}

static bool ReadTokens(RunState& run, BlockWork& work, const std::vector<int32_t>& tokens, std::vector<float>* scores, std::string& error)
{
	ExpertStream stream;
	work.stream = &stream;
	bool good = true;
	for (uint32_t at = 0, count = (uint32_t)tokens.size(); good && at < count; at += PROMPT_MOST)
	{
		uint32_t size = std::min<uint32_t>(PROMPT_MOST, count - at);
		bool last = scores && at + size == count;
		good = RunBlock(run, work, tokens.data() + at, size, last ? size - 1 : size, last ? scores : nullptr, nullptr, nullptr, error);
	}
	work.stream = nullptr;
	CloseStream(stream);
	return good;
}

// Speaks from `scores` on, always the best token, until one of `stops` or `most`. The stop is not run.
static bool Speak(RunState& run, BlockWork& work, std::vector<float>& scores, uint32_t most, const std::vector<int32_t>& stops, std::vector<int32_t>& said, bool& stopped, std::string& error)
{
	said.clear();
	stopped = false;
	while (said.size() < most)
	{
		int32_t next = FindBest(scores.data(), run.model->config.vocab);
		if (std::find(stops.begin(), stops.end(), next) != stops.end())
			return stopped = true;
		said.push_back(next);
		if (!RunBlock(run, work, &next, 1, 0, &scores, nullptr, nullptr, error))
			return false;
	}
	return true;
}

static const WeightView& GetWire(const Model& model)
{
	const LayerWeights& layer = model.layers.back();
	return layer.linear ? layer.ssmOut : layer.attnOut;
}

static bool WriteRow(uint32_t type, const float* values, uint64_t cols, uint8_t* bytes)
{
	auto half = [](float value) { return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT)); };
	if (type == TYPE_F32)
		memcpy(bytes, values, cols * 4);
	else if (type == TYPE_Q8_0)
		for (uint64_t at = 0; at < cols; at += 32, bytes += 34)
		{
			float most = 0;
			for (int i = 0; i < 32; i++)
				most = std::max(most, std::fabs(values[at + i]));
			uint16_t code = half(most / 127);
			float scale = DecodeHalf(code);
			memcpy(bytes, &code, 2);
			for (int i = 0; i < 32; i++)
				((int8_t*)bytes)[2 + i] = scale > 0 ? (int8_t)std::clamp(std::lround(values[at + i] / scale), -127l, 127l) : 0;
		}
	else
		return false;
	return true;
}

// The steps `at`, each with its row of `block` [at.size()][hidden] in the place of what the last block gave.
// `leans` (may be null) gets how the gap grows with a push there: [at.size()][hidden].
static void LookAt(const RunState& blank, const Path& path, const std::vector<uint32_t>& at, const std::vector<float>& block, std::vector<Look>& looks, std::vector<float>* leans)
{
	const Model& model = *blank.model;
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c), hidden = c.hidden, last = c.layers - 1;
	const uint32_t MOST = 2048, HEAD = 128;
	looks.resize(at.size());
	if (leans)
		leans->resize(at.size() * hidden);
	BlockWork joint, head;
	for (size_t first = 0; first < at.size(); first += MOST)
	{
		uint32_t count = (uint32_t)std::min<size_t>(MOST, at.size() - first);
		std::vector<float> residual((size_t)count * wide);
		#pragma omp parallel for schedule(static)
		for (int64_t k = 0; k < (int64_t)count * c.streams; k++)
		{
			size_t row = k / c.streams, s = k % c.streams, t = at[first + row];
			for (uint32_t i = 0; i < hidden; i++)
				residual[k * hidden + i] = path.residual[t * wide + s * hidden + i] + block[(first + row) * hidden + i] * path.gives[t * c.streams + s];
		}
		RunSecondHalf(blank, joint, last, { &residual }, nullptr, nullptr);
		for (uint32_t from = 0; from < count; from += HEAD)
		{
			uint32_t size = std::min(HEAD, count - from);
			StartBlockWork(head, blank, size);
			std::copy_n(residual.data() + (size_t)from * wide, (size_t)size * wide, head.residual.data());
			MixBlock(head, model.headMix, false);
			SetBlockInput(head, UsesDigits(head, model.output));
			std::vector<float> scores((size_t)size * c.vocab);
			head.products.clear();
			AddProduct(head.products, model.output, 0, head.input, scores.data());
			RunProducts(head.storage, head.products);
			#pragma omp parallel for schedule(static)
			for (int64_t k = 0; k < (int64_t)size; k++)
			{
				size_t row = first + from + k, t = at[row];
				const float* mine = scores.data() + k * c.vocab;
				int32_t want = path.next[t], rival = want ? 0 : 1;
				for (int32_t v = 0; v < (int32_t)c.vocab; v++)
					if (v != want && mine[v] > mine[rival])
						rival = v;
				looks[row] = { mine[want] - mine[rival], rival };
				if (!leans)
					continue;
				std::vector<float> a(hidden), b(hidden);
				DecodeRow(model.output.type, GetWeightRow(model.output, 0, want), hidden, a.data());
				DecodeRow(model.output.type, GetWeightRow(model.output, 0, rival), hidden, b.data());
				float* lean = leans->data() + row * hidden;
				std::fill_n(lean, hidden, 0.0f);
				for (uint32_t s = 0; s < c.streams; s++)
				{
					const float* there = head.residual.data() + k * wide + s * hidden;
					const float* gamma = GetReals(model.headMix.norm) + s * hidden;
					const float* gate = head.gate.data() + k * wide + s * hidden;
					double size2 = SumPairs(there, there, hidden) / hidden + c.normEps;
					float times = path.gives[t * c.streams + s] / (float)std::sqrt(size2) / (float)c.streams;
					for (uint32_t i = 0; i < hidden; i++)
						lean[i] += times * gamma[i] * GetSigmoid(gate[i]) * (a[i] - b[i]);
				}
			}
		}
	}
}

// Moves each push whose gap is under `margin` along its lean, as far as a straight line would need.
static std::vector<uint32_t> PushMore(const std::vector<uint32_t>& at, const std::vector<Look>& looks, const std::vector<float>& leans, float under, float margin, uint32_t hidden, std::vector<float>& pushes)
{
	std::vector<uint32_t> open;
	for (size_t k = 0; k < at.size(); k++)
	{
		if (looks[k].gap >= under)
			continue;
		open.push_back(at[k]);
		const float* lean = leans.data() + k * hidden;
		double size = SumPairs(lean, lean, hidden);
		float step = size > 0 ? (float)((margin - looks[k].gap) * 1.05 / size) : 0;
		for (uint32_t i = 0; i < hidden; i++)
			pushes[(size_t)at[k] * hidden + i] += step * lean[i];
	}
	return open;
}

// What the matrix gives to every step.
static std::vector<float> GiveBlock(const RunState& blank, const Path& path, const WeightView& weight)
{
	BlockWork work;
	StartBlockWork(work, blank, path.count);
	SetInputs(work.read, path.count, path.width);
	work.read.x = path.x;
	PrepareInputs(work.read, UsesDigits(work, weight));
	std::vector<float> out((size_t)path.count * blank.model->config.hidden);
	AddProduct(work.products, weight, 0, work.read, out.data());
	RunProducts(work.storage, work.products);
	return out;
}

// change = pushes^T solved: written over the true matrix, in the changed model. Returns |change| / |matrix|, or a negative number.
static double WriteWire(const WeightView& real, const WeightView& changed, const Path& path, const std::vector<double>& solved, uint32_t hidden)
{
	uint32_t width = path.width;
	std::vector<double> sides = SwapSides(solved.data(), path.count, hidden);
	double moved = 0, whole = 0;
	bool good = true;
	#pragma omp parallel for schedule(static) reduction(+ : moved, whole) reduction(&& : good)
	for (int64_t r = 0; r < (int64_t)hidden; r++)
	{
		std::vector<double> change(width, 0.0);
		for (uint32_t t = 0; t < path.count; t++)
		{
			double times = sides[r * path.count + t];
			const float* x = path.x.data() + (size_t)t * width;
			#pragma omp simd
			for (uint32_t j = 0; j < width; j++)
				change[j] += times * x[j];
		}
		std::vector<float> row(width);
		DecodeRow(real.type, GetWeightRow(real, 0, r), width, row.data());
		for (uint32_t j = 0; j < width; j++)
		{
			moved += change[j] * change[j];
			whole += (double)row[j] * row[j];
			row[j] += (float)change[j];
		}
		good = good && WriteRow(real.type, row.data(), width, const_cast<uint8_t*>(GetWeightRow(changed, 0, r)));
	}
	return good ? std::sqrt(moved / whole) : -1;
}

static bool IsSameState(const RunState& a, const RunState& b)
{
	auto same = [](const std::vector<float>& x, const std::vector<float>& y) { return x.size() == y.size() && !memcmp(x.data(), y.data(), x.size() * 4); };
	bool good = a.position == b.position && a.pleNext == b.pleNext && same(a.pleHistory, b.pleHistory) && !memcmp(&a.ngram, &b.ngram, sizeof a.ngram);
	for (size_t i = 0; i < a.linear.size(); i++)
	{
		good = good && same(a.linear[i].conv, b.linear[i].conv) && same(a.linear[i].memory, b.linear[i].memory);
		const AttentionState &p = a.attention[i], &q = b.attention[i];
		good = good && same(p.keys, q.keys) && same(p.values, q.values) && same(p.indexKeys, q.indexKeys) && same(p.blockKeys, q.blockKeys);
	}
	return good;
}

static size_t CountStart(const std::vector<int32_t>& said, const std::vector<int32_t>& old)
{
	size_t same = 0;
	while (same < said.size() && same < old.size() && said[same] == old[same])
		same++;
	return same;
}

int main(int argc, char** argv)
{
	bool anyShape = false, solveOnly = false, bad = argc < 5;
	int32_t symbol = -1, end = -1, other = -1;
	float margin = 2;
	double ridge = 1e-3;
	std::vector<int32_t> stops;
	std::vector<WakeTalk> talks;
	int at = 3;
	for (; at < argc && std::string(argv[at]) != "--"; at++)
	{
		std::string text = argv[at];
		if (text == "--any-shape")
			anyShape = true;
		else if (text == "--solve-only")
			solveOnly = true;
		else if (at + 1 >= argc)
			bad = true;
		else if (text == "--symbol")
			symbol = atoi(argv[++at]);
		else if (text == "--end")
			end = atoi(argv[++at]);
		else if (text == "--other")
			other = atoi(argv[++at]);
		else if (text == "--margin")
			margin = (float)atof(argv[++at]);
		else if (text == "--ridge")
			ridge = atof(argv[++at]);
		else if (text == "--stop")
			stops.push_back(atoi(argv[++at]));
		else
			bad = true;
	}
	for (at++; at < argc; at++)
	{
		talks.emplace_back();
		if (!ReadWakeTalk(argv[at], talks.back()))
			return printf("talk: %s\n", argv[at]), 2;
	}
	if (bad || talks.empty() || symbol < 0 || end < 0)
		return printf("usage: dq_wake MODEL.gguf OUT.jsonl --symbol ID --end ID [--other ID] [--margin M] [--ridge R] [--stop ID]... [--solve-only] [--any-shape] -- TALK...\n"), 2;
	std::string error;
	Model model, changed;
	if (!OpenModel(argv[1], anyShape, model, error) || !OpenModel(argv[1], anyShape, changed, error, true))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;
	const WeightView &real = GetWire(model), &wire = GetWire(changed);
	size_t wireBytes = real.rows * real.rowBytes;
	uint32_t hidden = c.hidden, last = c.layers - 1;
	FILE* out = fopen(argv[2], "w");
	if (!out)
		return printf("cannot write %s\n", argv[2]), 2;
	FetchCommon(model, -1);
	RunState blank;
	StartRun(blank, model, STORAGE_DECODE, 1 << 20);
	auto list = [&](const char* name, const std::vector<int32_t>& tokens)
	{
		fprintf(out, ",\"%s\":[", name);
		for (size_t i = 0; i < tokens.size(); i++)
			fprintf(out, i ? ",%d" : "%d", tokens[i]);
		fprintf(out, "]");
	};
	int wrong = 0;
	for (const WakeTalk& talk : talks)
	{
		double begin = GetSeconds();
		Path path;
		path.tokens = { symbol };
		path.tokens.insert(path.tokens.end(), talk.old.begin(), talk.old.end());
		path.next = talk.old;
		path.next.push_back(end);
		path.count = (uint32_t)path.tokens.size();
		path.width = (uint32_t)real.cols;
		RunState lived = blank;
		BlockWork work;
		work.blockDone = [&](uint32_t i)
		{
			if (i != last)
				return;
			path.x.insert(path.x.end(), work.read.x.begin(), work.read.x.end());
			path.residual.insert(path.residual.end(), work.residual.begin(), work.residual.end());
			path.block.insert(path.block.end(), work.block.begin(), work.block.end());
			for (float value : work.inject)
				path.gives.push_back(2.0f * GetSigmoid(value / (float)c.streams));
		};
		if (!ReadTokens(lived, work, path.tokens, nullptr, error))
			return printf("read: %s\n", error.c_str()), 1;
		work.blockDone = nullptr;
		double readSeconds = GetSeconds() - begin;
		bool sameBlock = GiveBlock(blank, path, real) == path.block; // The rows are the ones that entered the matrix.

		// The smallest pushes, step by step.
		std::vector<uint32_t> all(path.count), open;
		std::iota(all.begin(), all.end(), 0u);
		std::vector<float> pushes((size_t)path.count * hidden, 0.0f), leans;
		std::vector<Look> looks;
		uint32_t alone = 0;
		open = all;
		for (int turn = 0; turn < 40 && !open.empty(); turn++)
		{
			std::vector<float> block(open.size() * hidden);
			for (size_t k = 0; k < open.size(); k++)
				for (uint32_t i = 0; i < hidden; i++)
					block[k * hidden + i] = path.block[(size_t)open[k] * hidden + i] + pushes[(size_t)open[k] * hidden + i];
			LookAt(blank, path, open, block, looks, &leans);
			if (!turn)
				for (const Look& look : looks)
					alone += look.gap > 0;
			open = PushMore(open, looks, leans, margin, margin, hidden, pushes);
		}
		size_t stuck = open.size();

		// One matrix for all of them, then again for the steps that came short with the numbers written in it.
		std::vector<double> factor((size_t)path.count * path.count);
		#pragma omp parallel for schedule(dynamic, 8)
		for (int64_t i = 0; i < (int64_t)path.count; i++)
			for (uint32_t j = 0; j <= i; j++)
				factor[i * path.count + j] = factor[(size_t)j * path.count + i] = SumPairs(path.x.data() + i * path.width, path.x.data() + (size_t)j * path.width, path.width);
		double add = ridge * GetDiagonal(factor, path.count);
		for (uint32_t i = 0; i < path.count; i++)
			factor[(size_t)i * path.count + i] += add;
		if (!FactorMatrix(factor, path.count, true))
			return printf("%s: no solution\n", talk.name.c_str()), 1;
		std::vector<double> solved;
		double moved = 0;
		uint32_t missed = 0, rounds = 0;
		float least = 0;
		for (;; rounds++)
		{
			solved.assign(pushes.begin(), pushes.end());
			SolveRows(factor, path.count, solved, hidden, true);
			moved = WriteWire(real, wire, path, solved, hidden);
			if (moved < 0)
				return printf("the matrix is in a format this does not write: %s\n", GetTypeName(real.type)), 2;
			LookAt(blank, path, all, GiveBlock(blank, path, wire), looks, &leans);
			missed = 0;
			least = INFINITY;
			for (const Look& look : looks)
			{
				missed += !(look.gap > 0);
				least = std::min(least, look.gap);
			}
			if (least >= margin / 2 || rounds >= 12)
				break;
			PushMore(all, looks, leans, margin / 2, margin, hidden, pushes);
		}
		uint32_t pushed = 0;
		for (uint32_t t = 0; t < path.count; t++)
			pushed += SumPairs(pushes.data() + (size_t)t * hidden, pushes.data() + (size_t)t * hidden, hidden) > 0;
		size_t bytes = 0;
		for (size_t i = 0; i < wireBytes; i++)
			bytes += real.data[i] != wire.data[i];
		double solveSeconds = GetSeconds() - begin - readSeconds;
		fprintf(out, "{\"event\":\"wire\",\"talk\":\"%s\",\"tensor\":\"%s\",\"steps\":%u,\"alone\":%u,\"pushed\":%u,\"stuck\":%zu,\"rounds\":%u,\"missed\":%u,\"least_gap\":%.4g,\"moved\":%.5g,\"bytes_changed\":%zu,\"tensor_bytes\":%zu,\"same_block\":%s,\"read_seconds\":%.2f,\"solve_seconds\":%.2f}\n",
			talk.name.c_str(), real.tensor.c_str(), path.count, alone, pushed, stuck, rounds, missed, least, moved, bytes, wireBytes, sameBlock ? "true" : "false", readSeconds, solveSeconds);
		printf("%s: %u steps, %u right alone, %u pushed, %u missed after %u rounds, change %.2f%% of the matrix [%u x %u], %.1f s\n", talk.name.c_str(), path.count, alone, pushed, missed, rounds, 100 * moved, path.width, hidden, GetSeconds() - begin);
		fflush(stdout);
		wrong += !sameBlock || missed;

		auto speak = [&](const Model& who, int32_t first, uint32_t most, RunState& run, std::vector<int32_t>& said, bool& stopped)
		{
			StartRun(run, who, STORAGE_DECODE, path.count + 1000);
			std::vector<float> scores;
			return RunBlock(run, work, &first, 1, 0, &scores, nullptr, nullptr, error) && Speak(run, work, scores, most, { end }, said, stopped, error);
		};
		auto answer = [&](const RunState& from, const char* way)
		{
			for (size_t q = 0; q < talk.asks.size(); q++)
			{
				RunState run = from;
				std::vector<float> scores;
				std::vector<int32_t> said;
				bool stopped = false;
				if (!ReadTokens(run, work, talk.asks[q], &scores, error) || !Speak(run, work, scores, 80, stops, said, stopped, error))
					return false;
				fprintf(out, "{\"event\":\"answer\",\"talk\":\"%s\",\"way\":\"%s\",\"question\":%zu,\"stopped\":%s", talk.name.c_str(), way, q, stopped ? "true" : "false");
				list("tokens", said);
				fprintf(out, "}\n");
			}
			return true;
		};
		auto tell = [&](const char* way, const std::vector<int32_t>& said, bool stopped, double seconds, const char* more)
		{
			size_t start = CountStart(said, talk.old);
			fprintf(out, "{\"event\":\"speech\",\"talk\":\"%s\",\"way\":\"%s\",\"memory\":%zu,\"same_start\":%zu,\"whole\":%s,\"seconds\":%.2f%s", talk.name.c_str(), way, talk.old.size(), start, stopped && said == talk.old ? "true" : "false", seconds, more);
			list("tokens", said);
			fprintf(out, "}\n");
			printf("  %s: %zu of %zu from the start%s, %.1f s\n", way, start, talk.old.size(), stopped && said == talk.old ? ", whole, stopped alone" : "", seconds);
			fflush(out);
			fflush(stdout);
		};
		if (anyShape) // The right steps through the changed model, all at once and one by one, against the look.
		{
			RunState whole, steps;
			StartRun(whole, changed, STORAGE_DECODE, path.count + 1);
			StartRun(steps, changed, STORAGE_DECODE, path.count + 1);
			std::vector<float> scores, one;
			std::vector<float> seen;
			work.blockDone = [&](uint32_t i) { if (i == last) seen.insert(seen.end(), work.read.x.begin(), work.read.x.end()); };
			if (!RunBlock(whole, work, path.tokens.data(), path.count, 0, &scores, nullptr, nullptr, error))
				return printf("check: %s\n", error.c_str()), 1;
			bool sameRows = seen == path.x;
			seen.clear();
			uint32_t together = 0, apart = 0, bits = 0;
			for (uint32_t t = 0; t < path.count; t++)
			{
				if (!RunBlock(steps, work, path.tokens.data() + t, 1, 0, &one, nullptr, nullptr, error))
					return printf("check: %s\n", error.c_str()), 1;
				const float* mine = scores.data() + (size_t)t * c.vocab;
				together += FindBest(mine, c.vocab) != path.next[t];
				apart += FindBest(one.data(), c.vocab) != path.next[t];
				bits += memcmp(mine, one.data(), c.vocab * 4) != 0;
			}
			work.blockDone = nullptr;
			printf("  check: rows %s together, %s apart; missed %u together, %u apart; %u steps with other bits; least gap %.3g\n", sameRows ? "same" : "OTHER", seen == path.x ? "same" : "OTHER", together, apart, bits, least);
		}
		if (!solveOnly)
		{
			RunState woken, room;
			std::vector<int32_t> said;
			bool stopped = false;
			double from = GetSeconds();
			if (!speak(changed, symbol, path.count + 20, woken, said, stopped))
				return printf("speak: %s\n", error.c_str()), 1;
			double seconds = GetSeconds() - from;
			std::vector<int32_t> strange;
			bool strangeStopped = false;
			if (other >= 0 && !speak(changed, other, 40, room, strange, strangeStopped))
				return printf("speak: %s\n", error.c_str()), 1;

			// The change leaves.
			memcpy(const_cast<uint8_t*>(wire.data), real.data, wireBytes);
			woken.model = &model;
			bool back = !memcmp(wire.data, real.data, wireBytes), same = IsSameState(woken, lived);
			tell("wire", said, stopped, seconds, back && same ? ",\"weights_back\":true,\"state_as_lived\":true" : back ? ",\"weights_back\":true,\"state_as_lived\":false" : ",\"weights_back\":false");
			wrong += !(stopped && said == talk.old && back && same);
			if (other >= 0)
				tell("other symbol", strange, strangeStopped, 0, "");
			if (!answer(woken, "wire"))
				return printf("answer: %s\n", error.c_str()), 1;

			// Without the change.
			from = GetSeconds();
			if (!speak(model, symbol, 40, room, said, stopped))
				return printf("speak: %s\n", error.c_str()), 1;
			tell("no wire", said, stopped, GetSeconds() - from, "");
			if (!answer(room, "no wire"))
				return printf("answer: %s\n", error.c_str()), 1;

			// The same pushes, each to the step of another.
			std::vector<uint32_t> order(path.count);
			std::iota(order.begin(), order.end(), 0u);
			std::mt19937 random(3);
			std::shuffle(order.begin(), order.end(), random);
			std::vector<double> mixed(solved.size());
			for (uint32_t t = 0; t < path.count; t++)
				std::copy_n(solved.data() + (size_t)order[t] * hidden, hidden, mixed.data() + (size_t)t * hidden);
			WriteWire(real, wire, path, mixed, hidden);
			from = GetSeconds();
			if (!speak(changed, symbol, 40, room, said, stopped))
				return printf("speak: %s\n", error.c_str()), 1;
			tell("wrong steps", said, stopped, GetSeconds() - from, "");
		}
		memcpy(const_cast<uint8_t*>(wire.data), real.data, wireBytes);
		fflush(out);
	}
	fclose(out);
	printf("done, %d wrong\n", wrong);
	return wrong ? 1 : 0;
}
