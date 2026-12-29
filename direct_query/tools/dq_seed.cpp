// A whole memory written straight into the state in a few places, by the engine, with no step of the model and no output.
// (PLANO-FIO-DE-ACORDAR.md, part 2.)
//
// dq_seed MODEL.gguf OUT.jsonl [--sizes K,K,...] [--main K] [--stop ID]... [--speak WAY]... [--most N] [--any-shape] -- MEMORY.txt PROBES.txt
//   MEMORY: "old TOKENS", then "ask FROM TOKENS", a question and the answer of who has the memory; FROM: where the answer starts to be said.
//   PROBES: "FROM TOKENS" a line, what the model asked itself about the memory before closing. Only the fit reads them.
//
// The linear memories stay as they were lived: their size does not depend on how long the memory is. In each attention layer and group
// of heads, the n keys and values of the memory become K places, each with a weight (Fast KV Compaction via Attention Matching, 2602.16284):
//     places   the K positions that weigh most in what the queries read: sum over q of (a_qi |v_i|)^2
//     weights  w >= 0 so that sum_j w_j e^(q k_j) is what the n positions together weigh, for every q
//     values   least squares: what the K places give to a query is what the n gave
// The queries are those of the memory itself, turned to where the future is, and those of the probes. No ask takes part.
//
// Ways, on the same asks: full (all n), none (no place), fit K, and with K = --main: drawn (places drawn, fitted the same way),
// plain (the same places, not fitted), self (fitted without the probes).
// An answer counts as whole when every token of it, and the stop, is still the best: then the model alone would say it to the end.

#define RECALL_MAIN RunFirstRecall
#include "dq_recall.cpp"

struct SeedWay
{
	std::string name;
	uint32_t places = 0;
	bool full = false, drawn = false, fitted = true, probes = true;
};

struct Ask
{
	uint32_t from = 0;
	std::vector<int32_t> tokens;
};

struct Places // One group of heads of one layer.
{
	uint32_t count = 0;
	std::vector<float> keys, values, logs; // [count][dim], [count][dim], [count] log of the weight.
};

typedef std::vector<Places> LayerPlaces; // [kv heads]

struct SeedClimb
{
	int ask = -1, probe = -1, way = 0;
	std::vector<float> residual;
};

static bool ReadAsk(std::istringstream& row, Ask& ask)
{
	if (!(row >> ask.from))
		return false;
	for (int32_t value; row >> value;)
		ask.tokens.push_back(value);
	return ask.from + 1 < ask.tokens.size();
}

static bool ReadMemory(const std::string& path, std::vector<int32_t>& old, std::vector<Ask>& asks, bool probes)
{
	std::ifstream in(path);
	for (std::string line; std::getline(in, line);)
	{
		std::istringstream row(line);
		std::string word;
		if (!probes && !(row >> word))
			continue;
		if (!probes && word == "old")
		{
			for (int32_t value; row >> value;)
				old.push_back(value);
			continue;
		}
		if (line.empty())
			continue;
		asks.emplace_back();
		if (!ReadAsk(row, asks.back()))
			return false;
	}
	return (probes || !old.empty()) && !asks.empty();
}

// The queries [count][heads][2 * dim] of the block in `work` (the gate behind each), turned to the positions of `where`.
static void GetQueries(const RunState& run, BlockWork& work, const LayerWeights& layer, const std::function<uint32_t(uint32_t)>& where, std::vector<float>& queries)
{
	const ModelConfig& c = *work.config;
	size_t wide = (size_t)c.heads * 2 * c.headDim;
	queries.resize(work.count * wide);
	std::vector<Product> products;
	AddProduct(products, layer.attnQ, 0, work.input, queries.data());
	RunProducts(work.storage, products);
	#pragma omp parallel for schedule(static)
	for (int64_t t = 0; t < (int64_t)work.count; t++)
	{
		for (uint32_t h = 0; h < c.heads; h++)
			ScaleRmsNorm(queries.data() + t * wide + (size_t)h * 2 * c.headDim, c.headDim, GetReals(layer.attnQNorm), c.normEps);
		RotateHeads(queries.data() + t * wide, c.heads, 2 * c.headDim, c.rotaryDim, where((uint32_t)t), c.ropeTheta, run.yarn);
	}
}

// The attention of the block again: the places instead of the first `old` positions, and the later positions as they are.
static void ReadPlaces(const RunState& run, BlockWork& work, const LayerWeights& layer, const AttentionState& state, uint32_t position, uint32_t old, const LayerPlaces& places)
{
	const ModelConfig& c = *work.config;
	uint32_t dim = c.headDim, each = c.heads / c.kvHeads;
	size_t wide = (size_t)c.heads * 2 * dim, kvDim = (size_t)c.kvHeads * dim;
	std::vector<float> queries;
	GetQueries(run, work, layer, [&](uint32_t t) { return position + t; }, queries);
	float scale = 1.0f / std::sqrt((float)dim);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)work.count * c.heads; at++)
	{
		uint32_t t = (uint32_t)(at / c.heads), h = (uint32_t)(at % c.heads), later = position + t + 1 - old;
		const Places& mine = places[h / each];
		const float *query = queries.data() + t * wide + (size_t)h * 2 * dim, *gate = query + dim;
		size_t offset = (size_t)(h / each) * dim;
		std::vector<float> scores(mine.count + later);
		for (uint32_t j = 0; j < mine.count; j++)
			scores[j] = GetDot(query, mine.keys.data() + (size_t)j * dim, dim) * scale + mine.logs[j];
		for (uint32_t j = 0; j < later; j++)
			scores[mine.count + j] = GetDot(query, state.keys.data() + (size_t)(old + j) * kvDim + offset, dim) * scale;
		float best = *std::max_element(scores.begin(), scores.end());
		double total = 0;
		for (float& score : scores)
			total += score = std::exp(score - best);
		float* result = GetInput(work.read, t) + (size_t)h * dim;
		std::fill_n(result, dim, 0.0f);
		for (uint32_t j = 0; j < scores.size(); j++)
		{
			float weight = (float)(scores[j] / total);
			const float* value = j < mine.count ? mine.values.data() + (size_t)j * dim : state.values.data() + (size_t)(old + j - mine.count) * kvDim + offset;
			for (uint32_t i = 0; i < dim; i++)
				result[i] += weight * value[i];
		}
		for (uint32_t i = 0; i < dim; i++)
			result[i] *= GetSigmoid(gate[i]);
	}
	PrepareInputs(work.read, UsesDigits(work, layer.attnOut));
	work.products.clear();
	AddProduct(work.products, layer.attnOut, 0, work.read, work.block.data());
	RunProducts(work.storage, work.products);
}

// match w = wish, w >= 0, a little drawn to `start`. By one coordinate at a time.
static void SolvePositive(std::vector<double> match, uint32_t count, std::vector<double> wish, double start, std::vector<double>& w)
{
	double pull = 1e-4 * GetDiagonal(match, count);
	w.assign(count, start);
	for (uint32_t i = 0; i < count; i++)
	{
		match[(size_t)i * count + i] += pull;
		wish[i] += pull * start;
	}
	for (int turn = 0; turn < 400; turn++)
	{
		double moved = 0, size = 0;
		for (uint32_t i = 0; i < count; i++)
		{
			double left = wish[i];
			#pragma omp simd reduction(+ : left)
			for (uint32_t j = 0; j < count; j++)
				left -= match[(size_t)i * count + j] * w[j];
			double next = std::max(1e-6, w[i] + left / match[(size_t)i * count + i]);
			moved += std::fabs(next - w[i]);
			size += std::fabs(next);
			w[i] = next;
		}
		if (moved < 1e-5 * size)
			break;
	}
}

// The places of one group. queries [asked][dim]; keys and values [n][dim]. Returns how much of what the n gave is missed by the K.
static double FitPlaces(const std::vector<float>& queries, const std::vector<float>& keys, const std::vector<float>& values, uint32_t dim, const SeedWay& way, std::mt19937& random, Places& out)
{
	uint32_t n = (uint32_t)(keys.size() / dim), asked = (uint32_t)(queries.size() / dim), count = std::min(way.places, n);
	std::vector<float> share((size_t)asked * n), reads((size_t)asked * dim, 0.0f); // share: e^(q k) over the sum of all.
	float scale = 1.0f / std::sqrt((float)dim);
	#pragma omp parallel for schedule(static)
	for (int64_t q = 0; q < (int64_t)asked; q++)
	{
		float* row = share.data() + q * n;
		for (uint32_t i = 0; i < n; i++)
			row[i] = GetDot(queries.data() + q * dim, keys.data() + (size_t)i * dim, dim) * scale;
		float best = *std::max_element(row, row + n);
		double total = 0;
		for (uint32_t i = 0; i < n; i++)
			total += row[i] = std::exp(row[i] - best);
		for (uint32_t i = 0; i < n; i++)
		{
			row[i] = (float)(row[i] / total);
			for (uint32_t j = 0; j < dim; j++)
				reads[q * dim + j] += row[i] * values[(size_t)i * dim + j];
		}
	}
	std::vector<uint32_t> order(n);
	std::iota(order.begin(), order.end(), 0u);
	if (way.drawn)
		std::shuffle(order.begin(), order.end(), random);
	else
	{
		std::vector<double> weighs(n, 0.0);
		#pragma omp parallel for schedule(static)
		for (int64_t i = 0; i < (int64_t)n; i++)
		{
			for (uint32_t q = 0; q < asked; q++)
				weighs[i] += (double)share[(size_t)q * n + i] * share[(size_t)q * n + i];
			weighs[i] *= SumPairs(values.data() + i * dim, values.data() + i * dim, dim);
		}
		std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return weighs[a] > weighs[b]; });
	}
	order.resize(count);
	std::sort(order.begin(), order.end());
	out.count = count;
	out.keys.resize((size_t)count * dim);
	out.values.resize((size_t)count * dim);
	out.logs.assign(count, 0.0f);
	for (uint32_t j = 0; j < count; j++)
	{
		std::copy_n(keys.data() + (size_t)order[j] * dim, dim, out.keys.data() + (size_t)j * dim);
		std::copy_n(values.data() + (size_t)order[j] * dim, dim, out.values.data() + (size_t)j * dim);
	}
	std::vector<double> part((size_t)asked * count);
	#pragma omp parallel for schedule(static)
	for (int64_t q = 0; q < (int64_t)asked; q++)
		for (uint32_t j = 0; j < count; j++)
			part[q * count + j] = share[(size_t)q * n + order[j]];
	std::vector<double> sides = SwapSides(part.data(), asked, count), match, w(count, 1.0);
	if (way.fitted && count < n)
	{
		std::vector<double> wish(count, 0.0);
		MultiplyRows(sides.data(), count, asked, part.data(), count, match);
		for (uint32_t j = 0; j < count; j++)
			for (uint32_t q = 0; q < asked; q++)
				wish[j] += sides[(size_t)j * asked + q];
		SolvePositive(match, count, wish, 1, w);
		for (uint32_t j = 0; j < count; j++)
			out.logs[j] = (float)std::log(w[j]);
	}
	#pragma omp parallel for schedule(static)
	for (int64_t q = 0; q < (int64_t)asked; q++)
	{
		double total = 0;
		for (uint32_t j = 0; j < count; j++)
			total += part[q * count + j] *= w[j];
		for (uint32_t j = 0; j < count; j++)
			part[q * count + j] /= std::max(total, 1e-300);
	}
	std::vector<double> gives, missing((size_t)asked * dim), solved;
	auto look = [&]()
	{
		MultiplyRows(part.data(), asked, count, out.values.data(), dim, gives);
		double missed = 0, whole = 0;
		for (size_t v = 0; v < missing.size(); v++)
		{
			missing[v] = reads[v] - gives[v];
			missed += missing[v] * missing[v];
			whole += (double)reads[v] * reads[v];
		}
		return missed / whole;
	};
	double missed = look();
	if (!way.fitted || count == n)
		return missed;
	sides = SwapSides(part.data(), asked, count);
	MultiplyRows(sides.data(), count, asked, part.data(), count, match);
	MultiplyRows(sides.data(), count, asked, missing.data(), dim, solved);
	double add = 1e-3 * GetDiagonal(match, count);
	for (uint32_t j = 0; j < count; j++)
		match[(size_t)j * count + j] += add;
	if (FactorMatrix(match, count, true))
	{
		SolveRows(match, count, solved, dim, true);
		for (size_t v = 0; v < solved.size(); v++)
			out.values[v] = RoundHalf((float)(out.values[v] + solved[v])); // Kept in 16 bits, as the keys already are.
	}
	return look();
}

int main(int argc, char** argv)
{
	bool anyShape = false, bad = argc < 6;
	std::vector<uint32_t> sizes = { 32, 64, 128, 256 };
	uint32_t main = 128, most = 60;
	std::vector<int32_t> stops, old;
	std::vector<std::string> speaks;
	int at = 3;
	for (; at < argc && std::string(argv[at]) != "--"; at++)
	{
		std::string text = argv[at];
		if (text == "--any-shape")
			anyShape = true;
		else if (at + 1 >= argc)
			bad = true;
		else if (text == "--sizes")
		{
			sizes.clear();
			std::istringstream in(argv[++at]);
			for (std::string one; std::getline(in, one, ',');)
				sizes.push_back((uint32_t)atoi(one.c_str()));
		}
		else if (text == "--main")
			main = (uint32_t)atoi(argv[++at]);
		else if (text == "--most")
			most = (uint32_t)atoi(argv[++at]);
		else if (text == "--stop")
			stops.push_back(atoi(argv[++at]));
		else if (text == "--speak")
			speaks.push_back(argv[++at]);
		else
			bad = true;
	}
	std::vector<Ask> asks, probes;
	if (bad || at + 3 != argc || !ReadMemory(argv[at + 1], old, asks, false) || !ReadMemory(argv[at + 2], old, probes, true))
		return printf("usage: dq_seed MODEL.gguf OUT.jsonl [--sizes K,K] [--main K] [--stop ID]... [--speak WAY]... [--most N] [--any-shape] -- MEMORY.txt PROBES.txt\n"), 2;
	std::vector<SeedWay> ways(2);
	ways[0].name = "full";
	ways[0].full = true;
	ways[1].name = "none";
	auto addWay = [&](const std::string& name, uint32_t places) -> SeedWay&
	{
		ways.emplace_back();
		ways.back().name = name;
		ways.back().places = places;
		return ways.back();
	};
	for (uint32_t size : sizes)
		addWay("fit " + std::to_string(size), size);
	addWay("drawn", main).drawn = true;
	addWay("plain", main).fitted = false;
	addWay("self", main).probes = false;

	std::string error;
	Model model;
	if (!OpenModel(argv[1], anyShape, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;
	FILE* out = fopen(argv[2], "w");
	if (!out)
		return printf("cannot write %s\n", argv[2]), 2;
	double begin = GetSeconds();
	uint32_t wide = GetWideDim(c), n = (uint32_t)old.size(), dim = c.headDim, each = c.heads / c.kvHeads;
	size_t kvDim = (size_t)c.kvHeads * dim;
	FetchCommon(model, -1);
	RunState blank, lived;
	StartRun(blank, model, STORAGE_DECODE, 1 << 20);
	lived = blank;
	auto embed = [&](const std::vector<int32_t>& tokens, std::vector<float>& residual)
	{
		residual.resize(tokens.size() * wide);
		for (size_t t = 0; t < tokens.size(); t++)
			for (uint32_t s = 0; s < c.streams; s++)
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, residual.data() + t * wide + (size_t)s * c.hidden);
	};
	for (const std::vector<Ask>* list : { &asks, &probes })
		for (const Ask& ask : *list)
			for (int32_t token : ask.tokens)
				if (token < 0 || (uint32_t)token >= c.vocab)
					return printf("token out of range\n"), 2;

	// Until the first attention layer the asks are the same in every way.
	std::vector<float> memory;
	embed(old, memory);
	std::vector<SeedClimb> climbs(asks.size() + probes.size());
	for (size_t k = 0; k < climbs.size(); k++)
	{
		bool ask = k < asks.size();
		(ask ? climbs[k].ask : climbs[k].probe) = (int)(ask ? k : k - asks.size());
		embed(ask ? asks[k].tokens : probes[k - asks.size()].tokens, climbs[k].residual);
	}
	auto getTokens = [&](const SeedClimb& climb) -> const Ask& { return climb.ask >= 0 ? asks[climb.ask] : probes[climb.probe]; };
	std::vector<std::vector<LayerPlaces>> places(ways.size(), std::vector<LayerPlaces>(c.layers, LayerPlaces(c.kvHeads)));
	std::vector<LinearState> linear(c.layers);
	std::vector<AttentionState> attention(c.layers);
	BlockWork work, joint;
	RunState run = blank;
	std::mt19937 random(17);
	bool split = false;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		if (!layer.linear && !split)
		{
			split = true;
			std::vector<SeedClimb> before = std::move(climbs);
			climbs.clear();
			for (const SeedClimb& one : before)
				for (size_t w = 0; w < (one.ask >= 0 ? ways.size() : 1); w++)
				{
					climbs.push_back(one);
					climbs.back().way = (int)w;
				}
		}
		const WeightView* views[3] = { &layer.expertGate, &layer.expertUp, &layer.expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		std::vector<std::vector<float>> own(c.kvHeads), probed(c.kvHeads); // Queries for the fit, by group.
		auto keep = [&](const std::vector<float>& queries, uint32_t t, std::vector<std::vector<float>>& to)
		{
			for (uint32_t h = 0; h < c.heads; h++)
			{
				const float* query = queries.data() + ((size_t)t * c.heads + h) * 2 * dim;
				to[h / each].insert(to[h / each].end(), query, query + dim);
			}
		};
		StartBlockWork(work, lived, n);
		std::swap(work.residual, memory);
		work.blockDone = nullptr;
		if (!layer.linear)
			work.blockDone = [&](uint32_t)
			{
				std::vector<float> queries;
				GetQueries(lived, work, layer, [&](uint32_t t) { return n + t % 64; }, queries);
				for (uint32_t t = 0, step = std::max(1u, n / 500); t < n; t += step)
					keep(queries, t, own);
			};
		if (!RunFirstHalf(lived, work, i, old.data(), error))
			return printf("run: %s\n", error.c_str()), 1;
		std::swap(work.residual, memory);

		auto climbUp = [&](SeedClimb& climb)
		{
			const Ask& ask = getTokens(climb);
			const SeedWay& way = ways[climb.way];
			run.position = n;
			run.linear[i] = lived.linear[i];
			run.attention[i] = lived.attention[i];
			run.attention[i].seenFrom = way.full ? 0 : n;
			if ((int32_t)i == c.pleLayer)
			{
				run.ngram = lived.ngram;
				run.pleHistory = lived.pleHistory;
				run.pleNext = lived.pleNext;
			}
			StartBlockWork(work, run, (uint32_t)ask.tokens.size());
			std::swap(work.residual, climb.residual);
			work.blockDone = nullptr;
			if (!layer.linear && climb.probe >= 0)
				work.blockDone = [&](uint32_t)
				{
					std::vector<float> queries;
					GetQueries(run, work, layer, [&](uint32_t t) { return n + t; }, queries);
					for (uint32_t t = 0; t < work.count; t++)
						if (t + 2 >= ask.from || t % 4 == 0)
							keep(queries, t, probed);
				};
			else if (!layer.linear && !way.full && way.places)
				work.blockDone = [&](uint32_t) { ReadPlaces(run, work, layer, run.attention[i], n, n, places[climb.way][i]); };
			bool good = RunFirstHalf(run, work, i, ask.tokens.data(), error);
			std::swap(work.residual, climb.residual);
			run.linear[i] = LinearState{};
			run.attention[i] = AttentionState{};
			return good;
		};
		for (SeedClimb& climb : climbs)
			if (climb.probe >= 0 && !climbUp(climb))
				return printf("run: %s\n", error.c_str()), 1;
		if (!layer.linear)
		{
			std::vector<double> missed(ways.size(), 0.0);
			for (uint32_t g = 0; g < c.kvHeads; g++)
			{
				std::vector<float> keys((size_t)n * dim), values((size_t)n * dim), some;
				for (uint32_t t = 0; t < n; t++)
				{
					std::copy_n(lived.attention[i].keys.data() + t * kvDim + (size_t)g * dim, dim, keys.data() + (size_t)t * dim);
					std::copy_n(lived.attention[i].values.data() + t * kvDim + (size_t)g * dim, dim, values.data() + (size_t)t * dim);
				}
				size_t rows = probed[g].size() / dim, step = std::max<size_t>(1, rows / 16000);
				for (size_t q = 0; q < rows; q += step)
					some.insert(some.end(), probed[g].begin() + q * dim, probed[g].begin() + (q + 1) * dim);
				some.insert(some.end(), own[g].begin(), own[g].end());
				for (size_t w = 0; w < ways.size(); w++)
					if (ways[w].places)
						missed[w] += FitPlaces(ways[w].probes ? some : own[g], keys, values, dim, ways[w], random, places[w][i][g]) / c.kvHeads;
			}
			fprintf(out, "{\"event\":\"fit\",\"layer\":%u,\"queries\":%zu", i, (own[0].size() + probed[0].size()) / dim);
			for (size_t w = 0; w < ways.size(); w++)
				if (ways[w].places)
					fprintf(out, ",\"%s\":%.4g", ways[w].name.c_str(), missed[w]);
			fprintf(out, "}\n");
		}
		for (SeedClimb& climb : climbs)
			if (climb.ask >= 0 && !climbUp(climb))
				return printf("run: %s\n", error.c_str()), 1;
		work.blockDone = nullptr;
		std::vector<std::vector<float>*> residuals = { &memory };
		for (SeedClimb& climb : climbs)
			residuals.push_back(&climb.residual);
		RunSecondHalf(blank, joint, i, residuals, nullptr, nullptr);
		fflush(out);
		printf("layer %u, %.1f s\n", i, GetSeconds() - begin);
		fflush(stdout);
	}
	lived.position = n;

	std::vector<std::vector<float>> truth(asks.size());
	std::vector<double> sumKl(ways.size(), 0.0), sumSame(ways.size(), 0.0), sumWhole(ways.size(), 0.0), tokens(ways.size(), 0.0);
	std::stable_sort(climbs.begin(), climbs.end(), [](const SeedClimb& a, const SeedClimb& b) { return a.way < b.way; });
	for (SeedClimb& climb : climbs)
	{
		if (climb.ask < 0)
			continue;
		const Ask& ask = asks[climb.ask];
		StartBlockWork(work, blank, (uint32_t)ask.tokens.size());
		std::swap(work.residual, climb.residual);
		std::vector<std::vector<float>> scores;
		ScoreBlock(work, model.headMix, { model.output }, ask.from, scores);
		uint32_t rows = (uint32_t)ask.tokens.size() - ask.from - 1;
		if (!climb.way)
			truth[climb.ask] = scores[0];
		std::vector<double> kl(rows, 0.0), same(rows);
		#pragma omp parallel for schedule(static)
		for (int64_t t = 0; t < (int64_t)rows; t++)
		{
			const float* mine = scores[0].data() + t * c.vocab;
			std::vector<double> a = GetChances(truth[climb.ask].data() + t * c.vocab, c.vocab), b = GetChances(mine, c.vocab);
			for (uint32_t v = 0; v < c.vocab; v++)
				kl[t] += a[v] > 0 ? a[v] * std::log(a[v] / std::max(b[v], 1e-300)) : 0;
			same[t] = FindBest(mine, c.vocab) == ask.tokens[ask.from + 1 + t];
		}
		double all = 0, right = 0;
		for (uint32_t t = 0; t < rows; t++)
		{
			all += kl[t];
			right += same[t];
		}
		sumKl[climb.way] += all;
		sumSame[climb.way] += right;
		sumWhole[climb.way] += right == rows;
		tokens[climb.way] += rows;
		fprintf(out, "{\"event\":\"ask\",\"way\":\"%s\",\"question\":%d,\"kl\":%.5g,\"right\":%g,\"rows\":%u}\n", ways[climb.way].name.c_str(), climb.ask, all / rows, right, rows);
		std::vector<float>().swap(work.residual);
	}
	for (size_t w = 0; w < ways.size(); w++)
	{
		size_t bytes = 0;
		for (const LayerPlaces& layer : places[w])
			for (const Places& group : layer)
				bytes += (group.keys.size() + group.values.size() + group.logs.size()) * 2;
		fprintf(out, "{\"event\":\"way\",\"way\":\"%s\",\"kl\":%.5g,\"right\":%.5g,\"whole\":%g,\"asks\":%zu,\"places_bytes\":%zu}\n", ways[w].name.c_str(), sumKl[w] / tokens[w], sumSame[w] / tokens[w], sumWhole[w], asks.size(), bytes);
		printf("%-10s whole answers %g of %zu, tokens right %.1f%%, KL %.4f, places %.2f MB\n", ways[w].name.c_str(), sumWhole[w], asks.size(), 100 * sumSame[w] / tokens[w], sumKl[w] / tokens[w], bytes / 1e6);
	}
	fflush(out);
	fflush(stdout);

	// Said for real, from the written state, one token at a time.
	for (const std::string& name : speaks)
		for (size_t w = 0; w < ways.size(); w++)
			for (size_t k = 0; ways[w].name == name && k < asks.size(); k++)
			{
				RunState woken = lived;
				if (!ways[w].full)
					for (AttentionState& state : woken.attention) // Nothing of the memory is left there, only its positions.
					{
						std::fill(state.keys.begin(), state.keys.end(), 0.0f);
						std::fill(state.values.begin(), state.values.end(), 0.0f);
						state.seenFrom = n;
					}
				work.blockDone = nullptr;
				if (ways[w].places)
					work.blockDone = [&](uint32_t i)
					{
						if (!model.layers[i].linear)
							ReadPlaces(woken, work, model.layers[i], woken.attention[i], woken.position, n, places[w][i]);
					};
				std::vector<int32_t> said;
				std::vector<float> scores;
				uint32_t count = asks[k].from + 1;
				if (!RunBlock(woken, work, asks[k].tokens.data(), count, count - 1, &scores, nullptr, nullptr, error))
					return printf("speak: %s\n", error.c_str()), 1;
				while (said.size() < most)
				{
					int32_t next = FindBest(scores.data(), c.vocab);
					if (std::find(stops.begin(), stops.end(), next) != stops.end())
						break;
					said.push_back(next);
					if (!RunBlock(woken, work, &next, 1, 0, &scores, nullptr, nullptr, error))
						return printf("speak: %s\n", error.c_str()), 1;
				}
				fprintf(out, "{\"event\":\"answer\",\"talk\":\"all.txt\",\"way\":\"%s\",\"question\":%zu,\"tokens\":[", name.c_str(), k);
				for (size_t t = 0; t < said.size(); t++)
					fprintf(out, t ? ",%d" : "%d", said[t]);
				fprintf(out, "]}\n");
				fflush(out);
			}
	fclose(out);
	printf("done %.1f s\n", GetSeconds() - begin);
	return 0;
}
