#pragma once
// A memory that fires once. K fixed symbols pass through the whole model with a circuit in the weights, with no output; the circuit goes
// out, bit by bit; what those K positions left in the state is the memory. The circuit is solved for the difference of the answers: at the
// probes (questions about the conversation with their answers), each head should read, from the K positions, what it would have read
// from the conversation. No position of the conversation is chosen or copied, and no word, key or value of it is written.
//
//     Where: ffn_down of the shared expert of the layer below each attention layer. p_s: what the change adds there at symbol s.
//     read_t,h(p) = gate sum_s softmax(q k_s(p) and the words of the probe itself) v_s(p);    wanted: the same query over the conversation
//     min_p  sum_t,h weight |wanted - read(p)|^2:  Gauss-Newton with damping, each step solved by conjugate gradients
//     change = P^T (X X^T + ridge)^-1 X,  x_s: what enters that matrix at symbol s;  rank K
// From the lowest layer up, each with the ones below already in. The probes come after the symbols and never meet the circuit.
// `between`: what will always be read after the symbols and before the talk (the system turn). Each probe is then solved after both.

#include "Inject.h"
#include "Route.h"

constexpr double FIRE_RIDGE = 1e-6; // Of the change, over the mean of the diagonal.

struct FireOptions
{
	uint32_t slots = 32;
	int32_t symbol = 32; // The symbols are this one and the ones after it.
	uint32_t steps = 15, turns = 12; // Of Gauss-Newton; of conjugate gradients in each.
	std::vector<int32_t> between;    // Only the solve needs it.
};

struct FireReport
{
	struct Layer
	{
		uint32_t layer = 0;
		double start = 0, fit = 0, check = 0; // Share of what the conversation gave that the symbols give: with no change; with it; at the check probes.
		double push = 0;                      // |change| over the streams.
	};
	std::vector<Layer> layers;
};

struct FireRows // What the words of the probes ask at one attention layer. The root of the weight is in `gates` and `wants`.
{
	uint32_t count = 0;
	std::vector<float> queries;      // [count][heads][dim], turned to where they stand after the symbols.
	std::vector<float> gates, wants; // [count][heads][dim]
	std::vector<float> own;          // [count][heads][dim]: sum of e^(score - best) value over the words of the probe itself and of `between`.
	std::vector<float> best, total;  // [count][heads]: their best score, and the sum of e^(score - best).
	std::vector<uint8_t> checks;     // [count]
};

struct FireSolve // The place being solved.
{
	const ModelConfig* config = nullptr;
	const YarnRope* yarn = nullptr;
	const FireRows* rows = nullptr;
	const float* norm = nullptr;
	uint32_t slots = 0;
	std::vector<float> keyRows, valueRows; // [kv heads * dim][hidden], decoded.
	std::vector<float> slopes;             // [slots][hidden]: of the mixed row to the push.
	std::vector<float> raw, keys, values;  // [slots][kv heads * dim]
	std::vector<float> sizes;              // [slots][kv heads]: 1 / root mean square of the raw key.
	std::vector<float> shares;             // [count][heads][slots]
	std::vector<float> gives;              // [count][heads][dim], before the gate.
};

// matrix x of each row: [count][rows of the matrix]
inline void MapRows(const std::vector<float>& matrix, const float* x, uint32_t count, uint32_t hidden, std::vector<float>& out)
{
	size_t wide = matrix.size() / hidden;
	out.resize(count * wide);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)(count * wide); at++)
		out[at] = GetDot(matrix.data() + (at % wide) * hidden, x + (at / wide) * hidden, hidden);
}

// x += matrix^T of each row.
inline void MapRowsBack(const std::vector<float>& matrix, const std::vector<float>& rows, uint32_t count, uint32_t hidden, std::vector<float>& x)
{
	size_t wide = matrix.size() / hidden;
	#pragma omp parallel for schedule(static)
	for (int64_t s = 0; s < (int64_t)count; s++)
		for (size_t r = 0; r < wide; r++)
		{
			float value = rows[s * wide + r];
			const float* from = matrix.data() + r * hidden;
			float* to = x.data() + s * hidden;
			#pragma omp simd
			for (uint32_t i = 0; i < hidden; i++)
				to[i] += value * from[i];
		}
}

// The transpose of RotateHeads, for one head.
inline void TurnSlope(float* x, uint32_t rotaryDim, uint32_t position, float theta, const YarnRope& yarn)
{
	uint32_t pairs = rotaryDim / 2;
	for (uint32_t i = 0; i < pairs; i++)
	{
		float frequency = std::pow(theta, -2.0f * (float)i / (float)rotaryDim);
		if (yarn.enabled)
			frequency *= GetYarnMultiplier(yarn, i);
		float angle = (float)position * frequency, size = yarn.enabled ? yarn.magnitude : 1.0f;
		float cosine = std::cos(angle) * size, sine = std::sin(angle) * size, a = x[i], b = x[i + pairs];
		x[i] = a * cosine + b * sine;
		x[i + pairs] = b * cosine - a * sine;
	}
}

// What the heads read with these mixed rows of the symbols. misses: |wanted - read|^2 of the fit rows [0] and of the check rows [1].
// left (may be null): wanted - read, 0 at the check rows.
inline void ReadSlots(FireSolve& solve, const std::vector<float>& mixed, double misses[2], std::vector<float>* left)
{
	const ModelConfig& c = *solve.config;
	const FireRows& rows = *solve.rows;
	uint32_t dim = c.headDim, each = c.heads / c.kvHeads, slots = solve.slots;
	size_t kvDim = (size_t)c.kvHeads * dim, wide = (size_t)c.heads * dim;
	MapRows(solve.keyRows, mixed.data(), slots, c.hidden, solve.raw);
	MapRows(solve.valueRows, mixed.data(), slots, c.hidden, solve.values);
	solve.keys = solve.raw;
	solve.sizes.resize((size_t)slots * c.kvHeads);
	for (uint32_t s = 0; s < slots; s++)
	{
		for (uint32_t g = 0; g < c.kvHeads; g++)
		{
			float* key = solve.keys.data() + s * kvDim + (size_t)g * dim;
			solve.sizes[(size_t)s * c.kvHeads + g] = 1.0f / std::sqrt((float)(DotRows(key, key, dim) / dim) + c.normEps);
			ScaleRmsNorm(key, dim, solve.norm, c.normEps);
		}
		RotateHeads(solve.keys.data() + s * kvDim, c.kvHeads, dim, c.rotaryDim, s, c.ropeTheta, *solve.yarn);
	}
	solve.shares.resize((size_t)rows.count * c.heads * slots);
	solve.gives.resize(rows.count * wide);
	if (left)
		left->resize(rows.count * wide);
	double missFit = 0, missCheck = 0;
	float scale = 1.0f / std::sqrt((float)dim);
	#pragma omp parallel for schedule(static) reduction(+ : missFit, missCheck)
	for (int64_t at = 0; at < (int64_t)rows.count * c.heads; at++)
	{
		uint32_t t = (uint32_t)(at / c.heads), g = (uint32_t)(at % c.heads) / each;
		const float* query = rows.queries.data() + at * dim;
		float* share = solve.shares.data() + at * slots;
		float best = rows.best[at];
		for (uint32_t s = 0; s < slots; s++)
			best = std::max(best, share[s] = GetDot(query, solve.keys.data() + s * kvDim + (size_t)g * dim, dim) * scale);
		float mine = std::exp(rows.best[at] - best);
		double total = (double)rows.total[at] * mine;
		for (uint32_t s = 0; s < slots; s++)
			total += share[s] = std::exp(share[s] - best);
		float* give = solve.gives.data() + at * dim;
		for (uint32_t i = 0; i < dim; i++)
			give[i] = (float)(rows.own[at * dim + i] * mine / total);
		for (uint32_t s = 0; s < slots; s++)
		{
			share[s] = (float)(share[s] / total);
			const float* value = solve.values.data() + s * kvDim + (size_t)g * dim;
			#pragma omp simd
			for (uint32_t i = 0; i < dim; i++)
				give[i] += share[s] * value[i];
		}
		double miss = 0;
		for (uint32_t i = 0; i < dim; i++)
		{
			float gap = rows.wants[at * dim + i] - rows.gates[at * dim + i] * give[i];
			miss += (double)gap * gap;
			if (left)
				(*left)[at * dim + i] = rows.checks[t] ? 0.0f : gap;
		}
		(rows.checks[t] ? missCheck : missFit) += miss;
	}
	misses[0] = missFit;
	misses[1] = missCheck;
}

// The slope of the reads along `step` [slots][hidden].
inline void PushReads(const FireSolve& solve, const std::vector<float>& step, std::vector<float>& moved)
{
	const ModelConfig& c = *solve.config;
	const FireRows& rows = *solve.rows;
	uint32_t dim = c.headDim, each = c.heads / c.kvHeads, slots = solve.slots;
	size_t kvDim = (size_t)c.kvHeads * dim;
	std::vector<float> mixed(step.size()), keys, values;
	for (size_t v = 0; v < step.size(); v++)
		mixed[v] = step[v] * solve.slopes[v];
	MapRows(solve.keyRows, mixed.data(), slots, c.hidden, keys);
	MapRows(solve.valueRows, mixed.data(), slots, c.hidden, values);
	for (uint32_t s = 0; s < slots; s++)
	{
		for (uint32_t g = 0; g < c.kvHeads; g++)
		{
			float* key = keys.data() + s * kvDim + (size_t)g * dim;
			const float* raw = solve.raw.data() + s * kvDim + (size_t)g * dim;
			float size = solve.sizes[(size_t)s * c.kvHeads + g], along = (float)(DotRows(raw, key, dim) / dim) * size * size;
			for (uint32_t i = 0; i < dim; i++)
				key[i] = solve.norm[i] * size * (key[i] - raw[i] * along);
		}
		RotateHeads(keys.data() + s * kvDim, c.kvHeads, dim, c.rotaryDim, s, c.ropeTheta, *solve.yarn);
	}
	moved.resize(solve.gives.size());
	float scale = 1.0f / std::sqrt((float)dim);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)rows.count * c.heads; at++)
	{
		float* out = moved.data() + at * dim;
		std::fill_n(out, dim, 0.0f);
		if (rows.checks[at / c.heads])
			continue;
		size_t offset = (size_t)((at % c.heads) / each) * dim;
		const float *query = rows.queries.data() + at * dim, *share = solve.shares.data() + at * slots, *give = solve.gives.data() + at * dim;
		float mean = 0;
		for (uint32_t s = 0; s < slots; s++)
		{
			float mine = share[s] * GetDot(query, keys.data() + s * kvDim + offset, dim) * scale;
			mean += mine;
			const float *value = solve.values.data() + s * kvDim + offset, *change = values.data() + s * kvDim + offset;
			#pragma omp simd
			for (uint32_t i = 0; i < dim; i++)
				out[i] += mine * value[i] + share[s] * change[i];
		}
		for (uint32_t i = 0; i < dim; i++)
			out[i] = rows.gates[at * dim + i] * (out[i] - mean * give[i]);
	}
}

// Its transpose: from reads [count][heads][dim] to a step.
inline void PullReads(const FireSolve& solve, const std::vector<float>& moved, std::vector<float>& step)
{
	const ModelConfig& c = *solve.config;
	const FireRows& rows = *solve.rows;
	uint32_t dim = c.headDim, each = c.heads / c.kvHeads, slots = solve.slots;
	size_t kvDim = (size_t)c.kvHeads * dim;
	std::vector<float> keys(slots * kvDim, 0.0f), values(slots * kvDim, 0.0f);
	float scale = 1.0f / std::sqrt((float)dim);
	#pragma omp parallel
	{
		std::vector<float> myKeys(keys.size(), 0.0f), myValues(values.size(), 0.0f), pull(dim);
		#pragma omp for schedule(static)
		for (int64_t at = 0; at < (int64_t)rows.count * c.heads; at++)
		{
			if (rows.checks[at / c.heads])
				continue;
			size_t offset = (size_t)((at % c.heads) / each) * dim;
			for (uint32_t i = 0; i < dim; i++)
				pull[i] = moved[at * dim + i] * rows.gates[at * dim + i];
			const float *query = rows.queries.data() + at * dim, *share = solve.shares.data() + at * slots;
			float mean = GetDot(pull.data(), solve.gives.data() + at * dim, dim);
			for (uint32_t s = 0; s < slots; s++)
			{
				float mine = share[s] * scale * (GetDot(pull.data(), solve.values.data() + s * kvDim + offset, dim) - mean);
				float *key = myKeys.data() + s * kvDim + offset, *value = myValues.data() + s * kvDim + offset;
				#pragma omp simd
				for (uint32_t i = 0; i < dim; i++)
				{
					key[i] += mine * query[i];
					value[i] += share[s] * pull[i];
				}
			}
		}
		#pragma omp critical
		for (size_t v = 0; v < keys.size(); v++)
		{
			keys[v] += myKeys[v];
			values[v] += myValues[v];
		}
	}
	for (uint32_t s = 0; s < slots; s++)
		for (uint32_t g = 0; g < c.kvHeads; g++)
		{
			float* key = keys.data() + s * kvDim + (size_t)g * dim;
			const float* raw = solve.raw.data() + s * kvDim + (size_t)g * dim;
			TurnSlope(key, c.rotaryDim, s, c.ropeTheta, *solve.yarn);
			float size = solve.sizes[(size_t)s * c.kvHeads + g];
			for (uint32_t i = 0; i < dim; i++)
				key[i] *= solve.norm[i] * size;
			float along = (float)(DotRows(raw, key, dim) / dim) * size * size;
			for (uint32_t i = 0; i < dim; i++)
				key[i] -= raw[i] * along;
		}
	step.assign((size_t)slots * c.hidden, 0.0f);
	MapRowsBack(solve.keyRows, keys, slots, c.hidden, step);
	MapRowsBack(solve.valueRows, values, slots, c.hidden, step);
	for (size_t v = 0; v < step.size(); v++)
		step[v] *= solve.slopes[v];
}

inline double DotAll(const std::vector<float>& a, const std::vector<float>& b)
{
	double sum = 0;
	for (size_t i = 0; i < a.size(); i += 4096)
		sum += DotRows(a.data() + i, b.data() + i, (uint32_t)std::min<size_t>(4096, a.size() - i));
	return sum;
}

// What a talk has at this layer when it comes after `slots` symbols still to be found: their rows are zeros here, and only what is after counts.
inline void StartStage(const RunState& lived, const LayerWeights& layer, const std::vector<float>& middle, uint32_t slots, AttentionState& stage)
{
	const ModelConfig& c = lived.model->config;
	size_t kvDim = (size_t)c.kvHeads * c.headDim;
	stage = AttentionState{};
	stage.kept = slots;
	stage.keys.resize(slots * kvDim);
	stage.values.resize(slots * kvDim);
	stage.indexKeys.resize((size_t)slots * c.indexDim);
	if (middle.empty())
		return;
	BlockWork work;
	StartBlockWork(work, lived, (uint32_t)(middle.size() / GetWideDim(c)));
	work.sockets = nullptr;
	work.residual = middle;
	MixBlock(work, layer.attnMix, true);
	RunAttentionBlock(lived, work, layer, stage, slots, true);
}

// What the words of one probe ask of the layer. residual: before the layer. The conversation is read by the same queries, from its end,
// as the model reads it: with the blocks its indexer picks. stage: what is before the probe, `stand` positions.
inline void AddAsks(RunState& lived, const LayerWeights& layer, AttentionState& past, AttentionState& stage, uint32_t stand, const std::vector<float>& residual, const InjectProbe& probe, uint32_t slots, FireRows& rows)
{
	const ModelConfig& c = lived.model->config;
	uint32_t count = (uint32_t)probe.tokens.size(), dim = c.headDim, each = c.heads / c.kvHeads, held = lived.position, first = rows.count;
	size_t wide = (size_t)c.heads * dim, kvDim = (size_t)c.kvHeads * dim, queryDim = 2 * wide;
	BlockWork work, mine;
	BlockChoices choices;
	StartBlockWork(work, lived, count);
	work.sockets = nullptr;
	work.residual = residual;
	MixBlock(work, layer.attnMix, true);
	StartBlockWork(mine, lived, count);
	mine.sockets = nullptr;
	mine.mixed = work.mixed;
	mine.choices = &choices;
	RunAttentionBlock(lived, work, layer, past, held);
	CutAttention(c, past, held);
	RunAttentionBlock(lived, mine, layer, stage, stand);
	std::vector<float> queries(count * queryDim);
	std::vector<Product> products;
	AddProduct(products, layer.attnQ, 0, work.input, queries.data());
	RunProducts(work.storage, products);
	rows.count += count;
	for (std::vector<float>* list : { &rows.queries, &rows.gates, &rows.wants, &rows.own })
		list->resize(rows.count * wide);
	rows.best.resize((size_t)rows.count * c.heads);
	rows.total.resize((size_t)rows.count * c.heads);
	rows.checks.resize(rows.count, probe.kind == PROBE_CHECK);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		float* here = queries.data() + t * queryDim;
		for (uint32_t h = 0; h < c.heads; h++)
			ScaleRmsNorm(here + (size_t)h * 2 * dim, dim, GetReals(layer.attnQNorm), c.normEps);
		RotateHeads(here, c.heads, 2 * dim, c.rotaryDim, stand + (uint32_t)t, c.ropeTheta, lived.yarn);
		float scale = (float)std::sqrt(t < probe.start ? 0.0 : t < probe.from ? INJECT_ASKED : 1.0);
		std::vector<uint32_t> seen = choices.visible[t]; // Of what is after the symbols: they are always in sight.
		std::erase_if(seen, [&](uint32_t p) { return p < slots; });
		std::vector<float> scores(seen.size());
		for (uint32_t h = 0; h < c.heads; h++)
		{
			size_t at = ((size_t)first + t) * c.heads + h, offset = (size_t)(h / each) * dim;
			const float *query = here + (size_t)h * 2 * dim, *read = GetInput(work.read, (uint32_t)t) + (size_t)h * dim;
			std::copy_n(query, dim, rows.queries.data() + at * dim);
			for (uint32_t i = 0; i < dim; i++)
			{
				rows.gates[at * dim + i] = scale * GetSigmoid(query[dim + i]);
				rows.wants[at * dim + i] = scale * read[i];
			}
			for (size_t j = 0; j < seen.size(); j++)
				scores[j] = GetDot(query, stage.keys.data() + seen[j] * kvDim + offset, dim) / std::sqrt((float)dim);
			float best = seen.empty() ? -1e30f : *std::max_element(scores.begin(), scores.end()), *own = rows.own.data() + at * dim;
			double total = 0;
			std::fill_n(own, dim, 0.0f);
			for (size_t j = 0; j < seen.size(); j++)
			{
				float share = std::exp(scores[j] - best);
				const float* value = stage.values.data() + seen[j] * kvDim + offset;
				total += share;
				#pragma omp simd
				for (uint32_t i = 0; i < dim; i++)
					own[i] += share * value[i];
			}
			rows.best[at] = best;
			rows.total[at] = seen.empty() ? 1.0f : (float)total; // Nothing of its own in sight: all of it goes to the symbols.
		}
	}
	CutAttention(c, stage, stand);
}

// change = P^T (X X^T + ridge)^-1 X, at ffn_down of the shared expert of `layer`. x: [slots][width]
inline bool AddWire(Pulse::Circuit& circuit, uint32_t layer, const std::vector<float>& x, const std::vector<float>& push, uint32_t slots)
{
	uint32_t width = (uint32_t)(x.size() / slots);
	std::vector<double> match((size_t)slots * slots), rows(x.begin(), x.end());
	double mean = 0;
	for (uint32_t a = 0; a < slots; a++)
		for (uint32_t b = 0; b < slots; b++)
			match[(size_t)a * slots + b] = DotRows(x.data() + (size_t)a * width, x.data() + (size_t)b * width, width);
	for (uint32_t a = 0; a < slots; a++)
		mean += match[(size_t)a * slots + a] / slots;
	for (uint32_t a = 0; a < slots; a++)
		match[(size_t)a * slots + a] += FIRE_RIDGE * mean;
	if (!FactorRoute(match, slots))
		return false;
	SolveRoute(match, slots, rows, width);
	std::vector<float> read(rows.begin(), rows.end());
	RoundRows(read, width); // Both sides fit in 16 bits a number.
	Pulse::Add(circuit, layer, Pulse::MATRIX_SHARED, slots, push, read);
	return true;
}

// The push of each symbol, found at the layer above. part: the symbols after the experts of the layer below, before they are added.
inline void SolveSlots(const RunState& run, const ExpertsPart& part, const LayerWeights& next, const FireRows& rows, const FireOptions& options, std::vector<float>& push, FireReport::Layer& report)
{
	const ModelConfig& c = run.model->config;
	uint32_t slots = part.work.count, hidden = c.hidden, wide = GetWideDim(c);
	size_t kvDim = (size_t)c.kvHeads * c.headDim;
	FireSolve solve;
	solve.config = &c;
	solve.yarn = &run.yarn;
	solve.rows = &rows;
	solve.norm = GetReals(next.attnKNorm);
	solve.slots = slots;
	solve.keyRows.resize(kvDim * hidden);
	solve.valueRows.resize(kvDim * hidden);
	#pragma omp parallel for schedule(static)
	for (int64_t r = 0; r < (int64_t)kvDim; r++)
	{
		DecodeRow(next.attnK.type, GetWeightRow(next.attnK, 0, r), hidden, solve.keyRows.data() + r * hidden);
		DecodeRow(next.attnV.type, GetWeightRow(next.attnV, 0, r), hidden, solve.valueRows.data() + r * hidden);
	}
	BlockWork mix;
	StartBlockWork(mix, run, slots);
	std::vector<float> base = part.work.residual, ways((size_t)slots * c.streams);
	double size = DotAll(base, base);
	for (size_t at = 0; at < ways.size(); at++)
	{
		size_t s = at / c.streams, k = at % c.streams;
		float way = 2.0f * GetSigmoid(part.work.inject[at] / (float)c.streams);
		ways[at] = way * GetSigmoid(part.shared[s]);
		for (uint32_t i = 0; i < hidden; i++)
			base[s * wide + k * hidden + i] += way * part.work.block[s * hidden + i];
	}
	auto look = [&](const std::vector<float>& pushes, double misses[2], std::vector<float>* left)
	{
		for (size_t at = 0; at < ways.size(); at++)
		{
			size_t s = at / c.streams, k = at % c.streams, from = s * wide + k * hidden;
			for (uint32_t i = 0; i < hidden; i++)
				mix.residual[from + i] = base[from + i] + ways[at] * pushes[s * hidden + i];
		}
		MixBlock(mix, next.attnMix, false);
		ReadSlots(solve, mix.mixed, misses, left);
	};
	double asked[2] = {}, misses[2], tried[2];
	for (size_t v = 0; v < rows.wants.size(); v++)
	{
		double gap = rows.wants[v] - (double)rows.gates[v] * rows.own[v] / rows.total[v / c.headDim];
		asked[rows.checks[v / ((size_t)c.heads * c.headDim)]] += gap * gap;
	}
	push.assign((size_t)slots * hidden, 0.0f);
	solve.slopes.resize(push.size());
	std::vector<float> left, pull, step, residue, along, moved, back, trial;
	look(push, misses, &left);
	report.start = 1 - misses[0] / std::max(asked[0], 1e-300);
	const float* norm = GetReals(next.attnMix.norm);
	double damping = 1e-2;
	for (uint32_t turn = 0; turn < options.steps; turn++)
	{
		std::fill(solve.slopes.begin(), solve.slopes.end(), 0.0f);
		for (uint32_t s = 0; s < slots; s++) // The gate of the mixer and the size of each stream are held still.
			for (uint32_t k = 0; k < c.streams; k++)
			{
				const float* stream = mix.residual.data() + (size_t)s * wide + (size_t)k * hidden;
				float root = (float)std::sqrt(DotRows(stream, stream, hidden) / hidden + c.normEps);
				for (uint32_t i = 0; i < hidden; i++)
					solve.slopes[(size_t)s * hidden + i] += ways[(size_t)s * c.streams + k] * norm[(size_t)k * hidden + i] / root * GetSigmoid(mix.gate[(size_t)s * wide + (size_t)k * hidden + i]) / (float)c.streams;
			}
		PullReads(solve, left, pull);
		double first = DotAll(pull, pull);
		if (!(first > 0))
			break;
		PushReads(solve, pull, moved);
		double typical = DotAll(moved, moved) / first; // Of the curvature.
		bool better = false;
		for (int tries = 0; tries < 6 && !better; tries++)
		{
			step.assign(pull.size(), 0.0f);
			residue = along = pull;
			double now = first;
			for (uint32_t k = 0; k < options.turns && now > 1e-6 * first; k++)
			{
				PushReads(solve, along, moved);
				PullReads(solve, moved, back);
				double pace = now / (DotAll(moved, moved) + damping * typical * DotAll(along, along)), before = now;
				for (size_t v = 0; v < step.size(); v++)
				{
					step[v] += (float)(pace * along[v]);
					residue[v] -= (float)(pace * (back[v] + damping * typical * along[v]));
				}
				now = DotAll(residue, residue);
				for (size_t v = 0; v < step.size(); v++)
					along[v] = residue[v] + (float)(now / before) * along[v];
			}
			trial = push;
			for (size_t v = 0; v < step.size(); v++)
				trial[v] += step[v];
			FireSolve kept = solve;
			look(trial, tried, &moved);
			better = tried[0] < misses[0];
			damping = std::clamp(damping * (better ? 0.3 : 8), 1e-7, 1e6);
			if (better)
			{
				push = trial;
				left = moved;
				misses[0] = tried[0];
			}
			else
				solve = std::move(kept);
		}
		if (!better)
			break;
	}
	RoundRows(push, hidden);
	look(push, misses, nullptr);
	report.fit = 1 - misses[0] / std::max(asked[0], 1e-300);
	report.check = asked[1] > 0 ? 1 - misses[1] / asked[1] : 0;
	double pushed = 0;
	for (size_t at = 0; at < ways.size(); at++)
	{
		const float* mine = push.data() + at / c.streams * hidden;
		pushed += (double)ways[at] * ways[at] * DotRows(mine, mine, hidden);
	}
	report.push = std::sqrt(pushed / std::max(size, 1e-30));
}

// The symbols through the whole model, as it is now, into `run`, which holds nothing. No output.
// lived (may be null): finds the circuit on the way, and leaves it in; each layer is read with what was found below it.
inline bool RunSymbols(Pulse::Live& live, RunState& run, const FireOptions& options, RunState* lived, const std::vector<InjectProbe>& probes, Pulse::Circuit& circuit, FireReport& report, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c), slots = options.slots;
	uint32_t stand = slots + (uint32_t)options.between.size(); // Where each question is.
	if (run.position || slots == 0 || slots > run.maxContext || options.symbol < 0 || (uint64_t)options.symbol + slots > c.vocab)
	{
		error = run.position ? "something is already held" : "the symbols do not fit";
		return false;
	}
	std::vector<int32_t> symbols(slots);
	std::iota(symbols.begin(), symbols.end(), options.symbol);
	auto embed = [&](const std::vector<int32_t>& tokens, std::vector<float>& residual)
	{
		residual.resize(tokens.size() * wide);
		for (size_t t = 0; t < tokens.size(); t++)
			for (uint32_t k = 0; k < c.streams; k++)
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, residual.data() + t * wide + (size_t)k * c.hidden);
	};
	std::vector<float> residual;
	embed(symbols, residual);
	std::vector<const InjectProbe*> asked;
	for (const InjectProbe& probe : probes)
		if (lived && (probe.kind == PROBE_FIT || probe.kind == PROBE_CHECK))
			asked.push_back(&probe);
	std::vector<std::vector<float>> asks(asked.size());
	std::vector<std::vector<float>*> askList, mine = { &residual };
	std::vector<float> middle;
	if (lived && !options.between.empty())
	{
		embed(options.between, middle);
		askList.push_back(&middle);
	}
	for (size_t k = 0; k < asked.size(); k++)
	{
		embed(asked[k]->tokens, asks[k]);
		askList.push_back(&asks[k]);
	}
	RunState asking;
	StartRun(asking, model, run.storage, run.maxContext);
	FetchCommon(model, -1);
	BlockWork work, joint;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		const WeightView* views[3] = { &layer.expertGate, &layer.expertUp, &layer.expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		StartBlockWork(work, run, slots);
		std::swap(work.residual, residual);
		if (!RunFirstHalf(run, work, i, symbols.data(), error))
			return false;
		std::swap(work.residual, residual);
		if (!layer.linear)
			run.attention[i].kept = slots;
		RunState stood; // This layer alone, right before each question.
		if (lived)
		{
			asking.position = slots;
			asking.linear[i] = run.linear[i];
			asking.attention[i] = run.attention[i];
			if ((int32_t)i == c.pleLayer)
			{
				asking.ngram = run.ngram;
				asking.pleHistory = run.pleHistory;
				asking.pleNext = run.pleNext;
			}
			if (!middle.empty())
			{
				StartBlockWork(work, asking, stand - slots);
				std::swap(work.residual, middle);
				if (!RunFirstHalf(asking, work, i, options.between.data(), error))
					return false;
				std::swap(work.residual, middle);
			}
			stood.linear = { asking.linear[i] };
			stood.ngram = asking.ngram;
			stood.pleHistory = asking.pleHistory;
			stood.pleNext = asking.pleNext;
			asking.position = stand;
		}
		for (size_t k = 0; k < asks.size(); k++)
		{
			const std::vector<int32_t>& tokens = asked[k]->tokens;
			asking.linear[i] = stood.linear[0];
			if (!layer.linear)
				CutAttention(c, asking.attention[i], stand);
			if ((int32_t)i == c.pleLayer)
			{
				asking.ngram = stood.ngram;
				asking.pleHistory = stood.pleHistory;
				asking.pleNext = stood.pleNext;
			}
			StartBlockWork(work, asking, (uint32_t)tokens.size());
			std::swap(work.residual, asks[k]);
			if (!RunFirstHalf(asking, work, i, tokens.data(), error))
				return false;
			std::swap(work.residual, asks[k]);
		}
		asking.linear[i] = LinearState{};
		asking.attention[i] = AttentionState{};
		if (!asks.empty())
			RunSecondHalf(asking, joint, i, askList, nullptr, nullptr);
		if (lived && i + 1 < c.layers && !model.layers[i + 1].linear && (int32_t)i + 1 != c.pleLayer)
		{
			FireRows rows;
			AttentionState stage;
			StartStage(*lived, model.layers[i + 1], middle, slots, stage);
			for (size_t k = 0; k < asks.size(); k++)
				AddAsks(*lived, model.layers[i + 1], lived->attention[i + 1], stage, stand, asks[k], *asked[k], slots, rows);
			bool good = true;
			std::vector<float> trial = residual;
			std::vector<std::vector<float>*> trials = { &trial };
			RunSecondHalf(run, joint, i, trials, [&](size_t, ExpertsPart& part)
			{
				std::vector<float> push;
				report.layers.emplace_back();
				report.layers.back().layer = i;
				SolveSlots(run, part, model.layers[i + 1], rows, options, push, report.layers.back());
				good = AddWire(circuit, i, part.sharedGated, push, slots);
			}, nullptr);
			Pulse::EjectCircuit(live, circuit.name);
			error = good ? "" : "two symbols read the same at layer " + std::to_string(i);
			if (!good || !Pulse::InjectCircuit(live, circuit, error))
				return false;
		}
		RunSecondHalf(run, joint, i, mine, nullptr, nullptr);
	}
	run.position += slots;
	run.touched = true;
	return true;
}

// The two ways in. `live` is the only one of the model and belongs to who calls: with any other circuit in it, both refuse.
inline bool IsLiveFree(const Pulse::Live& live, std::string& error)
{
	if (live.circuits.empty())
		return true;
	error = "the circuit '" + live.circuits.front().name + "' is in the weights: take it out before a memory is made or fired";
	return false;
}

// What `lived` holds becomes `circuit`. empty: started and holding nothing; it keeps the positions of the symbols. The weights come back.
inline bool KindleCircuit(Pulse::Live& live, RunState& empty, const FireOptions& options, RunState& lived, const std::vector<InjectProbe>& probes, Pulse::Circuit& circuit, FireReport& report, std::string& error)
{
	if (!IsLiveFree(live, error))
		return false;
	bool good = RunSymbols(live, empty, options, &lived, probes, circuit, report, error);
	Pulse::EjectCircuit(live, circuit.name);
	return good;
}

// The circuit goes in, the symbols go once through the model into `empty`, the circuit goes out.
inline bool FireCircuit(Pulse::Live& live, RunState& empty, const FireOptions& options, Pulse::Circuit& circuit, std::string& error)
{
	FireReport report;
	if (!IsLiveFree(live, error) || !Pulse::InjectCircuit(live, circuit, error))
		return false;
	bool good = RunSymbols(live, empty, options, nullptr, {}, circuit, report, error);
	Pulse::EjectCircuit(live, circuit.name);
	return good;
}

// ---- While the conversation goes on. The questions about each new stretch are written on the side, and only wait in the list of probes:
// what they should read is taken at the solve, from the conversation as it is then, so a fact that changed later comes out changed.

struct FireAside // The conversation, moved away whole and not copied, while the engine writes about it from an empty state.
{
	bool set = false;
	RunState run;
	std::vector<int32_t> held;
	RouteRows rows;
};

inline void SetAside(RunState& run, std::vector<int32_t>& held, RouteRows& rows, FireAside& aside)
{
	RunState empty;
	StartRun(empty, *run.model, run.storage, run.maxContext);
	empty.sockets = run.sockets;
	aside = { true, std::move(run), std::move(held), std::move(rows) };
	run = std::move(empty);
	held.clear();
	rows = RouteRows{};
}

inline void EndAside(RunState& run, std::vector<int32_t>& held, RouteRows& rows, FireAside& aside)
{
	run = std::move(aside.run);
	held = std::move(aside.held);
	rows = std::move(aside.rows);
	aside = FireAside{};
}

// How well the conversation, as it is now, says the answers written before: the mean of log p over the words of each answer of `which`.
// An answer that fell since it was written is of a fact that changed. `lived` comes back as it was.
inline bool ScoreAnswers(RunState& lived, const std::vector<InjectProbe>& probes, const std::vector<uint32_t>& which, std::vector<double>& scores, std::string& error)
{
	uint32_t vocab = lived.model->config.vocab;
	std::vector<InjectProbe> asked;
	std::vector<InjectClimb> climbs(which.size());
	for (uint32_t k = 0; k < which.size(); k++)
	{
		if (which[k] >= probes.size() || lived.position + probes[which[k]].tokens.size() > lived.maxContext)
		{
			error = "no such probe, or it does not fit in the context";
			return false;
		}
		asked.push_back(probes[which[k]]);
		climbs[k].probe = climbs[k].twin = k;
		climbs[k].teacher = true;
	}
	scores.clear();
	auto score = [&](InjectProbe& probe)
	{
		double sum = 0;
		uint32_t count = (uint32_t)probe.tokens.size() - 1 - probe.from;
		for (uint32_t t = 0; t < count; t++)
		{
			const float* row = probe.truth.data() + (size_t)t * vocab;
			float best = *std::max_element(row, row + vocab);
			double total = 0;
			for (uint32_t v = 0; v < vocab; v++)
				total += std::exp((double)row[v] - best);
			sum += row[probe.tokens[probe.from + t + 1]] - best - std::log(total);
		}
		scores.push_back(sum / count);
	};
	return ClimbLayers(lived, nullptr, asked, InjectOptions{}, climbs, nullptr, nullptr, score, error);
}

// Control: at each symbol a push of the same size, along a drawn direction.
inline void DrawPushes(Pulse::Circuit& circuit, uint32_t seed)
{
	std::mt19937 random(seed);
	std::normal_distribution<double> draw;
	for (Pulse::Distortion& d : circuit.distortions)
	{
		size_t hidden = d.up.size() / d.rank;
		for (uint32_t s = 0; s < d.rank; s++)
		{
			float* row = d.up.data() + s * hidden;
			double size = DotRows(row, row, (uint32_t)hidden);
			for (size_t i = 0; i < hidden; i++)
				row[i] = (float)draw(random);
			double times = std::sqrt(size / DotRows(row, row, (uint32_t)hidden));
			for (size_t i = 0; i < hidden; i++)
				row[i] = (float)(row[i] * times);
		}
	}
}
