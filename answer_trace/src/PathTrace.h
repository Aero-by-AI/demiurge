#pragma once
// Level 2: what each piece, of any word, did for A against B through everything
// that came after it, and not only by its own write into the last state.
//
// Norms, gates, routes, attention weights and the memory's keys, queries, decay
// and rate are held at the values they had. The model left is linear, so one
// direction walks back from the scores to the entry words. Each Q8 or half
// rounding on the way is measured and gets a parcel of its own.
//
// Pieces of different layers must not be added together: one passes through the
// other. What adds up to the distance is entries + n-gram rows + roundings.
//
// An expert is silu(gate x) * (up x), two factors of the same x. By default the
// first is held whole. halves: each factor carries half. Both add up; the
// ranking may differ, and that is worth knowing.

#ifdef __linux__
#include <sys/mman.h>
#endif

#include "AnswerTrace.h"

// Where the numbers of one layer are, inside WordRecord::step.
struct LayerRecord
{
	const float* before = nullptr; // State before the n-gram table.
	const float* start = nullptr;  // State the block met.
	const float* blockInput = nullptr;
	const float* blockInject = nullptr;
	const float* middle = nullptr; // State the experts met.
	const float* expertInput = nullptr;
	const float* expertInject = nullptr;
	const float* after = nullptr;
	std::vector<uint32_t> chosen;
};

struct WordRecord
{
	int32_t token = 0;
	std::vector<float> entry; // [wide]
	StepTrace step;
	MemoryProbe probe;
	std::vector<LayerRecord> layers;
};

struct PathPiece
{
	PieceKind kind = PIECE_ENTRY;
	int layer = -1;
	uint32_t word = 0;
	uint32_t index = 0;
	double credit = 0;
};

struct RoundingSum
{
	double sum = 0;
	double sizes = 0;
};

struct PathTrace
{
	std::vector<PathPiece> pieces;
	std::vector<double> entries; // Parcel of each word's embedding.
	std::vector<double> rows;    // Parcel of each word's n-gram rows; empty without the table.
	RoundingSum inputs;          // Q8 rounding of the inputs of the matrices.
	RoundingSum halves;          // Half rounding of the values the attention keeps.
	double margin = 0, sum = 0, sizes = 0;
	std::vector<double> layerGap; // Distance to the margin if the walk stopped before this layer.
	double pleGap = 0;            // Relative, the n-gram write redone against the real one.
	uint32_t routeMisses = 0;
};

// The n-gram table at one word, with what the way back needs.
struct PleRecord
{
	std::vector<float> embedding, value;
	std::vector<double> gate;  // [streams]
	std::vector<double> way;   // [wide], norm and gamma of the convolution's input.
	std::vector<double> slope; // [wide], silu(sum) / sum, which is sigmoid(sum).
	std::vector<double> write; // [wide]
};

struct PathWork
{
	const RunState* run = nullptr;
	const std::vector<WordRecord>* words = nullptr;
	bool halves = false;
	std::vector<std::vector<double>> pull; // [word][wide]: what a change of the state there does to the distance.
	std::vector<PleRecord> ple;
	std::vector<std::vector<std::vector<double>>>* keep = nullptr; // [layer][word][wide], for the tests: pull at each layer's entry.
	std::vector<std::vector<double>>* keepRows = nullptr;          // [word][columns of ple_value], same.
};

// Call after each StepToken that ran with run.trace and run.probe on this record.
inline void IndexWord(WordRecord& word, const Model& model, int32_t token)
{
	const ModelConfig& c = model.config;
	word.token = token;
	word.entry.resize(GetWideDim(c));
	for (uint32_t s = 0; s < c.streams; s++)
		DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)token), c.hidden, word.entry.data() + (size_t)s * c.hidden);
	word.layers.assign(c.layers, LayerRecord{});
	const float* state = word.entry.data();
	uint32_t current = 0; // The marks without a layer belong to the last one named.
	for (const StepTrace::Mark& mark : word.step.marks)
	{
		std::string name = mark.name;
		const float* values = word.step.values.data() + mark.start;
		if (mark.layer >= 0)
			current = (uint32_t)mark.layer;
		LayerRecord& layer = word.layers[current];
		if (name == "res_ple")
			layer.before = state;
		else if (name == "attn_mixed")
		{
			layer.start = state;
			layer.before = layer.before ? layer.before : state;
			layer.blockInput = values;
		}
		else if (name == "attn_inject")
			layer.blockInject = values;
		else if (name == "res_mid")
			layer.middle = values;
		else if (name == "ffn_mixed")
			layer.expertInput = values;
		else if (name == "ffn_inject")
			layer.expertInject = values;
		else if (name == "experts")
			layer.chosen.assign(values, values + mark.count);
		else if (name == "res_layer")
			layer.after = values;
		if (name == "res_ple" || name == "res_mid" || name == "res_layer")
			state = values;
	}
}

inline bool IsZero(const std::vector<double>& values)
{
	return std::all_of(values.begin(), values.end(), [](double value) { return value == 0; });
}

inline void AddRounding(RoundingSum& rounding, double parcel)
{
	rounding.sum += parcel;
	rounding.sizes += std::fabs(parcel);
}

using Pulls = std::vector<std::vector<double>>; // One per word or per use of an expert; empty: nothing goes back there.

// W' y for many y: each row of W is read once for all of them. The rows go in 16 fixed parts, so
// the result depends neither on the threads nor on how many go together.
inline Pulls RunTransposed(const WeightView& w, uint64_t expert, const Pulls& ys)
{
	const size_t GROUP = 32;
	const int parts = w.rows * w.cols > 100000 ? 16 : 1;
	Pulls out(ys.size());
	std::vector<size_t> list;
	for (size_t k = 0; k < ys.size(); k++)
		if (!ys[k].empty())
			list.push_back(k);
	for (size_t from = 0; from < list.size(); from += GROUP)
	{
		size_t count = std::min(GROUP, list.size() - from), cols = w.cols;
		std::vector<double> sums((size_t)parts * count * cols, 0.0);
		#pragma omp parallel for schedule(static) if (parts > 1)
		for (int p = 0; p < parts; p++)
		{
			std::vector<float> row(cols);
			for (uint64_t r = w.rows * (uint64_t)p / (uint64_t)parts; r < w.rows * (uint64_t)(p + 1) / (uint64_t)parts; r++)
			{
				bool open = false;
				for (size_t k = 0; k < count; k++)
				{
					double y = ys[list[from + k]][r];
					if (y == 0)
						continue;
					if (!open)
						DecodeRow(w.type, GetWeightRow(w, expert, r), cols, row.data());
					open = true;
					double* sum = sums.data() + ((size_t)p * count + k) * cols;
					const float* values = row.data();
					#pragma omp simd
					for (size_t i = 0; i < cols; i++)
						sum[i] += y * values[i];
				}
			}
		}
		for (size_t k = 0; k < count; k++)
		{
			std::vector<double>& total = out[list[from + k]];
			total.assign(sums.begin() + k * cols, sums.begin() + (k + 1) * cols);
			for (int p = 1; p < parts; p++)
				for (size_t i = 0; i < cols; i++)
					total[i] += sums[((size_t)p * count + k) * cols + i];
		}
	}
	return out;
}

// What the matrix really met: x, rounded when the storage does it.
inline std::vector<float> GetMetInput(const RunState& run, const WeightView& w, const float* x)
{
	std::vector<float> met(x, x + w.cols);
	if (run.storage == STORAGE_DECODE && w.type == TYPE_Q8_0)
		QuantizeInput(x, w.cols, met);
	return met;
}

// Back through y = W x, for many. Returns the pull on each x; the rounding of each x leaves its parcel.
inline Pulls PullMatrix(const PathWork& work, const WeightView& w, uint64_t expert, const Pulls& ys, const std::vector<const float*>& xs, std::vector<double>& parcels)
{
	Pulls out = RunTransposed(w, expert, ys);
	parcels.assign(ys.size(), 0.0);
	for (size_t k = 0; k < ys.size(); k++)
	{
		if (ys[k].empty())
			continue;
		std::vector<float> met = GetMetInput(*work.run, w, xs[k]);
		for (uint64_t i = 0; i < w.cols; i++)
			parcels[k] += out[k][i] * ((double)met[i] - xs[k][i]);
	}
	return out;
}

inline void AddTo(std::vector<double>& out, const std::vector<double>& more)
{
	for (size_t i = 0; i < out.size(); i++)
		out[i] += more[i];
}

// The pull on a block's output: every stream it was written to, by its weight.
inline std::vector<double> GatherStreams(const ModelConfig& c, const std::vector<double>& pull, const float* inject)
{
	std::vector<double> weights = GetStreamWeights(c, inject), out(c.hidden, 0.0);
	for (uint32_t s = 0; s < c.streams; s++)
		for (uint32_t i = 0; i < c.hidden; i++)
			out[i] += weights[s] * pull[(size_t)s * c.hidden + i];
	return out;
}

// The pull on a block's input goes to the four streams it was mixed from. One input per word.
inline void SpreadStreams(PathWork& work, const MixerWeights& mixer, const std::vector<const float*>& states, const Pulls& inputs)
{
	#pragma omp parallel for schedule(dynamic, 1) if (inputs.size() > 1)
	for (int64_t t = 0; t < (int64_t)inputs.size(); t++)
	{
		if (inputs[t].empty() || IsZero(inputs[t]))
			continue;
		std::vector<double> way = GetMixerWay(*work.run, mixer, states[t]);
		for (size_t i = 0; i < way.size(); i++)
			work.pull[t][i] += way[i] * inputs[t][i % inputs[t].size()];
	}
}

inline void AddPathPiece(PathTrace& trace, PieceKind kind, int layer, size_t word, uint32_t index, double credit)
{
	trace.pieces.push_back({ kind, layer, (uint32_t)word, index, credit });
}

// One word through one expert.
struct ExpertUse
{
	size_t word = 0;
	uint32_t index = 0;
	double weight = 0;
	double credit = 0;
	double parcels[3] = {}; // Roundings of the inputs of down, up and gate.
	std::vector<double> up, gate; // Pull on x through each factor.
};

// Back through one expert, for all the words that used it.
inline void PullExpert(const PathWork& work, const WeightView& gateWeight, const WeightView& upWeight, const WeightView& downWeight, uint64_t expert, const std::vector<ExpertUse*>& uses, const Pulls& blocks, const std::vector<const float*>& inputs)
{
	const RunState& run = *work.run;
	size_t count = uses.size(), inner = downWeight.cols;
	std::vector<std::vector<float>> gates(count), ups(count), inners(count);
	std::vector<const float*> xs(count), middles(count);
	Pulls ys(count);
	#pragma omp parallel for schedule(dynamic, 1) if (count > 1)
	for (int64_t k = 0; k < (int64_t)count; k++)
	{
		xs[k] = inputs[uses[k]->word];
		gates[k].resize(inner);
		ups[k].resize(inner);
		inners[k].resize(inner);
		RunMatVec(run.storage, gateWeight, expert, xs[k], gates[k].data());
		RunMatVec(run.storage, upWeight, expert, xs[k], ups[k].data());
		for (size_t i = 0; i < inner; i++)
			inners[k][i] = GetSilu(gates[k][i]) * ups[k][i];
		middles[k] = inners[k].data();
		ys[k] = blocks[uses[k]->word];
		for (double& value : ys[k])
			value *= uses[k]->weight;
	}
	std::vector<double> parcels;
	Pulls pulls = PullMatrix(work, downWeight, expert, ys, middles, parcels);
	double part = work.halves ? 0.5 : 1.0;
	for (size_t k = 0; k < count; k++)
	{
		uses[k]->parcels[0] = parcels[k];
		std::vector<float> met = GetMetInput(run, downWeight, middles[k]);
		for (size_t i = 0; i < inner; i++)
			uses[k]->credit += pulls[k][i] * met[i];
		ys[k].resize(inner);
		for (size_t i = 0; i < inner; i++)
			ys[k][i] = part * pulls[k][i] * GetSilu(gates[k][i]);
	}
	Pulls back = PullMatrix(work, upWeight, expert, ys, xs, parcels);
	for (size_t k = 0; k < count; k++)
	{
		uses[k]->parcels[1] = parcels[k];
		uses[k]->up = std::move(back[k]);
	}
	if (!work.halves)
		return;
	for (size_t k = 0; k < count; k++)
		for (size_t i = 0; i < inner; i++)
			ys[k][i] = 0.5 * pulls[k][i] * GetSigmoid(gates[k][i]) * ups[k][i];
	back = PullMatrix(work, gateWeight, expert, ys, xs, parcels);
	for (size_t k = 0; k < count; k++)
	{
		uses[k]->parcels[2] = parcels[k];
		uses[k]->gate = std::move(back[k]);
	}
}

// Asks the disk for the experts a layer used, before anyone waits for them.
inline void FetchExperts(const PathWork& work, uint32_t index)
{
#ifdef __linux__
	const LayerWeights& layer = work.run->model->layers[index];
	std::vector<bool> used(work.run->model->config.experts, false);
	for (const WordRecord& word : *work.words)
		for (uint32_t expert : word.layers[index].chosen)
			used[expert] = true;
	const WeightView* views[3] = { &layer.expertGate, &layer.expertUp, &layer.expertDown };
	#pragma omp parallel for schedule(dynamic, 4)
	for (int64_t i = 0; i < (int64_t)used.size() * 3; i++)
	{
		if (!used[i / 3])
			continue;
		const WeightView& w = *views[i % 3];
		uintptr_t first = (uintptr_t)GetWeightRow(w, i / 3, 0) & ~(uintptr_t)4095, last = (uintptr_t)GetWeightRow(w, i / 3, 0) + w.rows * w.rowBytes;
		for (; first < last; first += 128 << 10)
			madvise((void*)first, std::min<uintptr_t>(last - first, 128 << 10), MADV_WILLNEED);
	}
#endif
}

inline void PullExperts(PathTrace& trace, PathWork& work, uint32_t index)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[index];
	size_t count = work.words->size(), each = (size_t)c.expertsUsed + 1; // The shared one goes last.
	FetchExperts(work, index);
	Pulls blocks(count);
	std::vector<const float*> xs(count), states(count);
	std::vector<ExpertUse> uses(count * each);
	uint32_t misses = 0;
	#pragma omp parallel for schedule(dynamic, 1) reduction(+ : misses) if (count > 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		const LayerRecord& record = (*work.words)[t].layers[index];
		xs[t] = record.expertInput;
		states[t] = record.middle;
		blocks[t] = GatherStreams(c, work.pull[t], record.expertInject);
		if (IsZero(blocks[t]))
		{
			blocks[t].clear();
			continue;
		}
		std::vector<float> x(record.expertInput, record.expertInput + c.hidden);
		uint32_t missed = 0;
		std::vector<float> shares = GetExpertWeights(run, layer, x, record.chosen, missed);
		misses += missed;
		for (size_t i = 0; i < each; i++)
		{
			ExpertUse& use = uses[(size_t)t * each + i];
			use.word = (size_t)t;
			use.index = i < shares.size() ? record.chosen[i] : 0;
			use.weight = i < shares.size() ? shares[i] : GetSharedWeight(run, layer, x);
		}
	}
	trace.routeMisses += misses;
	std::vector<std::vector<ExpertUse*>> users(c.experts);
	std::vector<ExpertUse*> all;
	std::vector<uint32_t> needed;
	for (size_t t = 0; t < count; t++)
	{
		if (blocks[t].empty())
			continue;
		for (size_t i = 0; i + 1 < each; i++)
			users[uses[t * each + i].index].push_back(&uses[t * each + i]);
		all.push_back(&uses[t * each + each - 1]);
	}
	for (uint32_t e = 0; e < c.experts; e++)
		if (!users[e].empty())
			needed.push_back(e);
	std::stable_sort(needed.begin(), needed.end(), [&](uint32_t a, uint32_t b) { return users[a].size() > users[b].size(); }); // The long ones first.
	#pragma omp parallel for schedule(dynamic, 1) if (needed.size() > 1)
	for (int64_t i = 0; i < (int64_t)needed.size(); i++)
		PullExpert(work, layer.expertGate, layer.expertUp, layer.expertDown, needed[i], users[needed[i]], blocks, xs);
	if (!all.empty())
		PullExpert(work, layer.sharedGate, layer.sharedUp, layer.sharedDown, 0, all, blocks, xs);

	Pulls input(count);
	for (size_t t = 0; t < count; t++)
	{
		if (blocks[t].empty())
			continue;
		input[t].assign(c.hidden, 0.0);
		for (size_t i = 0; i < each; i++)
		{
			ExpertUse& use = uses[t * each + i];
			AddPathPiece(trace, i + 1 < each ? PIECE_EXPERT : PIECE_SHARED, (int)index, t, use.index, use.credit);
			AddRounding(trace.inputs, use.parcels[0]);
			AddRounding(trace.inputs, use.parcels[1]);
			AddTo(input[t], use.up);
			if (!work.halves)
				continue;
			AddRounding(trace.inputs, use.parcels[2]);
			AddTo(input[t], use.gate);
		}
	}
	SpreadStreams(work, layer.ffnMix, states, input);
}

// Back through the output matrix of the heads, with their parcels, then through
// their norm and gate. Returns, by word, the pull on what each head read.
inline std::vector<std::vector<double>> PullHeads(PathTrace& trace, PathWork& work, uint32_t index)
{
	const ModelConfig& c = work.run->model->config;
	const LayerWeights& layer = work.run->model->layers[index];
	const WeightView& out = layer.linear ? layer.ssmOut : layer.attnOut;
	uint32_t heads = layer.linear ? c.ssmValueHeads : c.heads, dim = layer.linear ? c.ssmHeadDim : c.headDim;
	size_t count = work.words->size();
	Pulls blocks(count);
	std::vector<const float*> outputs(count);
	for (size_t t = 0; t < count; t++)
	{
		const WordRecord& word = (*work.words)[t];
		blocks[t] = GatherStreams(c, work.pull[t], word.layers[index].blockInject);
		if (IsZero(blocks[t]))
			blocks[t].clear();
		outputs[t] = word.probe.layers[index].output.data();
	}
	std::vector<double> parcels;
	Pulls reads = PullMatrix(work, out, 0, blocks, outputs, parcels);
	for (size_t t = 0; t < count; t++)
	{
		if (reads[t].empty())
			continue;
		const MemoryProbe::Layer& probe = (*work.words)[t].probe.layers[index];
		std::vector<double>& pull = reads[t];
		AddRounding(trace.inputs, parcels[t]);
		std::vector<float> met = GetMetInput(*work.run, out, probe.output.data());
		for (uint32_t h = 0; h < heads; h++)
		{
			double credit = 0;
			for (size_t i = (size_t)h * dim; i < (size_t)(h + 1) * dim; i++)
				credit += pull[i] * met[i];
			AddPathPiece(trace, layer.linear ? PIECE_LINEAR_HEAD : PIECE_ATTENTION_HEAD, (int)index, t, h, credit);
		}
		for (size_t i = 0; i < pull.size(); i++)
			pull[i] = probe.read[i] != 0 ? pull[i] * ((double)probe.output[i] / probe.read[i]) : 0.0;
	}
	return reads;
}

// Back through the matrix that made the values, then to the streams.
inline void SpreadPulls(PathTrace& trace, PathWork& work, const WeightView& w, const MixerWeights& mixer, const Pulls& values, const std::vector<const float*>& xs, const std::vector<const float*>& states)
{
	std::vector<double> parcels;
	Pulls inputs = PullMatrix(work, w, 0, values, xs, parcels);
	for (size_t t = 0; t < values.size(); t++)
		if (!values[t].empty())
			AddRounding(trace.inputs, parcels[t]);
	SpreadStreams(work, mixer, states, inputs);
}

inline void PullAttention(PathTrace& trace, PathWork& work, uint32_t index)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[index];
	size_t count = work.words->size(), stride = (size_t)c.kvHeads * c.headDim;
	std::vector<std::vector<double>> reads = PullHeads(trace, work, index);
	std::vector<std::vector<double>> values(count, std::vector<double>(stride, 0.0));
	for (size_t t = 0; t < count; t++)
	{
		if (reads[t].empty())
			continue;
		const MemoryProbe::Layer& probe = (*work.words)[t].probe.layers[index];
		for (uint32_t h = 0; h < c.heads; h++)
		{
			size_t base = (size_t)(h / (c.heads / c.kvHeads)) * c.headDim;
			for (size_t j = 0; j < probe.visible.size(); j++)
			{
				double weight = probe.weights[(size_t)h * probe.visible.size() + j];
				double* value = values[probe.visible[j]].data() + base;
				for (uint32_t i = 0; i < c.headDim; i++)
					value[i] += weight * reads[t][(size_t)h * c.headDim + i];
			}
		}
	}
	std::vector<float> plain(stride);
	std::vector<const float*> xs(count), states(count);
	for (size_t t = 0; t < count; t++)
	{
		const LayerRecord& record = (*work.words)[t].layers[index];
		xs[t] = record.blockInput;
		states[t] = record.start;
		if (IsZero(values[t]))
		{
			values[t].clear();
			continue;
		}
		RunMatVec(run.storage, layer.attnV, 0, record.blockInput, plain.data());
		double parcel = 0;
		for (size_t i = 0; i < stride; i++)
			parcel += values[t][i] * ((double)run.attention[index].values[t * stride + i] - plain[i]);
		AddRounding(trace.halves, parcel);
	}
	SpreadPulls(trace, work, layer.attnV, layer.attnMix, values, xs, states);
}

// sigmoid of the value channels' convolution, which is silu(sum) / sum.
inline std::vector<double> GetValueSlopes(const RunState& run, const LayerWeights& layer, const WeightView& project, const std::vector<WordRecord>& words, uint32_t index)
{
	const ModelConfig& c = run.model->config;
	uint32_t valueDim = GetSsmValueDim(c), first = 2 * GetSsmKeyDim(c);
	std::vector<float> projected(words.size() * valueDim);
	std::vector<double> out(projected.size());
	#pragma omp parallel for schedule(dynamic, 1) if (words.size() > 1)
	for (int64_t t = 0; t < (int64_t)words.size(); t++)
		RunMatVec(run.storage, project, 0, words[t].layers[index].blockInput, projected.data() + t * valueDim);
	for (size_t t = 0; t < words.size(); t++)
		for (uint32_t i = 0; i < valueDim; i++)
		{
			const float* taps = GetReals(layer.ssmConv) + (size_t)(first + i) * c.ssmKernel;
			double sum = 0;
			for (uint32_t back = 0; back < c.ssmKernel && back <= t; back++)
				sum += (double)taps[c.ssmKernel - 1 - back] * projected[(t - back) * valueDim + i];
			out[t * valueDim + i] = 1.0 / (1.0 + std::exp(-sum));
		}
	return out;
}

inline void PullMemory(PathTrace& trace, PathWork& work, uint32_t index)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[index];
	size_t count = work.words->size();
	uint32_t dim = c.ssmHeadDim, valueDim = GetSsmValueDim(c), first = 2 * GetSsmKeyDim(c);
	std::vector<std::vector<double>> reads = PullHeads(trace, work, index);
	if (std::all_of(reads.begin(), reads.end(), [](const std::vector<double>& read) { return read.empty(); }))
		return;
	std::vector<std::vector<double>> values(count, std::vector<double>(valueDim, 0.0));
	double readScale = 1.0 / std::sqrt((double)dim);
	#pragma omp parallel for schedule(static) if (count * valueDim * dim > 100000)
	for (int h = 0; h < (int)c.ssmValueHeads; h++)
	{
		std::vector<double> memory((size_t)dim * dim, 0.0); // Pull on the memory after the word.
		for (size_t t = count; t-- > 0;)
		{
			const MemoryProbe::Layer& probe = (*work.words)[t].probe.layers[index];
			const float* q = probe.queries.data() + (size_t)((uint32_t)h % c.ssmKeyHeads) * dim;
			const float* k = probe.keys.data() + (size_t)((uint32_t)h % c.ssmKeyHeads) * dim;
			double decay = probe.decay[(size_t)h], rate = probe.rate[(size_t)h];
			for (uint32_t j = 0; j < dim; j++)
			{
				double* row = memory.data() + (size_t)j * dim;
				if (!reads[t].empty())
					for (uint32_t i = 0; i < dim; i++)
						row[i] += reads[t][(size_t)h * dim + j] * q[i] * readScale;
				double met = 0;
				for (uint32_t i = 0; i < dim; i++)
					met += row[i] * k[i];
				values[t][(size_t)h * dim + j] = rate * met;
				for (uint32_t i = 0; i < dim; i++)
					row[i] = decay * (row[i] - rate * met * k[i]);
			}
		}
	}
	WeightView project = TakeRows(layer.ssmQkv, first, valueDim);
	std::vector<double> slopes = GetValueSlopes(run, layer, project, *work.words, index);
	std::vector<std::vector<double>> projected(count, std::vector<double>(valueDim, 0.0));
	for (size_t t = 0; t < count; t++)
		for (uint32_t i = 0; i < valueDim; i++)
		{
			const float* taps = GetReals(layer.ssmConv) + (size_t)(first + i) * c.ssmKernel;
			for (uint32_t back = 0; back < c.ssmKernel && back <= t; back++)
				projected[t - back][i] += taps[c.ssmKernel - 1 - back] * slopes[t * valueDim + i] * values[t][i];
		}
	std::vector<const float*> xs(count), states(count);
	for (size_t t = 0; t < count; t++)
	{
		const LayerRecord& record = (*work.words)[t].layers[index];
		xs[t] = record.blockInput;
		states[t] = record.start;
		if (IsZero(projected[t]))
			projected[t].clear();
	}
	SpreadPulls(trace, work, project, layer.attnMix, projected, xs, states);
}

// Redoes AddPle for every word and keeps what the way back needs.
inline bool ReadPle(PathTrace& trace, PathWork& work, std::string& error)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[(size_t)c.pleLayer];
	uint32_t wide = GetWideDim(c);
	NgramWindow window;
	std::vector<uint32_t> rows;
	std::vector<std::vector<double>> normed;
	std::vector<float> taps(c.pleKernel);
	for (const WordRecord& word : *work.words)
	{
		const LayerRecord& record = word.layers[(size_t)c.pleLayer];
		PleRecord ple;
		HashNgram(c, window, word.token, rows);
		PushToken(window, word.token);
		if (!ReadNgramRows(run.model->pleTable, rows, ple.embedding))
		{
			error = "a row of the n-gram table cannot be read";
			return false;
		}
		std::vector<float> key(wide), query(record.before, record.before + wide);
		ple.value.resize(c.hidden);
		RunMatVec(run.storage, layer.pleKey, 0, ple.embedding.data(), key.data());
		RunMatVec(run.storage, layer.pleValue, 0, ple.embedding.data(), ple.value.data());
		NormStreams(c, key, layer.pleNormKey);
		NormStreams(c, query, layer.pleNormQuery);
		std::vector<double> gated(wide);
		ple.way.resize(wide);
		for (uint32_t s = 0; s < c.streams; s++)
		{
			size_t base = (size_t)s * c.hidden;
			float similarity = (float)SumProducts(key.data() + base, query.data() + base, c.hidden) / std::sqrt((float)c.hidden);
			float root = std::sqrt(std::max(std::fabs(similarity), 1e-6f));
			ple.gate.push_back(GetSigmoid(similarity < 0 ? -root : similarity > 0 ? root : 0.0f));
			double mean = 0;
			for (uint32_t i = 0; i < c.hidden; i++)
			{
				gated[base + i] = ple.gate[s] * ple.value[i];
				mean += gated[base + i] * gated[base + i] / c.hidden;
			}
			for (uint32_t i = 0; i < c.hidden; i++)
				ple.way[base + i] = GetReals(layer.pleNormConv)[base + i] / std::sqrt(mean + (double)c.normEps);
		}
		normed.push_back(gated);
		for (uint32_t i = 0; i < wide; i++)
			normed.back()[i] *= ple.way[i];
		size_t now = normed.size() - 1;
		for (uint32_t channel = 0; channel < wide; channel++)
		{
			DecodeRow(layer.pleConv.type, GetWeightRow(layer.pleConv, 0, channel), c.pleKernel, taps.data());
			double sum = 0;
			for (uint32_t k = 0; k < c.pleKernel; k++)
			{
				size_t back = (size_t)(c.pleKernel - 1 - k) * c.pleNgram;
				if (back <= now)
					sum += taps[k] * normed[now - back][channel];
			}
			ple.slope.push_back(1.0 / (1.0 + std::exp(-sum)));
			ple.write.push_back(gated[channel] + sum * ple.slope.back());
		}
		std::vector<double> after(ple.write);
		for (uint32_t i = 0; i < wide; i++)
			after[i] += record.before[i];
		trace.pleGap = std::max(trace.pleGap, GetRelativeGap(after.data(), record.start, wide));
		work.ple.push_back(std::move(ple));
	}
	return true;
}

inline void PullPle(PathTrace& trace, PathWork& work)
{
	const ModelConfig& c = work.run->model->config;
	const LayerWeights& layer = work.run->model->layers[(size_t)c.pleLayer];
	uint32_t wide = GetWideDim(c);
	size_t count = work.words->size();
	std::vector<std::vector<double>> gated = work.pull; // The direct road; the convolution adds its own.
	std::vector<float> taps(c.pleKernel);
	for (uint32_t channel = 0; channel < wide; channel++)
	{
		DecodeRow(layer.pleConv.type, GetWeightRow(layer.pleConv, 0, channel), c.pleKernel, taps.data());
		for (size_t t = 0; t < count; t++)
			for (uint32_t k = 0; k < c.pleKernel; k++)
			{
				size_t back = (size_t)(c.pleKernel - 1 - k) * c.pleNgram;
				if (back <= t)
					gated[t - back][channel] += work.pull[t][channel] * work.ple[t].slope[channel] * taps[k] * work.ple[t - back].way[channel];
			}
	}
	trace.rows.assign(count, 0.0);
	for (size_t t = 0; t < count; t++)
	{
		double credit = 0;
		std::vector<double> value(c.hidden, 0.0);
		for (uint32_t i = 0; i < wide; i++)
		{
			credit += work.pull[t][i] * work.ple[t].write[i];
			value[i % c.hidden] += gated[t][i] * work.ple[t].gate[i / c.hidden];
		}
		AddPathPiece(trace, PIECE_PLE, c.pleLayer, t, 0, credit);
		std::vector<double> parcels, rows = PullMatrix(work, layer.pleValue, 0, { value }, { work.ple[t].embedding.data() }, parcels)[0];
		AddRounding(trace.inputs, parcels[0]);
		for (size_t i = 0; i < rows.size(); i++)
			trace.rows[t] += rows[i] * work.ple[t].embedding[i];
		if (work.keepRows)
			work.keepRows->push_back(std::move(rows));
	}
}

// If the walk stopped here: the state before the layer, plus the parcels already closed.
inline double GetBoundaryGap(const PathTrace& trace, const PathWork& work, uint32_t index)
{
	double sum = trace.inputs.sum + trace.halves.sum;
	for (double row : trace.rows)
		sum += row;
	for (size_t t = 0; t < work.words->size(); t++)
	{
		const float* state = (*work.words)[t].layers[index].before;
		for (size_t i = 0; i < work.pull[t].size(); i++)
			sum += work.pull[t][i] * state[i];
	}
	return std::fabs(sum - trace.margin);
}

// run: after the last word. words: one record per word of the text, from the first.
// work: only halves and the two keeps are read; the rest is filled here.
inline bool TracePath(PathTrace& trace, PathWork& work, const RunState& run, const std::vector<WordRecord>& words, const std::vector<float>& residual, const std::vector<float>& logits, uint32_t a, uint32_t b, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	if (words.empty() || words.size() != run.position || a >= c.vocab || b >= c.vocab || a == b)
	{
		error = "the path needs every word of the text and two different words";
		return false;
	}
	trace = PathTrace{};
	trace.margin = (double)logits[a] - (double)logits[b];
	trace.layerGap.assign(c.layers, 0.0);
	work.run = &run;
	work.words = &words;
	if (c.pleLayer >= 0 && !ReadPle(trace, work, error))
		return false;

	std::vector<double> difference = DecodeDifference(model.output, a, b);
	std::vector<float> last;
	MixStreams(run, model.headMix, residual, last, nullptr);
	std::vector<float> met = GetMetInput(run, model.output, last.data());
	double parcel = 0;
	for (uint32_t i = 0; i < c.hidden; i++)
		parcel += difference[i] * ((double)met[i] - last[i]);
	AddRounding(trace.inputs, parcel);
	work.pull.assign(words.size(), std::vector<double>(GetWideDim(c), 0.0));
	work.pull.back() = MakeFinalDirection(run, residual, difference);

	if (work.keep)
		work.keep->assign(c.layers, {});
	for (uint32_t i = c.layers; i-- > 0;)
	{
		PullExperts(trace, work, i);
		if (model.layers[i].linear)
			PullMemory(trace, work, i);
		else
			PullAttention(trace, work, i);
		if ((int32_t)i == c.pleLayer)
			PullPle(trace, work);
		trace.layerGap[i] = GetBoundaryGap(trace, work, i);
		if (work.keep)
			(*work.keep)[i] = work.pull;
	}

	trace.sum = trace.inputs.sum + trace.halves.sum;
	trace.sizes = trace.inputs.sizes + trace.halves.sizes;
	for (size_t t = 0; t < words.size(); t++)
	{
		double entry = 0;
		for (uint32_t s = 0; s < c.streams; s++)
		{
			double stream = 0;
			for (size_t i = (size_t)s * c.hidden; i < (size_t)(s + 1) * c.hidden; i++)
				stream += work.pull[t][i] * words[t].entry[i];
			entry += stream;
			trace.sizes += std::fabs(stream);
		}
		trace.entries.push_back(entry);
		trace.sum += entry;
	}
	for (double row : trace.rows)
	{
		trace.sum += row;
		trace.sizes += std::fabs(row);
	}
	return true;
}

inline double GetAllowedGap(const PathTrace& trace)
{
	return 1e-5 + 1e-6 * trace.sizes;
}

inline std::string WritePathPiece(const PathPiece& piece)
{
	return "{\"event\":\"path_piece\",\"kind\":\"" + std::string(PIECE_NAMES[piece.kind]) + "\",\"layer\":" + std::to_string(piece.layer) + ",\"word\":" + std::to_string(piece.word)
		+ ",\"index\":" + std::to_string(piece.index) + ",\"credit\":" + WriteReal(piece.credit) + "}";
}

inline std::string WritePath(const PathTrace& trace, bool halves)
{
	return "{\"event\":\"path\",\"convention\":\"" + std::string(halves ? "halves" : "gate_held") + "\",\"pieces\":" + std::to_string(trace.pieces.size())
		+ ",\"margin\":" + WriteReal(trace.margin) + ",\"sum\":" + WriteReal(trace.sum) + ",\"gap\":" + WriteReal(std::fabs(trace.sum - trace.margin))
		+ ",\"allowed\":" + WriteReal(GetAllowedGap(trace)) + ",\"sizes\":" + WriteReal(trace.sizes)
		+ ",\"input_rounding\":" + WriteReal(trace.inputs.sum) + ",\"half_rounding\":" + WriteReal(trace.halves.sum) + ",\"ple_gap\":" + WriteReal(trace.pleGap)
		+ ",\"route_misses\":" + std::to_string(trace.routeMisses) + ",\"entries\":" + WriteReals(trace.entries.data(), trace.entries.size(), 9)
		+ ",\"rows\":" + WriteReals(trace.rows.data(), trace.rows.size(), 9) + ",\"layer_gap\":" + WriteReals(trace.layerGap.data(), trace.layerGap.size(), 4);
}
