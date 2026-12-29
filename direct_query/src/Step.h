#pragma once
// One token through the whole model, bit for bit the reference engine's scalar step.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "Ngram.h"
#include "Ops.h"
#include "Sockets.h"

struct LinearState
{
	std::vector<float> conv;   // [kernel - 1][channels], oldest first.
	std::vector<float> memory; // [value heads][value dim][key dim].
};

// Where a file has the key and the value of one position (Reading.h).
struct PastRow
{
	const void* key = nullptr;
	const void* value = nullptr;
	bool half = false; // 16-bit floats, opened by who reads them.
};

struct AttentionState
{
	std::vector<PastRow> past;    // The first positions, if they are in files: the lists below then start after them.
	std::vector<float> keys;      // [position][kv heads][head dim], rotated.
	std::vector<float> values;    // [position][kv heads][head dim].
	std::vector<float> indexKeys; // [position][index dim], raw, from `indexFrom` on.
	std::vector<float> blockKeys; // [block][index dim], pooled, normed, rotated.
	uint32_t blocks = 0;
	uint32_t indexFrom = 0;
	uint32_t seenFrom = 0; // For tests: positions before it are not read.
	uint32_t kept = 0;     // The first positions are a memory (FireOnce.h): the indexer never hides them.
	std::vector<std::shared_ptr<const void>> files; // Keeps them open.
};

// `count` values of a list in a file, from the one at `offset`. `room` holds them when they are 16-bit floats.
inline const float* OpenReals(const void* list, bool half, size_t offset, uint32_t count, float* room)
{
	if (!half)
		return (const float*)list + offset;
	const uint16_t* from = (const uint16_t*)list + offset;
	uint32_t i = 0;
	for (; i + 8 <= count; i += 8)
		_mm256_storeu_ps(room + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(from + i))));
	for (; i < count; i++)
		room[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(from[i])));
	return room;
}

// `dim` values of the key or the value of a position. `room` holds them when they come from a file.
inline const float* GetPast(const AttentionState& state, bool value, uint32_t position, size_t stride, size_t offset, uint32_t dim, float* room)
{
	if (position >= state.past.size())
		return (value ? state.values : state.keys).data() + (position - state.past.size()) * stride + offset;
	const PastRow& row = state.past[position];
	return OpenReals(value ? row.value : row.key, row.half, offset, dim, room);
}

inline const float* GetIndexKey(const AttentionState& state, uint32_t position, uint32_t dim)
{
	return state.indexKeys.data() + (size_t)(position - state.indexFrom) * dim;
}

// Optional copy of the intermediates, for tests.
struct StepTrace
{
	struct Mark
	{
		const char* name;
		int layer;
		size_t start;
		size_t count;
	};
	std::vector<Mark> marks;
	std::vector<float> values;
};

// Optional copy of what each layer did to its memory with the last token, for MemoryTrace.h.
struct MemoryProbe
{
	struct Layer
	{
		std::vector<float> decay, rate;          // [value heads]
		std::vector<float> queries, keys, values; // [heads][head dim], as they met the memory.
		std::vector<float> read;                 // Out of the memory, before the norm. Attention: before the gate.
		std::vector<float> output;               // After the norm and the gate.
		std::vector<uint32_t> visible;           // Attention: the positions read.
		std::vector<float> weights;              // Attention: [heads][visible]
	};
	std::vector<Layer> layers;
};

struct RunState
{
	const Model* model = nullptr;
	Storage storage = STORAGE_FLOAT32;
	YarnRope yarn;
	uint32_t maxContext = 0;
	uint32_t position = 0;
	std::vector<LinearState> linear;       // One per layer; attention layers stay empty.
	std::vector<AttentionState> attention; // One per layer; linear layers stay empty.
	NgramWindow ngram;
	std::vector<float> pleHistory; // Ring of GetPleHistory() vectors of the wide dim.
	uint32_t pleNext = 0;          // Oldest slot of the ring, the next one to overwrite.
	StepTrace* trace = nullptr;
	MemoryProbe* probe = nullptr;
	const Sockets* sockets = nullptr; // May be null: what is plugged in the heads and experts.
	bool touched = false;             // Some plug changed a word this state has read.
};

inline void TraceReals(RunState& run, const char* name, int layer, const std::vector<float>& values)
{
	if (!run.trace)
		return;
	run.trace->marks.push_back({ name, layer, run.trace->values.size(), values.size() });
	run.trace->values.insert(run.trace->values.end(), values.begin(), values.end());
}

inline void TraceIds(RunState& run, const char* name, const uint32_t* ids, size_t count)
{
	if (!run.trace)
		return;
	std::vector<float> values(count);
	for (size_t i = 0; i < count; i++)
		values[i] = (float)ids[i];
	TraceReals(run, name, -1, values);
}

inline void ResetState(RunState& run)
{
	const ModelConfig& c = run.model->config;
	run.position = 0;
	run.touched = false;
	run.linear.assign(c.layers, LinearState{});
	run.attention.assign(c.layers, AttentionState{});
	for (uint32_t i = 0; i < c.layers; i++)
	{
		if (!run.model->layers[i].linear)
			continue;
		run.linear[i].conv.assign((size_t)(c.ssmKernel - 1) * GetSsmChannels(c), 0.0f);
		run.linear[i].memory.assign((size_t)c.ssmValueHeads * c.ssmHeadDim * c.ssmHeadDim, 0.0f);
	}
	run.ngram = NgramWindow{};
	run.pleNext = 0;
	run.pleHistory.clear();
	if (c.pleLayer >= 0)
		run.pleHistory.assign((size_t)GetPleHistory(c) * GetWideDim(c), 0.0f);
}

// One head of the word being read.
inline void PlugPiece(const RunState& run, AddressKind kind, uint32_t layer, uint32_t index, float* result, uint32_t dim)
{
	if (!run.sockets)
		return;
	for (const Plug& plug : run.sockets->plugs)
		if (plug.kind == kind && plug.layer == layer && plug.index == index)
			ApplyPlug(*run.sockets, plug, run.position, result, dim);
}

// Set model.config.ropeScale before this call if YaRN is wanted.
inline void StartRun(RunState& run, const Model& model, Storage storage, uint32_t maxContext)
{
	run = RunState{};
	run.model = &model;
	run.storage = storage;
	run.maxContext = maxContext;
	run.yarn = MakeYarn(model.config.ropeScale, model.config.rotaryDim, model.config.ropeTheta);
	ResetState(run);
}

// Each stream has its own RMS; gamma covers the whole wide vector.
inline void NormStreams(const ModelConfig& c, std::vector<float>& wide, const WeightView& gamma)
{
	for (uint32_t s = 0; s < c.streams; s++)
		ScaleRmsNorm(wide.data() + (size_t)s * c.hidden, c.hidden, GetReals(gamma) + (size_t)s * c.hidden, c.normEps);
}

// Four streams -> one input for the block, plus the raw weights of the way back.
inline void MixStreams(const RunState& run, const MixerWeights& mixer, const std::vector<float>& residual, std::vector<float>& mixed, std::vector<float>* inject)
{
	const ModelConfig& c = run.model->config;
	float streams = (float)c.streams;
	std::vector<float> normed = residual;
	NormStreams(c, normed, mixer.norm);

	std::vector<float> low(c.mixRank);
	std::vector<float> gate(GetWideDim(c));
	RunMatVec(run.storage, mixer.down, 0, normed.data(), low.data());
	for (float& value : low)
		value = GetSilu(value / streams);
	RunMatVec(run.storage, mixer.up, 0, low.data(), gate.data());

	mixed.resize(c.hidden);
	for (uint32_t i = 0; i < c.hidden; i++)
	{
		float sum = 0;
		for (size_t at = i; at < normed.size(); at += c.hidden)
			sum += normed[at] * GetSigmoid(gate[at]);
		mixed[i] = sum / streams;
	}
	if (inject)
	{
		inject->resize(c.streams);
		RunMatVec(run.storage, mixer.inject, 0, normed.data(), inject->data());
	}
}

// 2 * sigmoid: a zero weight is a plain residual sum.
inline void AddToStreams(const ModelConfig& c, std::vector<float>& residual, const std::vector<float>& block, const std::vector<float>& inject)
{
	for (uint32_t s = 0; s < c.streams; s++)
	{
		float weight = 2.0f * GetSigmoid(inject[s] / (float)c.streams);
		for (uint32_t i = 0; i < c.hidden; i++)
			residual[(size_t)s * c.hidden + i] += block[i] * weight;
	}
}

inline bool AddPle(RunState& run, const LayerWeights& layer, int32_t token, std::vector<float>& residual, std::string& error)
{
	const ModelConfig& c = run.model->config;
	uint32_t wide = GetWideDim(c);
	std::vector<uint32_t> rows;
	std::vector<float> embedding;
	HashNgram(c, run.ngram, token, rows);
	PushToken(run.ngram, token);
	if (!ReadNgramRows(run.model->pleTable, rows, embedding))
	{
		error = "a row of the n-gram table cannot be read";
		return false;
	}

	std::vector<float> key(wide);
	std::vector<float> value(c.hidden);
	std::vector<float> query = residual;
	RunMatVec(run.storage, layer.pleKey, 0, embedding.data(), key.data());
	RunMatVec(run.storage, layer.pleValue, 0, embedding.data(), value.data());
	NormStreams(c, key, layer.pleNormKey);
	NormStreams(c, query, layer.pleNormQuery);

	// One gate per stream: sigmoid of the signed square root of the similarity.
	std::vector<float> gated(wide);
	for (uint32_t s = 0; s < c.streams; s++)
	{
		size_t base = (size_t)s * c.hidden;
		float similarity = (float)SumProducts(key.data() + base, query.data() + base, c.hidden) / std::sqrt((float)c.hidden);
		float root = std::sqrt(std::max(std::fabs(similarity), 1e-6f));
		float sign = similarity < 0 ? -1.0f : similarity > 0 ? 1.0f : 0.0f;
		float gate = GetSigmoid(sign * root);
		for (uint32_t i = 0; i < c.hidden; i++)
			gated[base + i] = value[i] * gate;
	}
	std::vector<float> normed = gated;
	NormStreams(c, normed, layer.pleNormConv);

	// Causal convolution per channel; tap k reads (kernel - 1 - k) * ngram tokens back.
	uint32_t history = GetPleHistory(c);
	std::vector<float> taps(c.pleKernel);
	for (uint32_t channel = 0; channel < wide; channel++)
	{
		DecodeRow(layer.pleConv.type, GetWeightRow(layer.pleConv, 0, channel), c.pleKernel, taps.data());
		float sum = 0;
		for (uint32_t k = 0; k < c.pleKernel; k++)
		{
			uint32_t back = (c.pleKernel - 1 - k) * c.pleNgram;
			float past = normed[channel];
			if (back > 0)
				past = run.pleHistory[(size_t)((run.pleNext + history - back) % history) * wide + channel];
			sum += taps[k] * past;
		}
		residual[channel] += gated[channel] + GetSilu(sum);
	}
	if (history > 0)
	{
		std::copy(normed.begin(), normed.end(), run.pleHistory.begin() + (size_t)run.pleNext * wide);
		run.pleNext = (run.pleNext + 1) % history;
	}
	return true;
}

// Gated DeltaNet: decay the memory, correct it towards v on key k, read it with q.
inline void RunLinearAttention(RunState& run, const LayerWeights& layer, LinearState& state, const std::vector<float>& x, std::vector<float>& out)
{
	const ModelConfig& c = run.model->config;
	uint32_t channels = GetSsmChannels(c);
	uint32_t keyDim = GetSsmKeyDim(c);
	uint32_t valueDim = GetSsmValueDim(c);
	uint32_t dim = c.ssmHeadDim;
	uint32_t past = c.ssmKernel - 1;

	std::vector<float> projected(channels), gate(valueDim), alpha(c.ssmValueHeads), beta(c.ssmValueHeads);
	RunMatVec(run.storage, layer.ssmQkv, 0, x.data(), projected.data());
	RunMatVec(run.storage, layer.ssmGate, 0, x.data(), gate.data());
	RunMatVec(run.storage, layer.ssmAlpha, 0, x.data(), alpha.data());
	RunMatVec(run.storage, layer.ssmBeta, 0, x.data(), beta.data());

	// The current token enters the sum first, then the past, oldest first.
	std::vector<float> qkv(channels);
	for (uint32_t channel = 0; channel < channels; channel++)
	{
		const float* taps = GetReals(layer.ssmConv) + (size_t)channel * c.ssmKernel;
		float sum = taps[past] * projected[channel];
		for (uint32_t k = 0; k < past; k++)
			sum += taps[k] * state.conv[(size_t)k * channels + channel];
		qkv[channel] = GetSilu(sum);
	}
	if (past > 0)
	{
		state.conv.erase(state.conv.begin(), state.conv.begin() + channels);
		state.conv.insert(state.conv.end(), projected.begin(), projected.end());
	}

	float* queries = qkv.data();
	float* keys = queries + keyDim;
	float* values = keys + keyDim;
	for (uint32_t at = 0; at < 2 * keyDim; at += dim)
		ScaleL2Norm(queries + at, dim, c.normEps);

	std::vector<float> read(valueDim);
	float readScale = 1.0f / std::sqrt((float)dim);
	MemoryProbe::Layer* probe = nullptr;
	if (run.probe)
	{
		probe = &run.probe->layers[(size_t)(&state - run.linear.data())];
		*probe = MemoryProbe::Layer{};
		probe->queries.assign(queries, keys);
		probe->keys.assign(keys, values);
		probe->values.assign(values, values + valueDim);
	}
	for (uint32_t h = 0; h < c.ssmValueHeads; h++)
	{
		const float* q = queries + (size_t)(h % c.ssmKeyHeads) * dim;
		const float* k = keys + (size_t)(h % c.ssmKeyHeads) * dim;
		const float* v = values + (size_t)h * dim;
		float* result = read.data() + (size_t)h * dim;
		float decay = std::exp(GetReals(layer.ssmA)[h] * GetSoftplus(alpha[h] + GetReals(layer.ssmDt)[h]));
		float rate = GetSigmoid(beta[h]);
		for (uint32_t j = 0; j < dim; j++)
		{
			float* row = state.memory.data() + ((size_t)h * dim + j) * dim;
			for (uint32_t i = 0; i < dim; i++)
				row[i] *= decay;
			float known = (float)SumProducts(row, k, dim);
			float delta = (v[j] - known) * rate;
			for (uint32_t i = 0; i < dim; i++)
				row[i] += delta * k[i];
			result[j] = (float)SumProducts(row, q, dim) * readScale;
		}
		if (probe)
		{
			probe->decay.push_back(decay);
			probe->rate.push_back(rate);
			probe->read.insert(probe->read.end(), result, result + dim);
		}
		ScaleRmsNorm(result, dim, GetReals(layer.ssmNorm), c.normEps);
		for (uint32_t j = 0; j < dim; j++)
			result[j] *= GetSigmoid(gate[(size_t)h * dim + j]);
		PlugPiece(run, ADDRESS_HEAD, (uint32_t)(&state - run.linear.data()), h, result, dim);
	}
	if (probe)
		probe->output = read;
	out.resize(c.hidden);
	RunMatVec(run.storage, layer.ssmOut, 0, read.data(), out.data());
}

// Pools every block of positions that is complete and not pooled yet.
inline void PoolIndexBlocks(const RunState& run, const LayerWeights& layer, AttentionState& state, uint32_t complete)
{
	const ModelConfig& c = run.model->config;
	for (; state.blocks < complete; state.blocks++)
	{
		uint32_t firstPosition = state.blocks * c.blockSize;
		std::vector<float> pooled(c.indexDim, 0.0f);
		for (uint32_t t = 0; t < c.blockSize; t++)
		{
			const float* key = GetIndexKey(state, firstPosition + t, c.indexDim);
			for (uint32_t i = 0; i < c.indexDim; i++)
				pooled[i] += key[i] / (float)c.blockSize;
		}
		ScaleRmsNorm(pooled.data(), c.indexDim, GetReals(layer.indexKNorm), c.normEps);
		RotateHeads(pooled.data(), 1, c.indexDim, c.rotaryDim, firstPosition, c.ropeTheta, run.yarn);
		if (run.storage == STORAGE_DECODE)
			RoundHalfList(pooled);
		state.blockKeys.insert(state.blockKeys.end(), pooled.begin(), pooled.end());
	}
}

// Everything while it fits the budget; then the best blocks plus the incomplete tail.
inline std::vector<uint32_t> SelectPositions(const ModelConfig& c, const AttentionState& state, const std::vector<float>& indexQuery, uint32_t count)
{
	std::vector<uint32_t> positions;
	uint32_t complete = count / c.blockSize;
	uint32_t budget = c.indexTopK / c.blockSize;
	std::vector<bool> chosen(complete, true);
	if (complete > budget)
	{
		std::vector<std::pair<float, uint32_t>> ranking(complete);
		for (uint32_t b = 0; b < complete; b++)
		{
			float score = 0;
			for (uint32_t h = 0; h < c.indexHeads; h++)
			{
				float match = (float)SumProducts(indexQuery.data() + (size_t)h * c.indexDim, state.blockKeys.data() + (size_t)b * c.indexDim, c.indexDim);
				score += match > 0 ? match : 0.0f;
			}
			ranking[b] = { (b + 1) * c.blockSize <= state.kept ? INFINITY : score, b };
		}
		// Equal scores: the older block wins.
		std::sort(ranking.begin(), ranking.end(), [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b)
		{
			return a.first != b.first ? a.first > b.first : a.second < b.second;
		});
		for (uint32_t i = budget; i < complete; i++)
			chosen[ranking[i].second] = false;
	}
	for (uint32_t p = state.seenFrom; p < count; p++)
	{
		if (p / c.blockSize >= complete || chosen[p / c.blockSize])
			positions.push_back(p);
	}
	return positions;
}

inline void RunAttention(RunState& run, const LayerWeights& layer, AttentionState& state, const std::vector<float>& x, std::vector<float>& out)
{
	const ModelConfig& c = run.model->config;
	uint32_t dim = c.headDim;
	uint32_t position = run.position;
	std::vector<float> queryGate((size_t)c.heads * 2 * dim), key((size_t)c.kvHeads * dim), value((size_t)c.kvHeads * dim);
	RunMatVec(run.storage, layer.attnQ, 0, x.data(), queryGate.data());
	RunMatVec(run.storage, layer.attnK, 0, x.data(), key.data());
	RunMatVec(run.storage, layer.attnV, 0, x.data(), value.data());

	// Heads of queryGate are 2 * dim wide: q, then its output gate.
	for (uint32_t h = 0; h < c.heads; h++)
		ScaleRmsNorm(queryGate.data() + (size_t)h * 2 * dim, dim, GetReals(layer.attnQNorm), c.normEps);
	for (uint32_t h = 0; h < c.kvHeads; h++)
		ScaleRmsNorm(key.data() + (size_t)h * dim, dim, GetReals(layer.attnKNorm), c.normEps);
	RotateHeads(queryGate.data(), c.heads, 2 * dim, c.rotaryDim, position, c.ropeTheta, run.yarn);
	RotateHeads(key.data(), c.kvHeads, dim, c.rotaryDim, position, c.ropeTheta, run.yarn);
	if (run.storage == STORAGE_DECODE)
	{
		RoundHalfList(key);
		RoundHalfList(value);
	}
	state.keys.insert(state.keys.end(), key.begin(), key.end());
	state.values.insert(state.values.end(), value.begin(), value.end());

	std::vector<float> indexQuery((size_t)c.indexHeads * c.indexDim), indexKey(c.indexDim);
	RunMatVec(run.storage, layer.indexQ, 0, x.data(), indexQuery.data());
	RunMatVec(run.storage, layer.indexK, 0, x.data(), indexKey.data());
	state.indexKeys.insert(state.indexKeys.end(), indexKey.begin(), indexKey.end());
	for (uint32_t h = 0; h < c.indexHeads; h++)
		ScaleRmsNorm(indexQuery.data() + (size_t)h * c.indexDim, c.indexDim, GetReals(layer.indexQNorm), c.normEps);
	RotateHeads(indexQuery.data(), c.indexHeads, c.indexDim, c.rotaryDim, position, c.ropeTheta, run.yarn);
	PoolIndexBlocks(run, layer, state, (position + 1) / c.blockSize);
	std::vector<uint32_t> visible = SelectPositions(c, state, indexQuery, position + 1);
	TraceIds(run, "visible", visible.data(), visible.size());

	std::vector<float> context((size_t)c.heads * dim, 0.0f);
	std::vector<float> scores(visible.size()), room(dim);
	float scoreScale = 1.0f / std::sqrt((float)dim);
	MemoryProbe::Layer* probe = nullptr;
	if (run.probe)
	{
		probe = &run.probe->layers[(size_t)(&state - run.attention.data())];
		*probe = MemoryProbe::Layer{};
		probe->visible = visible;
	}
	for (uint32_t h = 0; h < c.heads; h++)
	{
		const float* query = queryGate.data() + (size_t)h * 2 * dim;
		const float* gate = query + dim;
		float* result = context.data() + (size_t)h * dim;
		size_t kvOffset = (size_t)(h / (c.heads / c.kvHeads)) * dim;
		size_t kvStride = (size_t)c.kvHeads * dim;
		float best = -INFINITY;
		for (size_t j = 0; j < visible.size(); j++)
		{
			scores[j] = (float)SumProducts(query, GetPast(state, false, visible[j], kvStride, kvOffset, dim, room.data()), dim) * scoreScale;
			best = std::max(best, scores[j]);
		}
		double total = 0;
		for (float& score : scores)
		{
			score = std::exp(score - best);
			total += score;
		}
		for (size_t j = 0; j < visible.size(); j++)
		{
			float weight = (float)(scores[j] / total);
			const float* past = GetPast(state, true, visible[j], kvStride, kvOffset, dim, room.data());
			for (uint32_t i = 0; i < dim; i++)
				result[i] += weight * past[i];
			if (probe)
				probe->weights.push_back(weight);
		}
		if (probe)
			probe->read.insert(probe->read.end(), result, result + dim);
		for (uint32_t i = 0; i < dim; i++)
			result[i] *= GetSigmoid(gate[i]);
		PlugPiece(run, ADDRESS_HEAD, (uint32_t)(&state - run.attention.data()), h, result, dim);
	}
	if (probe)
		probe->output = context;
	out.resize(c.hidden);
	RunMatVec(run.storage, layer.attnOut, 0, context.data(), out.data());
}

// down(silu(gate x) * up x), the shape of both the routed and the shared expert.
inline void RunExpert(const RunState& run, const WeightView& gateWeight, const WeightView& upWeight, const WeightView& downWeight, uint64_t expert, const std::vector<float>& x, std::vector<float>& out)
{
	std::vector<float> gate(gateWeight.rows), up(upWeight.rows);
	RunMatVec(run.storage, gateWeight, expert, x.data(), gate.data());
	RunMatVec(run.storage, upWeight, expert, x.data(), up.data());
	for (size_t i = 0; i < gate.size(); i++)
		gate[i] = GetSilu(gate[i]) * up[i];
	out.resize(downWeight.rows);
	RunMatVec(run.storage, downWeight, expert, gate.data(), out.data());
}

inline void RunExperts(RunState& run, const LayerWeights& layer, const std::vector<float>& x, std::vector<float>& out)
{
	const ModelConfig& c = run.model->config;
	std::vector<float> share(c.experts);
	RunMatVec(run.storage, layer.router, 0, x.data(), share.data(), true);
	float best = *std::max_element(share.begin(), share.end());
	double total = 0;
	for (float& value : share)
	{
		value = std::exp(value - best);
		total += value;
	}
	for (float& value : share)
		value = (float)(value / total);

	// Same call as the reference on purpose: partial_sort leaves equal shares in
	// an order of its own, and that order decides both the choice and the sum.
	std::vector<uint32_t> order(c.experts);
	for (uint32_t e = 0; e < c.experts; e++)
		order[e] = e;
	std::partial_sort(order.begin(), order.begin() + c.expertsUsed, order.end(), [&](uint32_t a, uint32_t b) { return share[a] > share[b]; });
	float chosenTotal = 0;
	for (uint32_t i = 0; i < c.expertsUsed; i++)
		chosenTotal += share[order[i]];
	chosenTotal = std::max(chosenTotal, 6.103515625e-5f); // Smallest normal half.
	TraceIds(run, "experts", order.data(), c.expertsUsed);

	std::vector<float> part;
	uint32_t index = (uint32_t)(&layer - run.model->layers.data());
	out.assign(c.hidden, 0.0f);
	for (uint32_t i = 0; i < c.expertsUsed; i++)
	{
		float weight = share[order[i]] / chosenTotal;
		RunExpert(run, layer.expertGate, layer.expertUp, layer.expertDown, order[i], x, part);
		PlugPiece(run, ADDRESS_EXPERT, index, order[i], part.data(), c.hidden);
		for (uint32_t j = 0; j < c.hidden; j++)
			out[j] += weight * part[j];
	}

	float shared = 0;
	RunExpert(run, layer.sharedGate, layer.sharedUp, layer.sharedDown, 0, x, part);
	PlugPiece(run, ADDRESS_SHARED, index, 0, part.data(), c.hidden);
	RunMatVec(run.storage, layer.sharedSwitch, 0, x.data(), &shared, true);
	shared = GetSigmoid(shared);
	for (uint32_t j = 0; j < c.hidden; j++)
		out[j] += shared * part[j];
}

// Runs `token` at the next position. logits and wideOut may be null.
inline bool StepToken(RunState& run, int32_t token, std::vector<float>* logits, std::vector<float>* wideOut, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	if (run.position >= run.maxContext)
	{
		error = "the context is full";
		return false;
	}
	if (token < 0 || (uint32_t)token >= c.vocab)
	{
		error = "token out of range";
		return false;
	}

	run.touched = run.touched || ChangesWords(run.sockets, run.position, run.position + 1);
	// Every stream starts as a copy of the embedding.
	std::vector<float> residual(GetWideDim(c));
	for (uint32_t s = 0; s < c.streams; s++)
		DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)token), c.hidden, residual.data() + (size_t)s * c.hidden);

	std::vector<float> mixed, inject, block;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		if ((int32_t)i == c.pleLayer)
		{
			if (!AddPle(run, layer, token, residual, error))
				return false;
			TraceReals(run, "res_ple", i, residual);
		}
		MixStreams(run, layer.attnMix, residual, mixed, &inject);
		TraceReals(run, "attn_mixed", i, mixed);
		TraceReals(run, "attn_inject", i, inject);
		if (layer.linear)
			RunLinearAttention(run, layer, run.linear[i], mixed, block);
		else
			RunAttention(run, layer, run.attention[i], mixed, block);
		TraceReals(run, "attn_block", i, block);
		AddToStreams(c, residual, block, inject);
		TraceReals(run, "res_mid", i, residual);

		MixStreams(run, layer.ffnMix, residual, mixed, &inject);
		TraceReals(run, "ffn_mixed", i, mixed);
		TraceReals(run, "ffn_inject", i, inject);
		RunExperts(run, layer, mixed, block);
		TraceReals(run, "ffn_block", i, block);
		AddToStreams(c, residual, block, inject);
		TraceReals(run, "res_layer", i, residual);
	}
	if (wideOut)
		*wideOut = residual;
	if (logits)
	{
		MixStreams(run, model.headMix, residual, mixed, nullptr);
		logits->resize(c.vocab);
		RunMatVec(run.storage, model.output, 0, mixed.data(), logits->data());
	}
	run.position++;
	return true;
}
