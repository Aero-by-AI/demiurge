#pragma once
// Several tokens through the whole model at once, bit for bit StepToken one by one.
//
// Layer by layer: what a layer receives for token t depends only on tokens <= t in
// the layers below, already done. Inside a layer the matrices take all the tokens
// together and the memory, the keys and the n-gram history go in token order.
// KeepTokens takes back the tail of a block, for guesses that turned out wrong.

#ifdef __linux__
#include <sys/mman.h>
#endif

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "CardChoice.h"
#include "CardLinear.h"
#include "CardOutput.h"
#include "ExpertCache.h"
#include "ExpertStream.h"
#ifdef DQ_SLICES
#include "SliceCount.h"
#endif
#include "FewColumns.h"
#include "MemoryChunks.h"
#include "Step.h"

// What KeepTokens needs. Filled by RunBlock.
struct BlockUndo
{
	struct Linear
	{
		std::vector<float> conv;
		std::vector<float> memory;
		std::vector<float> projected; // [tokens][channels]
		std::vector<float> qkv;       // [tokens][channels], keys normalized.
		std::vector<float> decay;     // [tokens][value heads]
		std::vector<float> rate;      // [tokens][value heads]
	};
	uint32_t position = 0;
	std::vector<int32_t> tokens;
	std::vector<Linear> linear;
	NgramWindow ngram;
	std::vector<float> pleHistory;
	uint32_t pleNext = 0;
	std::vector<float> pleNormed; // [tokens][wide]
};

// The state after `position` tokens, without the keys and values: those can be cut later. The caller
// sets the position, RunBlock fills the rest when a block passes it.
struct BlockMark
{
	uint32_t position = 0;
	bool memories = true; // False: `linear` stays empty.
	std::vector<LinearState> linear;
	std::vector<float> pleHistory;
	uint32_t pleNext = 0;
	std::vector<float> hidden; // [wide], the state of its last token after all the layers.
};

// What the linear layers read for the tokens from `from` to `to`: enough to redo their memories.
struct BlockTail
{
	struct Layer
	{
		std::vector<uint8_t> digits;  // [tokens][hidden], as in FewInputs,
		std::vector<uint16_t> scales; // [tokens][hidden / 32], 16-bit floats in the order of FewInputs;
		std::vector<float> reals;     // or [tokens][hidden], if the weights take no digits.
		std::vector<float> decay;     // [tokens][value heads]
		std::vector<float> rate;      // [tokens][value heads]
	};
	uint32_t from = 0;
	uint32_t to = 0;
	uint32_t window = 0; // The memories are redone from this token on, at or before `from`,
	uint32_t anchor = 0; // and corrected after this many tokens.
	bool goesOn = false; // With the steps of the reading it came from.
	bool strict = false; // A token without digits: the tail is of no use.
	std::vector<Layer> layers;
};

// Where the time of the blocks goes, in seconds.
enum BlockPart { PART_NGRAM, PART_MIX, PART_LINEAR, PART_MEMORY, PART_ATTENTION, PART_ROUTER, PART_DISK, PART_EXPERTS, PART_SUM, PART_OUTPUT, PART_COUNT };
inline constexpr const char* PART_NAMES[PART_COUNT] = { "ngram", "mix", "linear", "memory", "attention", "router", "disk_wait", "experts", "sum", "output" };

// The choices of one layer, for the tests: what was chosen, or what must be.
struct BlockChoices
{
	bool takeExperts = false, takeVisible = false; // Use the lists below instead of choosing.
	std::vector<uint32_t> experts;                 // [tokens * used]
	std::vector<float> margins;                    // [tokens] (share of the last one in - share of the first one out) / share of the last one in.
	std::vector<std::vector<uint32_t>> visible;    // [tokens], positions the attention reads.
};

// Optional copy of what every token of a block did, as StepToken leaves it with run.trace and run.probe.
struct BlockRecord
{
	std::vector<StepTrace*> steps; // One per token of the block.
	std::vector<MemoryProbe*> probes;
};

struct BlockWork
{
	BlockRecord* record = nullptr; // May be null.
	const Sockets* sockets = nullptr; // Of the run, for the experts.
	uint32_t position = 0;            // Of the first token.
	double parts[PART_COUNT] = {};
	std::chrono::steady_clock::time_point mark;
	const Model* model = nullptr;
	const ModelConfig* config = nullptr;
	Storage storage = STORAGE_FLOAT32;
	const YarnRope* yarn = nullptr;
	uint32_t count = 0;
	std::vector<float> residual; // [count][wide]
	std::vector<float> mixed;    // [count][hidden]
	std::vector<float> inject;   // [count][streams]
	std::vector<float> block;    // [count][hidden]
	FewInputs normed, low, input, read, gated, sharedGated;
	std::vector<float> gate;
	std::vector<Product> products;
	ExpertStream* stream = nullptr; // Large blocks read the routed experts through it.
	std::vector<uint32_t>* asked = nullptr; // [layers * experts] the block that last asked the disk for it.
	std::vector<std::vector<float>>* layers = nullptr; // [layers][wide], residual of the last token after each layer.
	std::vector<BlockMark>* marks = nullptr; // May be null: the states to keep on the way.
	std::vector<BlockTail>* tails = nullptr; // May be null: the inputs to keep on the way.
	// May be empty: sees which experts each token took, with what weight, and may change work.block.
	std::function<void(uint32_t, const std::vector<uint32_t>&, const std::vector<float>&, const std::vector<float>&)> expertsDone;
	std::function<void(uint32_t, int)> mixDone; // May be empty: after the mixer of the block (0) and of the experts (1); may change work.mixed.
	BlockChoices* choices = nullptr; // May be null.
	std::function<void(uint32_t)> blockDone; // May be empty: the same for ssm_out or attn_output, before the experts.
	std::function<void(uint32_t)> layerDone; // May be empty: told how many layers of the block are done.
	ChunkPlan* chunks = nullptr; // May be null: experiment, the memories of a block in chunks (MemoryChunks.h).
	uint32_t blocks = 0;                    // Blocks run so far.
	uint32_t expertsRead = 0;               // Different experts, layer by layer, since the caller cleared it.
};

// The time since the last call goes to `part`.
inline void EndPart(BlockWork& work, BlockPart part)
{
	auto now = std::chrono::steady_clock::now();
	work.parts[part] += std::chrono::duration<double>(now - work.mark).count();
	work.mark = now;
}

// all: [count][columns], one row for the record of each token.
inline void RecordReals(BlockWork& work, const char* name, int layer, const std::vector<float>& all, size_t columns)
{
	if (!work.record)
		return;
	#pragma omp parallel for schedule(static) if (work.count > 1)
	for (int64_t t = 0; t < (int64_t)work.count; t++)
	{
		StepTrace& step = *work.record->steps[t];
		step.marks.push_back({ name, layer, step.values.size(), columns });
		step.values.insert(step.values.end(), all.begin() + t * columns, all.begin() + (t + 1) * columns);
	}
}

inline void RecordIds(BlockWork& work, const char* name, size_t token, const uint32_t* ids, size_t count)
{
	StepTrace& step = *work.record->steps[token];
	step.marks.push_back({ name, -1, step.values.size(), count });
	step.values.insert(step.values.end(), ids, ids + count);
}

inline bool UsesDigits(const BlockWork& work, const WeightView& w)
{
	return work.storage == STORAGE_DECODE && TakesDigits(w.type);
}

inline void PrepareInputs(FewInputs& in, bool digits)
{
	if (!digits)
		return;
	ReserveDigits(in);
	#pragma omp parallel for schedule(static) if (in.count * in.cols > 16384)
	for (int64_t c = 0; c < (int64_t)in.count; c++)
		QuantizeColumn(in, (uint32_t)c);
}

// MixStreams for every token. The weights of the way back go to work.inject.
inline void MixBlock(BlockWork& work, const MixerWeights& mixer, bool withInject)
{
	const ModelConfig& c = *work.config;
	uint32_t wide = GetWideDim(c), hidden = c.hidden, count = work.count;
	float streams = (float)c.streams;
	SetInputs(work.normed, count, wide);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)count * c.streams; at++)
	{
		size_t token = at / c.streams, s = at % c.streams;
		float* x = GetInput(work.normed, (uint32_t)token) + s * hidden;
		std::copy_n(work.residual.data() + token * wide + s * hidden, hidden, x);
		ScaleRmsNorm(x, hidden, GetReals(mixer.norm) + s * hidden, c.normEps);
	}
	PrepareInputs(work.normed, UsesDigits(work, mixer.down) || (withInject && UsesDigits(work, mixer.inject)));

	SetInputs(work.low, count, c.mixRank);
	work.products.clear();
	AddProduct(work.products, mixer.down, 0, work.normed, work.low.x.data());
	if (withInject)
	{
		work.inject.resize((size_t)count * c.streams);
		AddProduct(work.products, mixer.inject, 0, work.normed, work.inject.data());
	}
	RunProducts(work.storage, work.products);
	#pragma omp parallel for schedule(static) if (count > 8)
	for (int64_t i = 0; i < (int64_t)work.low.x.size(); i++)
		work.low.x[i] = GetSilu(work.low.x[i] / streams);
	PrepareInputs(work.low, UsesDigits(work, mixer.up));

	work.gate.resize((size_t)count * wide);
	work.products.clear();
	AddProduct(work.products, mixer.up, 0, work.low, work.gate.data());
	RunProducts(work.storage, work.products);

	work.mixed.resize((size_t)count * hidden);
	const uint32_t PART = 256;
	int64_t parts = (hidden + PART - 1) / PART;
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < count * parts; at++)
	{
		size_t token = at / parts;
		const float* normed = work.normed.x.data() + token * wide;
		const float* gate = work.gate.data() + token * wide;
		float* mixed = work.mixed.data() + token * hidden;
		uint32_t first = (uint32_t)(at % parts) * PART;
		for (uint32_t i = first; i < std::min(first + PART, hidden); i++)
		{
			float sum = 0;
			for (size_t k = i; k < wide; k += hidden)
				sum += normed[k] * GetSigmoid(gate[k]);
			mixed[i] = sum / streams;
		}
	}
}

inline void AddBlock(BlockWork& work)
{
	const ModelConfig& c = *work.config;
	#pragma omp parallel for schedule(static) if (work.count > 1)
	for (int64_t at = 0; at < (int64_t)work.count * c.streams; at++)
	{
		size_t token = at / c.streams, s = at % c.streams;
		float weight = 2.0f * GetSigmoid(work.inject[at] / (float)c.streams);
		float* residual = work.residual.data() + token * GetWideDim(c) + s * c.hidden;
		const float* block = work.block.data() + token * c.hidden;
		for (uint32_t i = 0; i < c.hidden; i++)
			residual[i] += block[i] * weight;
	}
}

// The input of the block's own matrices: a copy of mixed.
inline void SetBlockInput(BlockWork& work, bool digits)
{
	SetInputs(work.input, work.count, work.config->hidden);
	work.input.x = work.mixed;
	PrepareInputs(work.input, digits);
}

// The digits hold all that the keys and values of the layer come from.
inline bool KeepsDigits(Storage storage, const LayerWeights& layer)
{
	return storage == STORAGE_DECODE && layer.ssmQkv.type == TYPE_Q8_0;
}

inline void KeepInputs(const BlockWork& work, BlockTail& tail, BlockTail::Layer& kept, bool digits, uint32_t position)
{
	const FewInputs& in = work.input;
	size_t cols = in.cols, blocks = cols / 32, tokens = tail.to - tail.from;
	if (digits)
	{
		kept.digits.resize(tokens * cols);
		kept.scales.resize(tokens * blocks);
	}
	else
		kept.reals.resize(tokens * cols);
	for (uint32_t at = std::max(position, tail.from); at < std::min(position + work.count, tail.to); at++)
	{
		size_t from = at - position, to = at - tail.from;
		if (!digits)
		{
			std::copy_n(in.x.data() + from * cols, cols, kept.reals.data() + to * cols);
			continue;
		}
		tail.strict = tail.strict || in.strict[from];
		std::copy_n(GetDigits(in, from), cols, kept.digits.data() + to * cols);
		for (size_t b = 0; b < blocks; b++)
			kept.scales[to * blocks + b] = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss((float)in.scales[from * blocks + b]), _MM_FROUND_TO_NEAREST_INT));
	}
}

inline void FetchRow(const WeightView& w, uint64_t row)
{
#ifdef __linux__
	uintptr_t first = (uintptr_t)GetWeightRow(w, 0, row) & ~(uintptr_t)4095;
	madvise((void*)first, (uintptr_t)GetWeightRow(w, 0, row) + w.rowBytes - first, MADV_WILLNEED);
#endif
}

inline void PushPleHistory(RunState& run, const float* normed)
{
	uint32_t history = GetPleHistory(run.model->config), wide = GetWideDim(run.model->config);
	if (history == 0)
		return;
	std::copy_n(normed, wide, run.pleHistory.begin() + (size_t)run.pleNext * wide);
	run.pleNext = (run.pleNext + 1) % history;
}

// AddPle for every token.
inline bool AddPleBlock(RunState& run, BlockWork& work, const LayerWeights& layer, const int32_t* tokens, BlockUndo* undo, std::string& error)
{
	const ModelConfig& c = *work.config;
	uint32_t wide = GetWideDim(c), hidden = c.hidden, count = work.count;
	FewInputs input;
	SetInputs(input, count, layer.pleKey.cols);
	std::vector<std::vector<uint32_t>> lines(count);
	for (uint32_t t = 0; t < count; t++)
	{
		HashNgram(c, run.ngram, tokens[t], lines[t]);
		PushToken(run.ngram, tokens[t]);
	}
	// Each row is a page somewhere in 11 GB: all of them are asked for before the first wait.
	#pragma omp parallel for schedule(static) if (count > 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
		for (uint32_t row : lines[t])
			if (row < run.model->pleTable.rows)
				FetchRow(run.model->pleTable, row);
	std::atomic<bool> missing{ false };
	#pragma omp parallel for schedule(dynamic, 1) if (count > 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		std::vector<float> embedding;
		if (ReadNgramRows(run.model->pleTable, lines[t], embedding))
			std::copy(embedding.begin(), embedding.end(), GetInput(input, (uint32_t)t));
		else
			missing = true;
	}
	if (missing)
	{
		error = "a row of the n-gram table cannot be read";
		return false;
	}
	PrepareInputs(input, UsesDigits(work, layer.pleKey) || UsesDigits(work, layer.pleValue));
	std::vector<float> keys((size_t)count * wide), values((size_t)count * hidden);
	std::vector<Product> products;
	AddProduct(products, layer.pleKey, 0, input, keys.data());
	AddProduct(products, layer.pleValue, 0, input, values.data());
	RunProducts(work.storage, products);

	std::vector<float> gated((size_t)count * wide), normed((size_t)count * wide);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)count * c.streams; at++)
	{
		size_t token = at / c.streams, s = at % c.streams, base = token * wide + s * hidden;
		std::vector<float> query(work.residual.begin() + base, work.residual.begin() + base + hidden);
		ScaleRmsNorm(keys.data() + base, hidden, GetReals(layer.pleNormKey) + s * hidden, c.normEps);
		ScaleRmsNorm(query.data(), hidden, GetReals(layer.pleNormQuery) + s * hidden, c.normEps);
		float similarity = (float)SumProducts(keys.data() + base, query.data(), hidden) / std::sqrt((float)hidden);
		float root = std::sqrt(std::max(std::fabs(similarity), 1e-6f));
		float sign = similarity < 0 ? -1.0f : similarity > 0 ? 1.0f : 0.0f;
		float gate = GetSigmoid(sign * root);
		for (uint32_t i = 0; i < hidden; i++)
			gated[base + i] = normed[base + i] = values[token * hidden + i] * gate;
		ScaleRmsNorm(normed.data() + base, hidden, GetReals(layer.pleNormConv) + s * hidden, c.normEps);
	}

	uint32_t history = GetPleHistory(c);
	for (uint32_t t = 0; t < count; t++)
	{
		const float* now = normed.data() + (size_t)t * wide;
		float* residual = work.residual.data() + (size_t)t * wide;
		#pragma omp parallel for schedule(static)
		for (int64_t channel = 0; channel < (int64_t)wide; channel++)
		{
			float taps[64];
			DecodeRow(layer.pleConv.type, GetWeightRow(layer.pleConv, 0, channel), c.pleKernel, taps);
			float sum = 0;
			for (uint32_t k = 0; k < c.pleKernel; k++)
			{
				uint32_t back = (c.pleKernel - 1 - k) * c.pleNgram;
				float past = now[channel];
				if (back > 0)
					past = run.pleHistory[(size_t)((run.pleNext + history - back) % history) * wide + channel];
				sum += taps[k] * past;
			}
			residual[channel] += gated[(size_t)t * wide + channel] + GetSilu(sum);
		}
		PushPleHistory(run, now);
		if (work.marks)
			for (BlockMark& mark : *work.marks)
				if (mark.position == run.position + t + 1)
				{
					mark.pleHistory = run.pleHistory;
					mark.pleNext = run.pleNext;
				}
	}
	if (undo)
		undo->pleNormed = normed;
	return true;
}

// One value head of the memory and one token: decay, correct, and read when `result` is given.
inline void UpdateMemory(float* memory, uint32_t dim, float decay, float rate, const float* k, const float* v, const float* q, float* result)
{
	float readScale = 1.0f / std::sqrt((float)dim);
	for (uint32_t j = 0; j < dim; j++)
	{
		float* row = memory + (size_t)j * dim;
		for (uint32_t i = 0; i < dim; i++)
			row[i] *= decay;
		float delta = (v[j] - GetDot(row, k, dim)) * rate;
		for (uint32_t i = 0; i < dim; i++)
			row[i] += delta * k[i];
		if (result)
			result[j] = GetDot(row, q, dim) * readScale;
	}
}

// Keys, values and queries of `count` tokens. line: [past + count][channels], the past of the convolution first.
inline void ShapeLinear(const ModelConfig& c, const LayerWeights& layer, const std::vector<float>& line, uint32_t count, std::vector<float>& qkv)
{
	uint32_t channels = GetSsmChannels(c), dim = c.ssmHeadDim, past = c.ssmKernel - 1;
	qkv.resize((size_t)count * channels);
	const uint32_t PART = 1024;
	int64_t parts = (channels + PART - 1) / PART;
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < count * parts; at++)
	{
		size_t token = at / parts;
		const float* old = line.data() + token * channels;
		const float* now = old + (size_t)past * channels;
		float* out = qkv.data() + token * channels;
		uint32_t first = (uint32_t)(at % parts) * PART;
		for (uint32_t channel = first; channel < std::min(first + PART, channels); channel++)
		{
			const float* taps = GetReals(layer.ssmConv) + (size_t)channel * c.ssmKernel;
			float sum = taps[past] * now[channel];
			for (uint32_t k = 0; k < past; k++)
				sum += taps[k] * old[(size_t)k * channels + channel];
			out[channel] = GetSilu(sum);
		}
	}
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)count * 2 * c.ssmKeyHeads; at++)
	{
		size_t token = at / (2 * c.ssmKeyHeads), head = at % (2 * c.ssmKeyHeads);
		ScaleL2Norm(qkv.data() + token * channels + head * dim, dim, c.normEps);
	}
}

inline float GetDecay(const LayerWeights& layer, size_t head, float alpha)
{
	return std::exp(GetReals(layer.ssmA)[head] * GetSoftplus(alpha + GetReals(layer.ssmDt)[head]));
}

// RunLinearAttention for every token.
inline void RunLinearBlock(RunState& run, BlockWork& work, const LayerWeights& layer, LinearState& state, BlockUndo::Linear* undo)
{
	const ModelConfig& c = *work.config;
	uint32_t channels = GetSsmChannels(c), keyDim = GetSsmKeyDim(c), valueDim = GetSsmValueDim(c);
	uint32_t dim = c.ssmHeadDim, past = c.ssmKernel - 1, heads = c.ssmValueHeads, count = work.count;
	SetBlockInput(work, UsesDigits(work, layer.ssmQkv) || UsesDigits(work, layer.ssmGate) || UsesDigits(work, layer.ssmAlpha) || UsesDigits(work, layer.ssmBeta));

	if (work.tails)
		for (BlockTail& tail : *work.tails)
			KeepInputs(work, tail, tail.layers[&state - run.linear.data()], KeepsDigits(work.storage, layer), run.position);

	// The past of the convolution, oldest first, then the new tokens.
	std::vector<float> line((size_t)(past + count) * channels), alpha((size_t)count * heads), beta((size_t)count * heads);
	std::copy(state.conv.begin(), state.conv.end(), line.begin());
	float* projected = line.data() + (size_t)past * channels;
	work.gate.resize((size_t)count * valueDim);
	const CardLinear& card = GetCardLinear();
	size_t place = &state - run.linear.data();
	bool onCard = card.open && count == 1 && place < card.qkv.size();
	work.products.clear();
	AddProduct(work.products, layer.ssmAlpha, 0, work.input, alpha.data());
	AddProduct(work.products, layer.ssmBeta, 0, work.input, beta.data());
	CardChoices& choices = GetCardChoices();
	bool toCard = onCard && WantsCard(choices.linearIn);
	double from = onCard ? GetCardTime() : 0;
	if (!toCard || !RunCardLinear(work.storage, card.qkv[place], 0, layer.ssmQkv, projected, &layer.ssmGate, work.gate.data(), work.input, work.products))
	{
		AddProduct(work.products, layer.ssmQkv, 0, work.input, projected);
		AddProduct(work.products, layer.ssmGate, 0, work.input, work.gate.data());
		RunProducts(work.storage, work.products);
	}
	if (onCard)
		TellCard(choices.linearIn, toCard, (GetCardTime() - from) * 1e3);

	std::vector<float> qkv;
	ShapeLinear(c, layer, line, count, qkv);
	if (undo)
	{
		undo->conv = state.conv;
		undo->projected.assign(projected, projected + (size_t)count * channels);
		undo->memory.resize(state.memory.size());
	}
	std::copy_n(line.begin() + (size_t)count * channels, state.conv.size(), state.conv.begin());
	std::vector<std::pair<uint32_t, LinearState*>> kept; // The token of this block and where its memory goes.
	if (work.marks)
		for (BlockMark& mark : *work.marks)
			if (mark.memories && mark.position > run.position && mark.position <= run.position + count)
			{
				uint32_t after = mark.position - run.position;
				LinearState& copy = mark.linear[&state - run.linear.data()];
				copy.conv.assign(line.begin() + (size_t)after * channels, line.begin() + (size_t)(after + past) * channels);
				copy.memory.resize(state.memory.size());
				kept.push_back({ after - 1, &copy });
			}

	std::vector<float> decay((size_t)count * heads), rate((size_t)count * heads);
	SetInputs(work.read, count, valueDim);
	size_t index = &state - run.linear.data();
	if (work.record)
		for (uint32_t t = 0; t < count; t++)
		{
			MemoryProbe::Layer& probe = work.record->probes[t]->layers[index];
			probe = MemoryProbe::Layer{};
			const float* q = qkv.data() + (size_t)t * channels;
			probe.queries.assign(q, q + keyDim);
			probe.keys.assign(q + keyDim, q + 2 * (size_t)keyDim);
			probe.values.assign(q + 2 * (size_t)keyDim, q + 2 * (size_t)keyDim + valueDim);
			probe.read.resize(valueDim);
		}
	EndPart(work, PART_LINEAR);
	bool chunked = !work.record && work.chunks && work.chunks->chunks > 1 && count > work.chunks->chunks && !undo && kept.empty();
	if (chunked)
	{
		#pragma omp parallel for schedule(static)
		for (int64_t at = 0; at < (int64_t)count * heads; at++)
		{
			decay[at] = GetDecay(layer, at % heads, alpha[at]);
			rate[at] = GetSigmoid(beta[at]);
		}
		ChunkInputs in;
		in.count = count;
		in.dim = dim;
		in.heads = heads;
		in.decay = decay.data();
		in.rate = rate.data();
		in.q = [&](uint32_t t, uint32_t h) { return qkv.data() + (size_t)t * channels + (size_t)(h % c.ssmKeyHeads) * dim; };
		in.k = [&](uint32_t t, uint32_t h) { return qkv.data() + (size_t)t * channels + (size_t)(h % c.ssmKeyHeads) * dim + keyDim; };
		in.v = [&](uint32_t t, uint32_t h) { return qkv.data() + (size_t)t * channels + 2 * (size_t)keyDim + (size_t)h * dim; };
		in.result = [&](uint32_t t, uint32_t h) { return GetInput(work.read, t) + (size_t)h * dim; };
		RunMemoryChunks(*work.chunks, in, state.memory.data(), UpdateMemory, GetDot);
		#pragma omp parallel for schedule(static)
		for (int64_t at = 0; at < (int64_t)count * heads; at++)
		{
			size_t t = at / heads, h = at % heads;
			float* result = GetInput(work.read, (uint32_t)t) + h * dim;
			ScaleRmsNorm(result, dim, GetReals(layer.ssmNorm), c.normEps);
			const float* gate = work.gate.data() + t * valueDim + h * dim;
			for (uint32_t j = 0; j < dim; j++)
				result[j] *= GetSigmoid(gate[j]);
		}
	}
	#pragma omp parallel for schedule(static) if (!chunked)
	for (int64_t h = 0; h < (chunked ? 0 : (int64_t)heads); h++)
	{
		size_t size = (size_t)dim * dim;
		float* memory = state.memory.data() + h * size;
		if (undo)
			std::copy_n(memory, size, undo->memory.data() + h * size);
		for (uint32_t t = 0; t < count; t++)
		{
			const float* q = qkv.data() + (size_t)t * channels + (size_t)(h % c.ssmKeyHeads) * dim;
			const float* k = q + keyDim;
			const float* v = qkv.data() + (size_t)t * channels + 2 * (size_t)keyDim + h * dim;
			float* result = GetInput(work.read, t) + h * dim;
			size_t slot = (size_t)t * heads + h;
			decay[slot] = GetDecay(layer, h, alpha[slot]);
			rate[slot] = GetSigmoid(beta[slot]);
			UpdateMemory(memory, dim, decay[slot], rate[slot], k, v, q, result);
			for (auto& [token, copy] : kept)
				if (token == t)
					std::copy_n(memory, size, copy->memory.data() + h * size);
			if (work.record)
				std::copy_n(result, dim, work.record->probes[t]->layers[index].read.data() + h * dim);
			ScaleRmsNorm(result, dim, GetReals(layer.ssmNorm), c.normEps);
			const float* gate = work.gate.data() + (size_t)t * valueDim + h * dim;
			for (uint32_t j = 0; j < dim; j++)
				result[j] *= GetSigmoid(gate[j]);
		}
	}
	for (size_t w = 0; work.tails && w < work.tails->size(); w++)
	{
		BlockTail& tail = (*work.tails)[w];
		BlockTail::Layer& kept = tail.layers[&state - run.linear.data()];
		kept.decay.resize((size_t)(tail.to - tail.from) * heads);
		kept.rate.resize(kept.decay.size());
		uint32_t from = std::max(run.position, tail.from), to = std::min(run.position + count, tail.to);
		for (size_t i = 0; from < to && i < (size_t)(to - from) * heads; i++)
		{
			kept.decay[(size_t)(from - tail.from) * heads + i] = decay[(size_t)(from - run.position) * heads + i];
			kept.rate[(size_t)(from - tail.from) * heads + i] = rate[(size_t)(from - run.position) * heads + i];
		}
	}
	if (run.sockets)
		PlugHeads(*run.sockets, (uint32_t)index, run.position, count, 0, heads, dim, work.read.x.data());
	if (work.record)
		for (uint32_t t = 0; t < count; t++)
		{
			MemoryProbe::Layer& probe = work.record->probes[t]->layers[index];
			probe.decay.assign(decay.begin() + (size_t)t * heads, decay.begin() + (size_t)(t + 1) * heads);
			probe.rate.assign(rate.begin() + (size_t)t * heads, rate.begin() + (size_t)(t + 1) * heads);
			probe.output.assign(GetInput(work.read, t), GetInput(work.read, t) + valueDim);
		}
	if (undo)
	{
		undo->qkv = std::move(qkv);
		undo->decay = std::move(decay);
		undo->rate = std::move(rate);
	}
	EndPart(work, PART_MEMORY);
	PrepareInputs(work.read, UsesDigits(work, layer.ssmOut));
	work.block.resize((size_t)count * c.hidden);
	work.products.clear();
	toCard = onCard && WantsCard(choices.linearOut);
	from = onCard ? GetCardTime() : 0;
	if (!toCard || !RunCardLinear(work.storage, card.out[place], 1, layer.ssmOut, work.block.data(), nullptr, nullptr, work.read, work.products))
	{
		AddProduct(work.products, layer.ssmOut, 0, work.read, work.block.data());
		RunProducts(work.storage, work.products);
	}
	if (onCard)
		TellCard(choices.linearOut, toCard, (GetCardTime() - from) * 1e3);
}

inline bool g_attentionTiles = true; // Off: one head at a time, for the tests.

#include "AttentionTile.h"

// RunAttention for every token. `run` gives the storage and the rope only. lastOnly: the tokens
// before the last leave their keys and values and read nothing; their rows of work.block are not results.
inline void RunAttentionBlock(const RunState& run, BlockWork& work, const LayerWeights& layer, AttentionState& state, uint32_t position, bool lastOnly = false)
{
	const ModelConfig& c = *work.config;
	uint32_t dim = c.headDim, count = work.count;
	size_t queryDim = (size_t)c.heads * 2 * dim, kvDim = (size_t)c.kvHeads * dim, indexDim = (size_t)c.indexHeads * c.indexDim;
	SetBlockInput(work, UsesDigits(work, layer.attnQ) || UsesDigits(work, layer.attnK) || UsesDigits(work, layer.attnV) || UsesDigits(work, layer.indexQ) || UsesDigits(work, layer.indexK));
	std::vector<float> queries(count * queryDim), indexQueries(count * indexDim);
	size_t listed = position - state.past.size(), indexed = position - state.indexFrom;
	state.keys.resize((listed + count) * kvDim);
	state.values.resize((listed + count) * kvDim);
	state.indexKeys.resize((indexed + count) * c.indexDim);
	float* keys = state.keys.data() + listed * kvDim;
	float* values = state.values.data() + listed * kvDim;
	work.products.clear();
	AddProduct(work.products, layer.attnQ, 0, work.input, queries.data());
	AddProduct(work.products, layer.attnK, 0, work.input, keys);
	AddProduct(work.products, layer.attnV, 0, work.input, values);
	AddProduct(work.products, layer.indexQ, 0, work.input, indexQueries.data());
	AddProduct(work.products, layer.indexK, 0, work.input, state.indexKeys.data() + indexed * c.indexDim);
	RunProducts(work.storage, work.products);

	#pragma omp parallel for schedule(static) if (count > 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		float* query = queries.data() + t * queryDim;
		float* key = keys + t * kvDim;
		float* indexQuery = indexQueries.data() + t * indexDim;
		uint32_t at = position + (uint32_t)t;
		for (uint32_t h = 0; h < c.heads; h++)
			ScaleRmsNorm(query + (size_t)h * 2 * dim, dim, GetReals(layer.attnQNorm), c.normEps);
		for (uint32_t h = 0; h < c.kvHeads; h++)
			ScaleRmsNorm(key + (size_t)h * dim, dim, GetReals(layer.attnKNorm), c.normEps);
		RotateHeads(query, c.heads, 2 * dim, c.rotaryDim, at, c.ropeTheta, run.yarn);
		RotateHeads(key, c.kvHeads, dim, c.rotaryDim, at, c.ropeTheta, run.yarn);
		if (work.storage == STORAGE_DECODE)
			for (size_t i = 0; i < kvDim; i++)
			{
				key[i] = RoundHalf(key[i]);
				values[t * kvDim + i] = RoundHalf(values[t * kvDim + i]);
			}
		for (uint32_t h = 0; h < c.indexHeads; h++)
			ScaleRmsNorm(indexQuery + (size_t)h * c.indexDim, c.indexDim, GetReals(layer.indexQNorm), c.normEps);
		RotateHeads(indexQuery, c.indexHeads, c.indexDim, c.rotaryDim, at, c.ropeTheta, run.yarn);
	}
	PoolIndexBlocks(run, layer, state, (position + count) / c.blockSize);

	int64_t reader = lastOnly ? count - 1 : 0;
	std::vector<std::vector<uint32_t>> visible(count);
	#pragma omp parallel for schedule(dynamic, 1) if (count > 1)
	for (int64_t t = reader; t < (int64_t)count; t++)
		visible[t] = SelectPositions(c, state, std::vector<float>(indexQueries.begin() + t * indexDim, indexQueries.begin() + (t + 1) * indexDim), position + (uint32_t)t + 1);
	if (work.choices && work.choices->takeVisible)
		visible = work.choices->visible;
	else if (work.choices)
		work.choices->visible = visible;

	SetInputs(work.read, count, (size_t)c.heads * dim);
	size_t index = &state - run.attention.data();
	if (work.record)
		for (uint32_t t = 0; t < count; t++)
		{
			RecordIds(work, "visible", t, visible[t].data(), visible[t].size());
			MemoryProbe::Layer& probe = work.record->probes[t]->layers[index];
			probe = MemoryProbe::Layer{};
			probe.visible = visible[t];
			probe.weights.resize(c.heads * visible[t].size());
			probe.read.resize((size_t)c.heads * dim);
		}
	float scoreScale = 1.0f / std::sqrt((float)dim);
	std::fill(work.read.x.begin(), work.read.x.end(), 0.0f);
	// Many tokens that see most of what is before them: 64 heads at a time.
	uint32_t shared = c.heads / c.kvHeads; // Heads that read the same keys.
	size_t reads = 0, crossed = 0;
	bool tiled = g_attentionTiles && count - reader >= ATTENTION_FROM && state.past.empty() && !work.record;
	for (int64_t t = reader; t < (int64_t)count && tiled; t++)
	{
		tiled = std::is_sorted(visible[t].begin(), visible[t].end());
		reads += visible[t].size();
		crossed += visible[t].empty() ? 0 : visible[t].back() + 1;
	}
	if (tiled && reads * 4 >= crossed)
	{
		std::vector<AttentionTile> tiles;
		std::vector<uint32_t> groups; // Of keys, of each tile.
		for (uint32_t g = 0; g < c.kvHeads; g++)
			for (size_t at = 0; at < (size_t)(count - reader) * shared; at++)
			{
				if (at % TILE == 0)
				{
					tiles.emplace_back();
					groups.push_back(g);
				}
				AttentionTile& tile = tiles.back();
				size_t t = reader + at / shared, h = g * shared + at % shared;
				tile.query[tile.count] = queries.data() + t * queryDim + h * 2 * dim;
				tile.result[tile.count] = GetInput(work.read, (uint32_t)t) + h * dim;
				tile.seen[tile.count++] = &visible[t];
			}
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t i = 0; i < (int64_t)tiles.size(); i++)
		{
			size_t offset = (size_t)groups[i] * dim;
			ReadAttentionTile(tiles[i], state.keys.data() + offset, state.values.data() + offset, kvDim, dim, scoreScale);
			for (uint32_t k = 0; k < tiles[i].count; k++)
				for (uint32_t j = 0; j < dim; j++)
					tiles[i].result[k][j] *= GetSigmoid(tiles[i].query[k][dim + j]);
		}
	}
	else
	#pragma omp parallel for schedule(static)
	for (int64_t at = reader * c.heads; at < (int64_t)count * c.heads; at++)
	{
		size_t t = at / c.heads, h = at % c.heads;
		const std::vector<uint32_t>& seen = visible[t];
		const float* query = queries.data() + t * queryDim + h * 2 * dim;
		const float* gate = query + dim;
		float* result = GetInput(work.read, (uint32_t)t) + h * dim;
		std::fill_n(result, dim, 0.0f);
		size_t offset = h / (c.heads / c.kvHeads) * dim;
		std::vector<float> scores(seen.size()), room(dim);
		float best = -INFINITY;
		for (size_t j = 0; j < seen.size(); j++)
		{
			scores[j] = GetDot(query, GetPast(state, false, seen[j], kvDim, offset, dim, room.data()), dim) * scoreScale;
			best = std::max(best, scores[j]);
		}
		double total = 0;
		for (float& score : scores)
		{
			score = std::exp(score - best);
			total += score;
		}
		for (size_t j = 0; j < seen.size(); j++)
		{
			float weight = (float)(scores[j] / total);
			const float* value = GetPast(state, true, seen[j], kvDim, offset, dim, room.data());
			for (uint32_t i = 0; i < dim; i++)
				result[i] += weight * value[i];
			if (work.record)
				work.record->probes[t]->layers[index].weights[h * seen.size() + j] = weight;
		}
		if (work.record)
			std::copy_n(result, dim, work.record->probes[t]->layers[index].read.data() + h * dim);
		for (uint32_t i = 0; i < dim; i++)
			result[i] *= GetSigmoid(gate[i]);
	}
	// The guesser keeps its own state and has no sockets.
	bool inTrunk = &state >= run.attention.data() && &state < run.attention.data() + run.attention.size();
	if (run.sockets && inTrunk)
		PlugHeads(*run.sockets, (uint32_t)index, position, count, (uint32_t)reader, c.heads, dim, work.read.x.data());
	if (work.record)
		for (uint32_t t = 0; t < count; t++)
			work.record->probes[t]->layers[index].output.assign(GetInput(work.read, t), GetInput(work.read, t) + (size_t)c.heads * dim);
	PrepareInputs(work.read, UsesDigits(work, layer.attnOut));
	work.block.resize((size_t)count * c.hidden);
	work.products.clear();
	AddProduct(work.products, layer.attnOut, 0, work.read, work.block.data());
	RunProducts(work.storage, work.products);
}

// Blocks after which an expert is asked for again: the system may have dropped it from memory since. 0: always.
inline uint32_t g_fetchAgain = 32;

// Asks the disk for the pages of one expert before anyone waits for them.
inline void FetchWeight(const WeightView& w, uint32_t expert)
{
#ifdef __linux__
	uintptr_t first = (uintptr_t)GetWeightRow(w, expert, 0) & ~(uintptr_t)4095;
	uintptr_t last = (uintptr_t)GetWeightRow(w, expert, 0) + w.rows * w.rowBytes;
	// The kernel cuts each request at the read-ahead of the disk: one request per piece.
	for (; first < last; first += 128 << 10)
		madvise((void*)first, std::min<uintptr_t>(last - first, 128 << 10), MADV_WILLNEED);
#endif
}

constexpr uint32_t COMMON_AHEAD = 4; // Layers.

// The weights every token needs, of one layer or of all: not the routed experts nor the n-gram table.
inline void FetchCommon(const Model& model, int64_t layer = -1)
{
	std::vector<const WeightView*> list;
	std::string prefix = layer < 0 ? "" : "blk." + std::to_string(layer) + ".";
	for (const auto& [name, view] : ListBindings(model))
		if (view->experts <= 1 && view != &model.pleTable && view != &model.embedding && view->tensor.compare(0, prefix.size(), prefix) == 0)
			list.push_back(view);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t i = 0; i < (int64_t)list.size(); i++)
		FetchWeight(*list[i], 0);
}

// Starts reading the experts the next layer will probably need. Its router reads the input this
// layer's router had: not the right one yet, but the text is the same and little changed.
inline void GuessNextLayer(BlockWork& work, uint32_t next)
{
	const ModelConfig& c = *work.config;
	const LayerWeights& layer = work.model->layers[next];
	if (!OpenLayer(*work.stream, work.model->file, next, layer.expertGate, layer.expertUp, layer.expertDown))
		return; // No memory to read ahead. RunExpertsBlock asks again when it gets there.
	std::vector<float> scores((size_t)work.count * c.experts);
	work.products.clear();
	AddProduct(work.products, layer.router, 0, work.input, scores.data(), true);
	RunProducts(work.storage, work.products);
	std::vector<uint32_t> votes(c.experts, 0), order(c.experts), mine(c.experts);
	for (uint32_t e = 0; e < c.experts; e++)
		order[e] = mine[e] = e;
	for (uint32_t t = 0; t < work.count; t++)
	{
		const float* score = scores.data() + (size_t)t * c.experts;
		std::nth_element(mine.begin(), mine.begin() + c.expertsUsed - 1, mine.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
		for (uint32_t i = 0; i < c.expertsUsed; i++)
			votes[mine[i]]++;
	}
	std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return votes[a] > votes[b]; });
	while (!order.empty() && votes[order.back()] == 0)
		order.pop_back();
	GuessExperts(*work.stream, order);
}

// RunExperts for every token: each expert reads its weights once for all the tokens that chose it.
// The experts that the routers of the layers ahead would take with the input of this one, into the cache.
// What the same guess lacked in the tokens before corrects it.
inline void GuessCached(BlockWork& work, ExpertCache& cache, uint32_t layerIndex)
{
	const ModelConfig& c = *work.config;
	std::vector<float> scores((size_t)work.count * c.experts);
	std::vector<uint32_t> order(c.experts);
	for (uint32_t ahead = 1; ahead <= cache.ahead && layerIndex + ahead < c.layers; ahead++)
	{
		uint32_t next = layerIndex + ahead;
		size_t at = (size_t)(ahead - 1) * c.layers + next;
		work.products.clear();
		AddProduct(work.products, work.model->layers[next].router, 0, work.input, scores.data(), true);
		RunProducts(work.storage, work.products);
		const float* last = scores.data() + (size_t)(work.count - 1) * c.experts;
		cache.guessed[at].assign(last, last + c.experts);
		std::vector<uint32_t> list;
		for (uint32_t t = 0; t < work.count; t++)
		{
			float* score = scores.data() + (size_t)t * c.experts;
			if (!cache.shift[at].empty())
				for (uint32_t e = 0; e < c.experts; e++)
					score[e] += cache.shift[at][e];
			for (uint32_t e = 0; e < c.experts; e++)
				order[e] = e;
			uint32_t count = std::min(cache.guesses, c.experts);
			std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
			list.insert(list.end(), order.begin(), order.begin() + count);
		}
		std::sort(list.begin(), list.end());
		list.erase(std::unique(list.begin(), list.end()), list.end());
		if (list.size() * 8 * cache.ahead <= cache.open)
			GuessExperts(cache, next, list, ahead);
	}
}

// Experiment, off unless the file is open. Per layer of each block: layer, position of
// the first token, count; the experts each token took, the largest share first; then, for each layer ahead,
// the ROUTE_TOP experts its router would take with the input of this layer, the surest first. One byte each.
inline FILE* g_routeLog = nullptr;
constexpr uint32_t ROUTE_AHEAD = 4;
constexpr uint32_t ROUTE_TOP = 32;

inline void RecordRoutes(BlockWork& work, uint32_t layerIndex, const std::vector<uint32_t>& chosen)
{
	const ModelConfig& c = *work.config;
	uint32_t count = work.count;
	uint32_t head[3] = { layerIndex, work.position, count };
	fwrite(head, 4, 3, g_routeLog);
	std::vector<uint8_t> taken(chosen.begin(), chosen.end());
	fwrite(taken.data(), 1, taken.size(), g_routeLog);
	std::vector<float> scores((size_t)count * c.experts);
	std::vector<uint32_t> order(c.experts);
	std::vector<uint8_t> top((size_t)count * ROUTE_TOP);
	for (uint32_t ahead = 1; ahead <= ROUTE_AHEAD; ahead++)
	{
		std::fill(top.begin(), top.end(), 0);
		if (layerIndex + ahead < c.layers)
		{
			work.products.clear();
			AddProduct(work.products, work.model->layers[layerIndex + ahead].router, 0, work.input, scores.data(), true);
			RunProducts(work.storage, work.products);
			for (uint32_t t = 0; t < count; t++)
			{
				const float* score = scores.data() + (size_t)t * c.experts;
				for (uint32_t e = 0; e < c.experts; e++)
					order[e] = e;
				std::partial_sort(order.begin(), order.begin() + ROUTE_TOP, order.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
				for (uint32_t i = 0; i < ROUTE_TOP; i++)
					top[(size_t)t * ROUTE_TOP + i] = (uint8_t)order[i];
			}
		}
		fwrite(top.data(), 1, top.size(), g_routeLog);
	}
}

#include "ResidentExperts.h"

inline void RunExpertsBlock(BlockWork& work, const LayerWeights& layer, uint32_t layerIndex)
{
	const ModelConfig& c = *work.config;
	uint32_t count = work.count, used = c.expertsUsed;
	SetBlockInput(work, UsesDigits(work, layer.expertGate) || UsesDigits(work, layer.expertUp) || UsesDigits(work, layer.sharedGate) || UsesDigits(work, layer.sharedUp));
	std::vector<float> share((size_t)count * c.experts), shared(count), weights((size_t)count * used);
	std::vector<uint32_t> chosen((size_t)count * used);
	work.products.clear();
	AddProduct(work.products, layer.router, 0, work.input, share.data(), true);
	AddProduct(work.products, layer.sharedSwitch, 0, work.input, shared.data(), true);
	RunProducts(work.storage, work.products);
	if (work.choices && !work.choices->takeExperts)
		work.choices->margins.resize(count);
	#pragma omp parallel for schedule(static) if (count > 2)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		float* mine = share.data() + t * c.experts;
		float best = *std::max_element(mine, mine + c.experts);
		double total = 0;
		for (uint32_t e = 0; e < c.experts; e++)
		{
			mine[e] = std::exp(mine[e] - best);
			total += mine[e];
		}
		for (uint32_t e = 0; e < c.experts; e++)
			mine[e] = (float)(mine[e] / total);
		// Same call as RunExperts: equal shares must come out in the same order.
		std::vector<uint32_t> order(c.experts);
		for (uint32_t e = 0; e < c.experts; e++)
			order[e] = e;
		std::partial_sort(order.begin(), order.begin() + used, order.end(), [&](uint32_t a, uint32_t b) { return mine[a] > mine[b]; });
		if (work.choices && work.choices->takeExperts)
			std::copy_n(work.choices->experts.begin() + t * used, used, order.begin());
		else if (work.choices)
		{
			float next = 0;
			for (uint32_t i = used; i < c.experts; i++)
				next = std::max(next, mine[order[i]]);
			work.choices->margins[t] = (mine[order[used - 1]] - next) / mine[order[used - 1]];
		}
		float chosenTotal = 0;
		for (uint32_t i = 0; i < used; i++)
			chosenTotal += mine[order[i]];
		chosenTotal = std::max(chosenTotal, 6.103515625e-5f);
		for (uint32_t i = 0; i < used; i++)
		{
			chosen[t * used + i] = order[i];
			weights[t * used + i] = mine[order[i]] / chosenTotal;
		}
	}

	if (work.choices && !work.choices->takeExperts)
		work.choices->experts = chosen;
	if (work.record)
		for (uint32_t t = 0; t < count; t++)
			RecordIds(work, "experts", t, chosen.data() + (size_t)t * used, used);
	if (g_routeLog && &layer == &work.model->layers[layerIndex] && c.experts <= 256 && c.experts >= ROUTE_TOP)
		RecordRoutes(work, layerIndex, chosen);
	std::vector<std::vector<uint32_t>> users(c.experts); // Slots (token * used + i) of each expert.
	for (uint32_t slot = 0; slot < count * used; slot++)
	{
		work.expertsRead += users[chosen[slot]].empty();
		users[chosen[slot]].push_back(slot);
	}
	EndPart(work, PART_ROUTER);
    std::vector<float> parts, sharedParts((size_t)count*c.hidden);
#ifndef DQ_SLICES
    if (&layer==&work.model->layers[layerIndex] && work.storage==STORAGE_DECODE &&
        UsesDigits(work,layer.expertGate) && RunResidentExperts(layer,layerIndex,used,chosen,work.input,parts))
    {
        SetInputs(work.sharedGated,count,c.sharedWidth);
        std::vector<float> up((size_t)count*c.sharedWidth);
        work.products.clear();
        AddProduct(work.products,layer.sharedGate,0,work.input,work.sharedGated.x.data());
        AddProduct(work.products,layer.sharedUp,0,work.input,up.data());
        RunProducts(work.storage,work.products);
        bool digits=UsesDigits(work,layer.sharedDown);
        if(digits) ReserveDigits(work.sharedGated);
        for(unsigned t=0;t<count;++t){
            auto* x=GetInput(work.sharedGated,t);
            for(unsigned j=0;j<c.sharedWidth;++j) x[j]=GetSilu(x[j])*up[(size_t)t*c.sharedWidth+j];
            if(digits) QuantizeColumn(work.sharedGated,t);
        }
        work.products.clear();
        AddProduct(work.products,layer.sharedDown,0,work.sharedGated,sharedParts.data());
        RunProducts(work.storage,work.products);
        EndPart(work,PART_EXPERTS);
    }
    else
#endif
    {
	std::vector<uint32_t> needed;
	for (uint32_t e = 0; e < c.experts; e++)
		if (!users[e].empty())
			needed.push_back(e);
	bool stream = work.stream && count >= g_streamFrom;
	if (stream && work.stream->layer != layerIndex) // False: no memory for its buffers, and the layer is read as a small block is.
		stream = OpenLayer(*work.stream, work.model->file, layerIndex, layer.expertGate, layer.expertUp, layer.expertDown);
	if (stream)
		SetRoute(*work.stream, needed, c.experts);
	ExpertCache& cache = GetExpertCache();
	// The guesser has experts of its own, that are not in the cache.
	bool cached = !stream && &layer == &work.model->layers[layerIndex] && needed.size() * 4 <= cache.open;
	std::vector<int32_t> places;
	std::vector<uint32_t> left; // Of `needed`, still to multiply.
	if (cached)
	{
		places = AskExperts(cache, layerIndex, needed);
		for (uint32_t i = 0; i < needed.size(); i++)
			left.push_back(i);
		if (cache.guesses)
		{
			LearnShift(cache, layerIndex, c.layers, share.data() + (size_t)(count - 1) * c.experts);
			GuessCached(work, cache, layerIndex);
		}
	}
	else if (!stream && work.asked)
	{
		std::vector<uint32_t> fresh;
		for (uint32_t e = 0; e < c.experts; e++)
		{
			if (users[e].empty())
				continue;
			// Asked long ago: the system may have dropped it from memory since.
			uint32_t& last = (*work.asked)[(size_t)layerIndex * c.experts + e];
			if (last == 0 || work.blocks - last > g_fetchAgain || g_fetchAgain == 0)
				fresh.push_back(e);
			last = work.blocks;
		}
		#pragma omp parallel for schedule(dynamic, 1) if (fresh.size() > 1)
		for (int64_t i = 0; i < (int64_t)fresh.size() * 3; i++)
		{
			const WeightView* views[3] = { &layer.expertGate, &layer.expertUp, &layer.expertDown };
			FetchWeight(*views[i % 3], fresh[i / 3]);
		}
	}

		// down(silu(gate x) * up x), the routed ones and the shared one in the same round.
	size_t slots = (size_t)count * used;
	uint32_t width = c.expertWidth, sharedWidth = c.sharedWidth;
	SetInputs(work.gated, (uint32_t)slots, width);
	SetInputs(work.sharedGated, count, sharedWidth);
	std::vector<float> up(slots * width), sharedUp((size_t)count * sharedWidth);
	parts.resize(slots*c.hidden);
	bool digits = UsesDigits(work, layer.expertDown), sharedDigits = UsesDigits(work, layer.sharedDown);
	if (digits)
		ReserveDigits(work.gated);
	if (sharedDigits)
		ReserveDigits(work.sharedGated);
	auto addRouted = [&](const WeightView& weight, uint32_t at, uint32_t e, const FewInputs& input, bool bySlot, float* out)
	{
		Product product;
		product.weight = &weight;
		product.expert = at;
		product.input = &input;
		for (uint32_t slot : users[e])
		{
			product.columns.push_back(bySlot ? slot : slot / used);
			product.outputs.push_back(out + slot * weight.rows);
		}
		work.products.push_back(std::move(product));
	};
	bool withShared = true; // The shared expert goes with the first group.
	bool keep = stream && cache.keep && !cache.entries.empty() && !GetCardStore().open && &layer == &work.model->layers[layerIndex]; // `open`: set once, before the first block. The slots may grow while this runs.
	if (keep)
		cache.ticket++;
	for (;;)
	{
		std::vector<StreamEntry*> taken;
		std::vector<uint32_t> group; // Experts of this round.
		std::vector<WeightView> read; // Their weights, in the buffers of the stream.
		if (stream)
		{
			taken = TakeExperts(*work.stream);
			read.resize(taken.size() * 3);
			for (size_t i = 0; i < taken.size(); i++)
			{
				group.push_back(taken[i]->expert);
				for (int v = 0; v < 3; v++)
				{
					read[i * 3 + v] = *work.stream->views[v];
					read[i * 3 + v].data = taken[i]->data[v];
				}
			}
		}
		else if (cached)
		{
			std::vector<uint32_t> now;
			if (!left.empty())
				now = TakeCached(cache, places, left);
			read.resize(now.size() * 3);
			for (size_t i = 0; i < now.size(); i++)
			{
				group.push_back(needed[now[i]]);
				for (int v = 0; v < 3; v++)
				{
					read[i * 3 + v] = *cache.views[layerIndex][v];
					read[i * 3 + v].data = cache.entries[places[now[i]]].data[v];
				}
			}
		}
		else if (withShared)
			group = needed;
		EndPart(work, PART_DISK);
		if (group.empty())
			break;
		auto addGroup = [&](int view, const WeightView& weight, const FewInputs& input, bool bySlot, float* out)
		{
			for (size_t i = 0; i < group.size(); i++)
				if (stream || cached)
					addRouted(read[i * 3 + view], 0, group[i], input, bySlot, out);
				else
					addRouted(weight, group[i], group[i], input, bySlot, out);
		};
		std::vector<uint32_t> mine; // Slots of this group.
		for (uint32_t e : group)
			mine.insert(mine.end(), users[e].begin(), users[e].end());

		work.products.clear();
		addGroup(0, layer.expertGate, work.input, false, work.gated.x.data());
		addGroup(1, layer.expertUp, work.input, false, up.data());
		if (withShared)
		{
			AddProduct(work.products, layer.sharedGate, 0, work.input, work.sharedGated.x.data());
			AddProduct(work.products, layer.sharedUp, 0, work.input, sharedUp.data());
		}
		RunProducts(work.storage, work.products);
#ifdef DQ_SLICES
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t i = 0; i < (int64_t)group.size(); i++)
		{
			SliceTotals mine = CountExpert(stream ? read[i * 3 + 1] : layer.expertUp, stream ? 0 : group[i], group[i], users[group[i]], used, work.input.x.data(), work.gated.x.data(), up.data());
			#pragma omp critical
			AddSlices(g_slices[count == 1 ? 0 : count < 64 ? 1 : 2], mine);
		}
#endif
		#pragma omp parallel for schedule(static)
		for (int64_t s = 0; s < (int64_t)(mine.size() + (withShared ? count : 0)); s++)
		{
			bool routed = s < (int64_t)mine.size();
			FewInputs& in = routed ? work.gated : work.sharedGated;
			uint32_t column = routed ? mine[s] : (uint32_t)(s - mine.size());
			float* x = GetInput(in, column);
			const float* other = (routed ? up.data() : sharedUp.data()) + column * in.cols;
			for (uint64_t i = 0; i < in.cols; i++)
				x[i] = GetSilu(x[i]) * other[i];
			if (routed ? digits : sharedDigits)
				QuantizeColumn(in, column);
		}
		work.products.clear();
		addGroup(2, layer.expertDown, work.gated, true, parts.data());
		if (withShared)
			AddProduct(work.products, layer.sharedDown, 0, work.sharedGated, sharedParts.data());
		RunProducts(work.storage, work.products);
		if (keep)
		{
			std::vector<StreamedExpert> list(group.size());
			for (size_t i = 0; i < group.size(); i++)
			{
				std::vector<uint32_t> tokens;
				for (uint32_t slot : users[group[i]])
					tokens.push_back(slot / used);
				list[i].expert = group[i];
				list[i].worth = GetBlockWorth(cache, tokens);
				std::copy_n(taken[i]->data, 3, list[i].data);
			}
			KeepStreamed(cache, layerIndex, list);
		}
		if (stream)
			ReleaseExperts(*work.stream, taken);
		withShared = false;
		EndPart(work, PART_EXPERTS);
	}
	if (keep && layerIndex + 1 == c.layers)
		cache.tokens += count;
	if (stream && layerIndex + 1 < c.layers)
		GuessNextLayer(work, layerIndex + 1);
    }

	if (work.sockets)
		PlugExperts(*work.sockets, layerIndex, work.position, count, used, chosen.data(), c.hidden, parts.data(), sharedParts.data());
	work.block.assign((size_t)count * c.hidden, 0.0f);
	#pragma omp parallel for schedule(static) if (count > 2)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		float* out = work.block.data() + t * c.hidden;
		for (uint32_t i = 0; i < used; i++)
		{
			float weight = weights[t * used + i];
			const float* part = parts.data() + (t * used + i) * c.hidden;
			for (uint32_t j = 0; j < c.hidden; j++)
				out[j] += weight * part[j];
		}
		float weight = GetSigmoid(shared[t]);
		const float* part = sharedParts.data() + t * c.hidden;
		for (uint32_t j = 0; j < c.hidden; j++)
			out[j] += weight * part[j];
	}
	if (work.expertsDone)
		work.expertsDone(layerIndex, chosen, weights, shared);
}

inline void StartBlockWork(BlockWork& work, const RunState& run, uint32_t count)
{
	work.model = run.model;
	work.config = &run.model->config;
	work.storage = run.storage;
	work.yarn = &run.yarn;
	work.sockets = run.sockets;
	work.position = run.position;
	work.count = count;
	work.blocks++;
	work.mark = std::chrono::steady_clock::now();
	work.residual.resize((size_t)count * GetWideDim(run.model->config));
}

// Rows of `output` for the tokens from `first` on: scores [count - first][rows].
inline void ScoreBlock(BlockWork& work, const MixerWeights& mixer, const std::vector<WeightView>& outputs, uint32_t first, std::vector<std::vector<float>>& scores)
{
	uint32_t wide = GetWideDim(*work.config), all = work.count;
	BlockWork head;
	head.model = work.model;
	head.config = work.config;
	head.storage = work.storage;
	head.yarn = work.yarn;
	head.count = all - first;
	head.residual.assign(work.residual.begin() + (size_t)first * wide, work.residual.end());
	MixBlock(head, mixer, false);
	bool digits = false;
	for (const WeightView& view : outputs)
		digits = digits || UsesDigits(head, view);
	SetBlockInput(head, digits);
	scores.resize(outputs.size());
	head.products.clear();
	CardChoice& choice = GetCardChoices().output;
	bool timed = false, toCard = false; // The time is taken when the one product of this call is the output layer for one token.
	double from = GetCardTime();
	for (size_t i = 0; i < outputs.size(); i++)
	{
		scores[i].resize(head.count * outputs[i].rows);
		if (digits && head.count <= 8 && HasCardOutput(outputs[i]))
		{
			timed = outputs.size() == 1 && head.count == 1;
			toCard = WantsCard(choice);
			uint32_t done = 0;
			while (toCard && done < head.count && RunCardOutput(outputs[i], head.input, done, scores[i].data() + (size_t)done * outputs[i].rows))
				done++;
			if (toCard && done == head.count)
				continue;
		}
		AddProduct(head.products, outputs[i], 0, head.input, scores[i].data());
	}
	RunProducts(head.storage, head.products);
	if (timed)
		TellCard(choice, toCard, (GetCardTime() - from) * 1e3);
}

// One layer for the tokens whose residual is in `work`.
inline bool RunLayerBlock(RunState& run, BlockWork& work, uint32_t i, const int32_t* tokens, BlockUndo* undo, std::string& error)
{
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[i];
	size_t wide = GetWideDim(c);
	if ((int32_t)i == c.pleLayer && !AddPleBlock(run, work, layer, tokens, undo, error))
		return false;
	if ((int32_t)i == c.pleLayer)
		RecordReals(work, "res_ple", i, work.residual, wide);
	EndPart(work, PART_NGRAM);
	MixBlock(work, layer.attnMix, true);
	EndPart(work, PART_MIX);
	if (work.mixDone)
		work.mixDone(i, 0);
	RecordReals(work, "attn_mixed", i, work.mixed, c.hidden);
	RecordReals(work, "attn_inject", i, work.inject, c.streams);
	if (layer.linear)
		RunLinearBlock(run, work, layer, run.linear[i], undo ? &undo->linear[i] : nullptr);
	else
		RunAttentionBlock(run, work, layer, run.attention[i], run.position);
	EndPart(work, layer.linear ? PART_LINEAR : PART_ATTENTION);
	if (work.blockDone)
		work.blockDone(i);
	RecordReals(work, "attn_block", i, work.block, c.hidden);
	AddBlock(work);
	RecordReals(work, "res_mid", i, work.residual, wide);
	MixBlock(work, layer.ffnMix, true);
	EndPart(work, PART_MIX);
	if (work.mixDone)
		work.mixDone(i, 1);
	RecordReals(work, "ffn_mixed", i, work.mixed, c.hidden);
	RecordReals(work, "ffn_inject", i, work.inject, c.streams);
	RunExpertsBlock(work, layer, i);
	RecordReals(work, "ffn_block", i, work.block, c.hidden);
	AddBlock(work);
	RecordReals(work, "res_layer", i, work.residual, wide);
	EndPart(work, PART_SUM);
	return true;
}

// Threads of a block of READ_FROM tokens or more and of a smaller one. 0: as OpenMP has them. Many tokens fill the second thread
// of each core with sums; for one token both wait for the memory and get in each other's way.
constexpr uint32_t READ_FROM = 64;
inline int g_readThreads = 0, g_writeThreads = 0;

// Runs `count` tokens from the next position on. logits: [count - logitsFrom][vocab], in one
// list. wide: [count][wide]. Both, and undo, may be null.
inline bool RunBlock(RunState& run, BlockWork& work, const int32_t* tokens, uint32_t count, uint32_t logitsFrom, std::vector<float>* logits, std::vector<float>* wideOut, BlockUndo* undo, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	if (count == 0 || run.position + count > run.maxContext)
	{
		error = count ? "the context is full" : "empty block";
		return false;
	}
	for (uint32_t t = 0; t < count; t++)
		if (tokens[t] < 0 || (uint32_t)tokens[t] >= c.vocab)
		{
			error = "token out of range";
			return false;
		}
	if (int threads = count >= READ_FROM ? g_readThreads : g_writeThreads)
		omp_set_num_threads(threads);
	StartBlockWork(work, run, count);
	run.touched = run.touched || ChangesWords(run.sockets, run.position, run.position + count);
	uint32_t wide = GetWideDim(c);
	if (work.marks)
		for (BlockMark& mark : *work.marks)
			if (mark.memories && mark.position > run.position && mark.position <= run.position + count)
				mark.linear.resize(c.layers);
	for (uint32_t t = 0; t < count; t++)
		for (uint32_t s = 0; s < c.streams; s++)
			DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, work.residual.data() + (size_t)t * wide + (size_t)s * c.hidden);
	if (undo)
	{
		undo->position = run.position;
		undo->tokens.assign(tokens, tokens + count);
		undo->linear.resize(c.layers);
		undo->ngram = run.ngram;
		undo->pleHistory = run.pleHistory;
		undo->pleNext = run.pleNext;
	}
	for (uint32_t i = 0; i < c.layers; i++)
	{
		if (work.stream && count >= g_streamFrom)
			for (uint32_t next = i ? i + COMMON_AHEAD : 1; next <= i + COMMON_AHEAD && next < c.layers; next++)
				FetchCommon(model, next);
		if (!RunLayerBlock(run, work, i, tokens, undo, error))
			return false;
		if (work.layers)
			(*work.layers)[i].assign(work.residual.end() - wide, work.residual.end());
		if (work.layerDone)
			work.layerDone(i + 1);
	}
	if (wideOut)
		*wideOut = work.residual;
	if (work.marks)
		for (BlockMark& mark : *work.marks)
			if (mark.position > run.position && mark.position <= run.position + count)
			{
				size_t end = (size_t)(mark.position - run.position) * wide;
				mark.hidden.assign(work.residual.begin() + end - wide, work.residual.begin() + end);
			}
	if (logits && logitsFrom < count)
	{
		std::vector<std::vector<float>> scores;
		ScoreBlock(work, model.headMix, { model.output }, logitsFrom, scores);
		*logits = std::move(scores[0]);
		EndPart(work, PART_OUTPUT);
	}
	run.position += count;
	return true;
}

inline void CutAttention(const ModelConfig& c, AttentionState& state, uint32_t position)
{
	state.past.resize(std::min<size_t>(state.past.size(), position));
	size_t listed = position - state.past.size();
	state.keys.resize(listed * c.kvHeads * c.headDim);
	state.values.resize(listed * c.kvHeads * c.headDim);
	state.indexKeys.resize((size_t)(position - state.indexFrom) * c.indexDim);
	state.blocks = std::min(state.blocks, position / c.blockSize);
	state.blockKeys.resize((size_t)state.blocks * c.indexDim);
}

// Leaves the state as if only the first `keep` tokens of the last block had run.
inline void KeepTokens(RunState& run, const BlockUndo& undo, uint32_t keep)
{
	const ModelConfig& c = run.model->config;
	if (keep >= undo.tokens.size())
		return;
	run.position = undo.position + keep;
	run.ngram = undo.ngram;
	run.pleHistory = undo.pleHistory;
	run.pleNext = undo.pleNext;
	if (c.pleLayer >= 0)
		for (uint32_t t = 0; t < keep; t++)
		{
			PushToken(run.ngram, undo.tokens[t]);
			PushPleHistory(run, undo.pleNormed.data() + (size_t)t * GetWideDim(c));
		}
	uint32_t channels = GetSsmChannels(c), keyDim = GetSsmKeyDim(c), dim = c.ssmHeadDim, past = c.ssmKernel - 1;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		if (!run.model->layers[i].linear)
		{
			CutAttention(c, run.attention[i], run.position);
			continue;
		}
		std::vector<float> line = undo.linear[i].conv;
		line.insert(line.end(), undo.linear[i].projected.begin(), undo.linear[i].projected.begin() + (size_t)keep * channels);
		run.linear[i].conv.assign(line.end() - (size_t)past * channels, line.end());
	}
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)c.layers * c.ssmValueHeads; at++)
	{
		size_t i = at / c.ssmValueHeads, h = at % c.ssmValueHeads, size = (size_t)dim * dim;
		if (!run.model->layers[i].linear)
			continue;
		const BlockUndo::Linear& old = undo.linear[i];
		float* memory = run.linear[i].memory.data() + h * size;
		std::copy_n(old.memory.data() + h * size, size, memory);
		for (uint32_t t = 0; t < keep; t++)
		{
			const float* q = old.qkv.data() + (size_t)t * channels + (h % c.ssmKeyHeads) * dim;
			const float* v = old.qkv.data() + (size_t)t * channels + 2 * (size_t)keyDim + h * dim;
			UpdateMemory(memory, dim, old.decay[(size_t)t * c.ssmValueHeads + h], old.rate[(size_t)t * c.ssmValueHeads + h], q + keyDim, v, nullptr, nullptr);
		}
	}
}
