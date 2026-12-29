#pragma once
// Several texts in the same pass: each has its own state, and the weights are read once for all of them.
//
// What mixes the tokens of a pass (the matrices) gives each column the same bits whoever is beside it. What depends on
// the past (memory, keys, n-gram history) goes text by text, each with its own. So every text comes out as if alone.

#include "Block.h"

struct Branch
{
	RunState* run = nullptr;
	const int32_t* tokens = nullptr;
	uint32_t count = 0;
	uint32_t first = 0; // Its first token in the pass. Filled by RunBranches.
};

// The residual of one branch in a work of its own, and back: for the n-gram table, that one layer reads.
inline bool AddPleBranches(std::vector<Branch>& branches, BlockWork& work, const LayerWeights& layer, std::string& error)
{
	uint32_t wide = GetWideDim(*work.config);
	for (Branch& b : branches)
	{
		BlockWork own;
		StartBlockWork(own, *b.run, b.count);
		float* residual = work.residual.data() + (size_t)b.first * wide;
		own.residual.assign(residual, residual + (size_t)b.count * wide);
		if (!AddPleBlock(*b.run, own, layer, b.tokens, nullptr, error))
			return false;
		std::copy(own.residual.begin(), own.residual.end(), residual);
	}
	return true;
}

// RunLinearBlock, with a past and a memory for each branch.
inline void RunLinearBranches(std::vector<Branch>& branches, BlockWork& work, const LayerWeights& layer, uint32_t layerIndex)
{
	const ModelConfig& c = *work.config;
	uint32_t channels = GetSsmChannels(c), keyDim = GetSsmKeyDim(c), valueDim = GetSsmValueDim(c);
	uint32_t dim = c.ssmHeadDim, past = c.ssmKernel - 1, heads = c.ssmValueHeads, count = work.count;
	SetBlockInput(work, UsesDigits(work, layer.ssmQkv) || UsesDigits(work, layer.ssmGate) || UsesDigits(work, layer.ssmAlpha) || UsesDigits(work, layer.ssmBeta));
	std::vector<float> projected((size_t)count * channels), alpha((size_t)count * heads), beta((size_t)count * heads);
	work.gate.resize((size_t)count * valueDim);
	work.products.clear();
	AddProduct(work.products, layer.ssmQkv, 0, work.input, projected.data());
	AddProduct(work.products, layer.ssmGate, 0, work.input, work.gate.data());
	AddProduct(work.products, layer.ssmAlpha, 0, work.input, alpha.data());
	AddProduct(work.products, layer.ssmBeta, 0, work.input, beta.data());
	RunProducts(work.storage, work.products);

	std::vector<std::vector<float>> shaped(branches.size());
	for (size_t i = 0; i < branches.size(); i++)
	{
		Branch& b = branches[i];
		LinearState& state = b.run->linear[layerIndex];
		std::vector<float> line((size_t)(past + b.count) * channels);
		std::copy(state.conv.begin(), state.conv.end(), line.begin());
		std::copy_n(projected.begin() + (size_t)b.first * channels, (size_t)b.count * channels, line.begin() + (size_t)past * channels);
		ShapeLinear(c, layer, line, b.count, shaped[i]);
		std::copy_n(line.begin() + (size_t)b.count * channels, state.conv.size(), state.conv.begin());
	}
	SetInputs(work.read, count, valueDim);
	EndPart(work, PART_LINEAR);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)(branches.size() * heads); at++)
	{
		Branch& b = branches[at / heads];
		size_t h = at % heads;
		const std::vector<float>& qkv = shaped[at / heads];
		float* memory = b.run->linear[layerIndex].memory.data() + h * dim * dim;
		for (uint32_t t = 0; t < b.count; t++)
		{
			size_t place = b.first + t;
			const float* q = qkv.data() + (size_t)t * channels + (h % c.ssmKeyHeads) * dim;
			const float* v = qkv.data() + (size_t)t * channels + 2 * (size_t)keyDim + h * dim;
			float* result = GetInput(work.read, (uint32_t)place) + h * dim;
			UpdateMemory(memory, dim, GetDecay(layer, h, alpha[place * heads + h]), GetSigmoid(beta[place * heads + h]), q + keyDim, v, q, result);
			ScaleRmsNorm(result, dim, GetReals(layer.ssmNorm), c.normEps);
			const float* gate = work.gate.data() + place * valueDim + h * dim;
			for (uint32_t j = 0; j < dim; j++)
				result[j] *= GetSigmoid(gate[j]);
		}
	}
	EndPart(work, PART_MEMORY);
	PrepareInputs(work.read, UsesDigits(work, layer.ssmOut));
	work.block.resize((size_t)count * c.hidden);
	work.products.clear();
	AddProduct(work.products, layer.ssmOut, 0, work.read, work.block.data());
	RunProducts(work.storage, work.products);
}

// RunAttentionBlock, where each token sees only its own branch. What comes from a file is read in place by all of them.
inline void RunAttentionBranches(std::vector<Branch>& branches, BlockWork& work, const LayerWeights& layer, uint32_t layerIndex)
{
	const ModelConfig& c = *work.config;
	uint32_t dim = c.headDim, count = work.count;
	size_t queryDim = (size_t)c.heads * 2 * dim, kvDim = (size_t)c.kvHeads * dim, indexDim = (size_t)c.indexHeads * c.indexDim;
	SetBlockInput(work, UsesDigits(work, layer.attnQ) || UsesDigits(work, layer.attnK) || UsesDigits(work, layer.attnV) || UsesDigits(work, layer.indexQ) || UsesDigits(work, layer.indexK));
	std::vector<float> queries(count * queryDim), indexQueries(count * indexDim), keys(count * kvDim), values(count * kvDim), indexKeys((size_t)count * c.indexDim);
	work.products.clear();
	AddProduct(work.products, layer.attnQ, 0, work.input, queries.data());
	AddProduct(work.products, layer.attnK, 0, work.input, keys.data());
	AddProduct(work.products, layer.attnV, 0, work.input, values.data());
	AddProduct(work.products, layer.indexQ, 0, work.input, indexQueries.data());
	AddProduct(work.products, layer.indexK, 0, work.input, indexKeys.data());
	RunProducts(work.storage, work.products);

	std::vector<uint32_t> owner(count);
	for (uint32_t i = 0; i < branches.size(); i++)
		std::fill_n(owner.begin() + branches[i].first, branches[i].count, i);
	#pragma omp parallel for schedule(static) if (count > 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		const Branch& b = branches[owner[t]];
		const RunState& run = *b.run;
		float* query = queries.data() + t * queryDim;
		float* key = keys.data() + t * kvDim;
		float* indexQuery = indexQueries.data() + t * indexDim;
		uint32_t at = run.position + (uint32_t)t - b.first;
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
	for (Branch& b : branches)
	{
		AttentionState& state = b.run->attention[layerIndex];
		uint32_t position = b.run->position;
		state.keys.resize((position - state.past.size()) * kvDim);
		state.values.resize((position - state.past.size()) * kvDim);
		state.indexKeys.resize((size_t)(position - state.indexFrom) * c.indexDim);
		state.keys.insert(state.keys.end(), keys.begin() + b.first * kvDim, keys.begin() + (b.first + b.count) * kvDim);
		state.values.insert(state.values.end(), values.begin() + b.first * kvDim, values.begin() + (b.first + b.count) * kvDim);
		state.indexKeys.insert(state.indexKeys.end(), indexKeys.begin() + (size_t)b.first * c.indexDim, indexKeys.begin() + (size_t)(b.first + b.count) * c.indexDim);
		PoolIndexBlocks(*b.run, layer, state, (position + b.count) / c.blockSize);
	}

	std::vector<std::vector<uint32_t>> visible(count);
	#pragma omp parallel for schedule(dynamic, 1) if (count > 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		const Branch& b = branches[owner[t]];
		visible[t] = SelectPositions(c, b.run->attention[layerIndex], std::vector<float>(indexQueries.begin() + t * indexDim, indexQueries.begin() + (t + 1) * indexDim), b.run->position + (uint32_t)t - b.first + 1);
	}
	SetInputs(work.read, count, (size_t)c.heads * dim);
	float scoreScale = 1.0f / std::sqrt((float)dim);
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)count * c.heads; at++)
	{
		size_t t = at / c.heads, h = at % c.heads;
		const AttentionState& state = branches[owner[t]].run->attention[layerIndex];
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
		}
		for (uint32_t i = 0; i < dim; i++)
			result[i] *= GetSigmoid(gate[i]);
	}
	PrepareInputs(work.read, UsesDigits(work, layer.attnOut));
	work.block.resize((size_t)count * c.hidden);
	work.products.clear();
	AddProduct(work.products, layer.attnOut, 0, work.read, work.block.data());
	RunProducts(work.storage, work.products);
}

// The next tokens of every branch, one or more each, in one pass. logits: [tokens of the pass][vocab].
inline bool RunBranches(std::vector<Branch>& branches, BlockWork& work, std::vector<float>& logits, std::string& error)
{
	if (branches.empty())
	{
		error = "no branches";
		return false;
	}
	const RunState& any = *branches[0].run;
	const Model& model = *any.model;
	const ModelConfig& c = model.config;
	uint32_t count = 0, wide = GetWideDim(c);
	for (Branch& b : branches)
	{
		if (b.run->sockets && !b.run->sockets->plugs.empty())
		{
			error = "the sockets do not reach the branches";
			return false;
		}
		bool fits = b.count > 0 && b.run->model == any.model && b.run->storage == any.storage && b.run->position + b.count <= b.run->maxContext;
		for (uint32_t t = 0; fits && t < b.count; t++)
			fits = b.tokens[t] >= 0 && (uint32_t)b.tokens[t] < c.vocab;
		if (!fits)
		{
			error = "a branch does not fit";
			return false;
		}
		b.first = count;
		count += b.count;
	}
	StartBlockWork(work, any, count);
	for (const Branch& b : branches)
		for (uint32_t t = 0; t < b.count; t++)
			for (uint32_t s = 0; s < c.streams; s++)
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)b.tokens[t]), c.hidden, work.residual.data() + (size_t)(b.first + t) * wide + (size_t)s * c.hidden);
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		if ((int32_t)i == c.pleLayer && !AddPleBranches(branches, work, layer, error))
			return false;
		EndPart(work, PART_NGRAM);
		MixBlock(work, layer.attnMix, true);
		EndPart(work, PART_MIX);
		if (layer.linear)
			RunLinearBranches(branches, work, layer, i);
		else
			RunAttentionBranches(branches, work, layer, i);
		EndPart(work, layer.linear ? PART_LINEAR : PART_ATTENTION);
		AddBlock(work);
		MixBlock(work, layer.ffnMix, true);
		EndPart(work, PART_MIX);
		RunExpertsBlock(work, layer, i);
		AddBlock(work);
		EndPart(work, PART_SUM);
	}
	std::vector<std::vector<float>> scores;
	ScoreBlock(work, model.headMix, { model.output }, 0, scores);
	logits = std::move(scores[0]);
	EndPart(work, PART_OUTPUT);
	for (Branch& b : branches)
		b.run->position += b.count;
	return true;
}
