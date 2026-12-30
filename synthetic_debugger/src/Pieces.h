#pragma once
// Takes the write of heads and experts out of a block already made. Used by the touches.

#include "Tape.h"

// A block without the write of some of its heads.
inline void RemoveHeads(const RunState& run, const LayerWeights& layer, const std::vector<float>& output, const std::vector<Knock>& knocks, std::vector<float>& block)
{
	const ModelConfig& c = run.model->config;
	const WeightView& out = layer.linear ? layer.ssmOut : layer.attnOut;
	uint32_t dim = layer.linear ? c.ssmHeadDim : c.headDim;
	std::vector<float> met = GetMetInput(run, out, output.data()), row(out.cols);
	for (uint32_t r = 0; r < c.hidden; r++)
	{
		DecodeRow(out.type, GetWeightRow(out, 0, r), out.cols, row.data());
		double gone = 0;
		for (const Knock& knock : knocks)
			gone += knock.amount * SumProducts(row.data() + (size_t)knock.index * dim, met.data() + (size_t)knock.index * dim, dim);
		block[r] = (float)(block[r] - gone);
	}
}

inline void RemoveExperts(const RunState& run, const LayerWeights& layer, const std::vector<float>& x, const std::vector<uint32_t>& chosen, const std::vector<Knock>& knocks, std::vector<float>& block, KnockResult& result)
{
	uint32_t misses = 0;
	std::vector<float> shares = GetExpertWeights(run, layer, x, chosen, misses), part;
	std::vector<double> gone(block.size(), 0.0);
	for (const Knock& knock : knocks)
	{
		double weight = 0;
		if (knock.kind == PIECE_SHARED)
		{
			RunExpert(run, layer.sharedGate, layer.sharedUp, layer.sharedDown, 0, x, part);
			weight = GetSharedWeight(run, layer, x);
		}
		else
		{
			size_t at = (size_t)(std::find(chosen.begin(), chosen.end(), knock.index) - chosen.begin());
			if (at == chosen.size())
			{
				result.absent++;
				continue;
			}
			RunExpert(run, layer.expertGate, layer.expertUp, layer.expertDown, knock.index, x, part);
			weight = shares[at];
		}
		for (size_t i = 0; i < gone.size(); i++)
			gone[i] += knock.amount * weight * part[i];
	}
	for (size_t i = 0; i < gone.size(); i++)
		block[i] = (float)(block[i] - gone[i]);
}
