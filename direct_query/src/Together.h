#pragma once
// Many short texts through one layer, reading its experts from memory once and not once per text.
// The block of a text (linear or attention) runs alone; the experts take the tokens of all of them together.
// A token does not depend on its neighbours there, so the bits are those of RunLayerBlock.

#include "Block.h"

// RunLayerBlock up to the experts.
inline bool RunFirstHalf(RunState& run, BlockWork& work, uint32_t i, const int32_t* tokens, std::string& error)
{
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[i];
	if (run.sockets && !run.sockets->plugs.empty())
	{
		error = "the sockets do not reach texts run together";
		return false;
	}
	if ((int32_t)i == c.pleLayer && !AddPleBlock(run, work, layer, tokens, nullptr, error))
		return false;
	MixBlock(work, layer.attnMix, true);
	if (layer.linear)
		RunLinearBlock(run, work, layer, run.linear[i], nullptr);
	else
		RunAttentionBlock(run, work, layer, run.attention[i], run.position);
	if (work.blockDone)
		work.blockDone(i);
	AddBlock(work);
	return true;
}

struct ExpertsPart
{
	BlockWork work; // count, residual, inject and block of one text.
	std::vector<uint32_t> chosen;
	std::vector<float> weights, shared, gated, sharedGated;
};

// The rest of RunLayerBlock, for the texts of `residuals`, in this order. `seen` (may be empty) gets each text
// before its experts are added: it may change part.work.block. `done` (may be empty) gets it after.
inline void RunSecondHalf(const RunState& run, BlockWork& joint, uint32_t i, const std::vector<std::vector<float>*>& residuals, const std::function<void(size_t, ExpertsPart&)>& seen, const std::function<void(size_t)>& done)
{
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[i];
	const uint32_t MOST = 3000; // Tokens.
	size_t wide = GetWideDim(c), used = c.expertsUsed;
	ExpertsPart part;
	for (size_t first = 0, last; first < residuals.size(); first = last)
	{
		uint32_t count = 0;
		for (last = first; last < residuals.size() && (last == first || count + residuals[last]->size() / wide <= MOST); last++)
			count += (uint32_t)(residuals[last]->size() / wide);
		StartBlockWork(joint, run, count);
		joint.sockets = nullptr;
		size_t at = 0;
		for (size_t k = first; k < last; k++)
			at = std::copy(residuals[k]->begin(), residuals[k]->end(), joint.residual.begin() + at) - joint.residual.begin();
		joint.expertsDone = [&](uint32_t, const std::vector<uint32_t>& chosen, const std::vector<float>& weights, const std::vector<float>& shared)
		{
			size_t from = 0;
			for (size_t k = first; k < last; k++)
			{
				size_t mine = residuals[k]->size() / wide, to = from + mine;
				auto cut = [&](auto& out, const auto& in, size_t row) { out.assign(in.begin() + from * row, in.begin() + to * row); };
				part.work.config = joint.config;
				part.work.count = (uint32_t)mine;
				part.work.residual.swap(*residuals[k]);
				cut(part.work.inject, joint.inject, c.streams);
				cut(part.work.block, joint.block, c.hidden);
				if (seen)
				{
					cut(part.chosen, chosen, used);
					cut(part.weights, weights, used);
					cut(part.shared, shared, 1);
					cut(part.gated, joint.gated.x, used * c.expertWidth);
					cut(part.sharedGated, joint.sharedGated.x, c.sharedWidth);
					seen(k, part);
				}
				AddBlock(part.work);
				part.work.residual.swap(*residuals[k]);
				if (done)
					done(k);
				from = to;
			}
		};
		MixBlock(joint, layer.ffnMix, true);
		RunExpertsBlock(joint, layer, i);
	}
	joint.expertsDone = nullptr;
}
