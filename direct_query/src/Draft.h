#pragma once
// The model's own next-token guesser (MTP): one attention layer in a file of its own that
// takes the wide state of position i and token i + 1, and guesses token i + 2. Embedding and
// output come from the main model. Same arithmetic as the reference's MtpStep; its answer is
// only a guess, so nothing here can change what the main model says.

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "Block.h"
#include "SmallOutput.h"

struct DraftModel
{
	GgufFile file;
	LayerWeights layer;
	WeightView projectToken;  // The first half of nextn.eh_proj's columns.
	WeightView projectHidden; // The second half.
	WeightView tokenNorm;
	WeightView hiddenNorm;
	MixerWeights headMix;
};

inline bool OpenDraft(const std::string& path, const Model& model, DraftModel& draft, std::string& error)
{
	const ModelConfig& c = model.config;
	ModelConfig other;
	draft = DraftModel{};
	if (!ReadGguf(path, draft.file, error, false) || !ReadConfig(draft.file, true, other, error))
		return false;
	bool same = other.draftLayers == 1 && other.layers == c.layers && other.hidden == c.hidden && other.streams == c.streams && other.mixRank == c.mixRank;
	same = same && other.heads == c.heads && other.kvHeads == c.kvHeads && other.headDim == c.headDim && other.rotaryDim == c.rotaryDim && other.ropeTheta == c.ropeTheta;
	same = same && other.indexHeads == c.indexHeads && other.indexDim == c.indexDim && other.indexTopK == c.indexTopK && other.blockSize == c.blockSize;
	same = same && other.experts == c.experts && other.expertsUsed == c.expertsUsed && other.expertWidth == c.expertWidth && other.sharedWidth == c.sharedWidth && other.normEps == c.normEps;
	if (!same)
	{
		error = "the guesser belongs to another model";
		return false;
	}
	Binder binder{ draft.file, error, false };
	std::string p = "blk." + std::to_string(c.layers) + ".";
	BindMixer(binder, c, p + "hc_attn", true, draft.layer.attnMix);
	BindMixer(binder, c, p + "hc_ffn", true, draft.layer.ffnMix);
	BindAttentionLayer(binder, c, p, draft.layer);
	BindExperts(binder, c, p, draft.layer);
	BindMixer(binder, c, p + "nextn.hc_head", false, draft.headMix);
	draft.tokenNorm = BindWeight(binder, p + "nextn.enorm.weight", c.hidden, 1, 1, { TYPE_F32 });
	draft.hiddenNorm = BindWeight(binder, p + "nextn.hnorm.weight", GetWideDim(c), 1, 1, { TYPE_F32 });
	WeightView both = BindWeight(binder, p + "nextn.eh_proj.weight", 2 * (uint64_t)c.hidden, c.hidden, 1, { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 });
	// Only its own layer: the rest of the file, if any, belongs to the model.
	CheckTensorLeftovers(binder, [&](const std::string& name) { return name.compare(0, p.size(), p) != 0; });
	if (binder.failed)
		return false;
	draft.projectToken = draft.projectHidden = both;
	draft.projectToken.cols = draft.projectHidden.cols = c.hidden; // The stride stays that of the whole row.
	draft.projectHidden.data += GetRowBytes(both.type, c.hidden);
	return true;
}

struct DraftRun
{
	const Model* model = nullptr;
	const DraftModel* draft = nullptr;
	RunState run; // Storage and rope for the shared functions.
	AttentionState attention;
	uint32_t position = 0;
	BlockWork work;
	std::vector<uint32_t> asked;
	SmallOutput output;
	bool whole = false;              // Reads the whole output matrix: slower, to check the small one.
	std::vector<float> hidden;       // [wide], its own state after the last token.
	float runnerUp = 0;              // The chance of the second choice behind its last guess.
};

inline void StartDraft(DraftRun& d, const Model& model, const DraftModel& draft, Storage storage)
{
	d = DraftRun{};
	d.model = &model;
	d.draft = &draft;
	d.run.model = &model;
	d.run.storage = storage;
	d.run.yarn = MakeYarn(model.config.ropeScale, model.config.rotaryDim, model.config.ropeTheta);
	d.asked.assign(model.config.experts, 0);
	BuildSmallOutput(d.output, model.output);
}

// tokens[t] follows the position whose wide state is hidden[t]. The best guess after the last one.
inline void RunDraft(DraftRun& d, const int32_t* tokens, const float* hidden, uint32_t count, int32_t& guess, float& chance)
{
	const Model& model = *d.model;
	const DraftModel& draft = *d.draft;
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c);
	BlockWork& work = d.work;
	StartBlockWork(work, d.run, count);
	work.asked = &d.asked;

	FewInputs embedding, state;
	SetInputs(embedding, count, c.hidden);
	SetInputs(state, count * c.streams, c.hidden);
	for (uint32_t t = 0; t < count; t++)
	{
		DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, GetInput(embedding, t));
		ScaleRmsNorm(GetInput(embedding, t), c.hidden, GetReals(draft.tokenNorm), c.normEps);
		std::copy_n(hidden + (size_t)t * wide, wide, GetInput(state, t * c.streams));
		ScaleRmsNorm(GetInput(state, t * c.streams), wide, GetReals(draft.hiddenNorm), c.normEps); // One norm over all the streams.
	}
	PrepareInputs(embedding, UsesDigits(work, draft.projectToken));
	PrepareInputs(state, UsesDigits(work, draft.projectHidden));
	std::vector<float> fromToken((size_t)count * c.hidden);
	work.products.clear();
	AddProduct(work.products, draft.projectToken, 0, embedding, fromToken.data());
	AddProduct(work.products, draft.projectHidden, 0, state, work.residual.data());
	RunProducts(work.storage, work.products);
	for (size_t t = 0; t < count; t++)
		for (size_t s = 0; s < c.streams; s++)
			for (size_t i = 0; i < c.hidden; i++)
			{
				float& value = work.residual[t * wide + s * c.hidden + i];
				value = fromToken[t * c.hidden + i] + value;
			}

	MixBlock(work, draft.layer.attnMix, true);
	RunAttentionBlock(d.run, work, draft.layer, d.attention, d.position, true); // Only the last one is read below.
	AddBlock(work);
	d.position += count;
	if (count > 1)
	{
		// Only the last position goes on: the others leave nothing but their keys and values.
		work.residual.erase(work.residual.begin(), work.residual.end() - wide);
		work.count = 1;
	}
	MixBlock(work, draft.layer.ffnMix, true);
	RunExpertsBlock(work, draft.layer, 0);
	AddBlock(work);
	d.hidden = work.residual;

	if (!d.whole)
	{
		MixBlock(work, draft.headMix, false);
		FindBestRow(d.output, work.mixed.data(), guess, chance, d.runnerUp);
		return;
	}
	std::vector<std::vector<float>> scores;
	ScoreBlock(work, draft.headMix, { model.output }, 0, scores);
	guess = (int32_t)(std::max_element(scores[0].begin(), scores[0].end()) - scores[0].begin());
	double total = 0;
	for (float score : scores[0])
		total += std::exp((double)score - scores[0][guess]);
	chance = (float)(1 / total);
	float next = -INFINITY;
	for (size_t i = 0; i < scores[0].size(); i++)
		if ((int32_t)i != guess)
			next = std::max(next, scores[0][i]);
	d.runnerUp = (float)(std::exp((double)next - scores[0][guess]) / total);
}

inline void CutDraft(DraftRun& d, uint32_t position)
{
	CutAttention(d.model->config, d.attention, position);
	d.position = position;
}
