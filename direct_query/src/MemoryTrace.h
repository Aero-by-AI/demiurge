#pragma once
// How long the heads really hold each word of a text, and what each layer does
// to make up for the loss. Reads what StepToken did; changes nothing in it.
//
// A linear head keeps M = sum over words of v[s] * w[s]. Each new word turns
//   w[s] into decay * (w[s] - rate * (w[s] . k) * k)
// and adds rate * k as its own w, so every word can be followed on its own and
// the sum of them must rebuild M. An attention head forgets nothing: what
// changes is the weight each past word gets.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "Lines.h"
#include "Step.h"

constexpr std::array<uint32_t, 8> TRACE_AGES = { 1, 2, 5, 10, 20, 50, 100, 200 };
constexpr std::array<uint32_t, 5> TRACE_BINS = { 0, 1, 5, 20, 100 }; // First age of each group of the delivery.
constexpr uint32_t TRACE_SETTLED = 20; // The delivery is averaged from this word on, when old words exist.

struct HeadTrace
{
	double fixedDecay = 0; // What the weights alone say: the word's part (alpha) at zero.
	double logDecay = 0;
	double lowestDecay = 1, highestDecay = 0;
	double rate = 0;
	double kept[TRACE_AGES.size()] = {};    // Forgetting and overwriting.
	double decayed[TRACE_AGES.size()] = {}; // Forgetting alone.
	double delivered[TRACE_BINS.size()] = {};
	uint32_t deliveries = 0;
	double sizeBefore = 0, squareBefore = 0; // Logs of the RMS out of the memory...
	double sizeAfter = 0, squareAfter = 0;   // ...and after the norm and the gate.
	uint32_t sizes = 0;
};

struct LayerTrace
{
	bool linear = false;
	std::vector<HeadTrace> heads;
	std::vector<float> values;    // [word][value heads][dim]
	std::vector<float> traces;    // [word][value heads][dim], the w above.
	std::vector<double> born;     // [word][value heads], size of w when written.
	std::vector<double> forgot;   // [word][value heads], sum of the logs of decay up to the word.
	std::vector<double> lastShare; // [word], mean over the heads, delivery to the last word.
	double blockStreams[4] = {}, expertStreams[4] = {}; // Weight of each stream on the way back.
	double size = 0;              // RMS of the state after the layer.
	double entryKept = 0;         // How much of the word's own entry is still in the state.
	double entryCosine = 0;
	double writeSize[2] = {}, writeCosine[2] = {}; // Block and experts, against the state they are added to.
};

struct MemoryTrace
{
	std::vector<LayerTrace> layers;
	MemoryProbe probe;
	uint32_t words = 0;
	uint32_t total = 0;
	double shareGap = 0;  // Largest distance between a sum of deliveries and 1.
	double memoryGap = 0; // Largest relative distance between the rebuilt memory and the real one.
};

inline void StartTrace(MemoryTrace& trace, RunState& run, uint32_t total)
{
	const ModelConfig& c = run.model->config;
	trace = MemoryTrace{};
	trace.total = total;
	trace.layers.resize(c.layers);
	trace.probe.layers.resize(c.layers);
	for (uint32_t i = 0; i < c.layers; i++)
	{
		LayerTrace& layer = trace.layers[i];
		const LayerWeights& weights = run.model->layers[i];
		layer.linear = weights.linear;
		layer.heads.resize(layer.linear ? c.ssmValueHeads : c.heads);
		layer.lastShare.assign(total, 0.0);
		if (!layer.linear)
			continue;
		layer.values.reserve((size_t)total * GetSsmValueDim(c));
		layer.traces.reserve((size_t)total * GetSsmValueDim(c));
		for (uint32_t h = 0; h < c.ssmValueHeads; h++)
			layer.heads[h].fixedDecay = std::exp((double)GetReals(weights.ssmA)[h] * GetSoftplus(GetReals(weights.ssmDt)[h]));
	}
	run.probe = &trace.probe;
}

inline size_t FindBin(uint32_t age)
{
	size_t bin = 0;
	while (bin + 1 < TRACE_BINS.size() && age >= TRACE_BINS[bin + 1])
		bin++;
	return bin;
}

// Shares of one delivery, one per past word; they must add up to 1.
inline void AddDelivery(MemoryTrace& trace, LayerTrace& layer, HeadTrace& head, const std::vector<double>& shares)
{
	double sum = 0;
	for (double share : shares)
		sum += share;
	trace.shareGap = std::max(trace.shareGap, std::fabs(sum - 1.0));
	if (trace.words + 1 == trace.total)
	{
		for (size_t s = 0; s < shares.size(); s++)
			layer.lastShare[s] += shares[s] / (double)layer.heads.size();
	}
	if (trace.words < std::min(TRACE_SETTLED, trace.total - 1))
		return;
	for (size_t s = 0; s < shares.size(); s++)
		head.delivered[FindBin(trace.words - (uint32_t)s)] += shares[s];
	head.deliveries++;
}

inline void AddSizes(HeadTrace& head, const float* before, const float* after, uint32_t dim)
{
	double in = SumProducts(before, before, dim), out = SumProducts(after, after, dim);
	if (in <= 0 || out <= 0)
		return;
	in = 0.5 * std::log(in / dim);
	out = 0.5 * std::log(out / dim);
	head.sizeBefore += in;
	head.squareBefore += in * in;
	head.sizeAfter += out;
	head.squareAfter += out * out;
	head.sizes++;
}

inline void TraceLinear(MemoryTrace& trace, LayerTrace& layer, const MemoryProbe::Layer& probe, const ModelConfig& c)
{
	uint32_t dim = c.ssmHeadDim;
	size_t stride = GetSsmValueDim(c);
	uint32_t now = trace.words;
	layer.values.insert(layer.values.end(), probe.values.begin(), probe.values.end());
	layer.traces.resize(layer.traces.size() + stride);
	double readScale = 1.0 / std::sqrt((double)dim);
	std::vector<double> shares(now + 1);
	for (uint32_t h = 0; h < c.ssmValueHeads; h++)
	{
		HeadTrace& head = layer.heads[h];
		const float* q = probe.queries.data() + (size_t)(h % c.ssmKeyHeads) * dim;
		const float* k = probe.keys.data() + (size_t)(h % c.ssmKeyHeads) * dim;
		const float* read = probe.read.data() + (size_t)h * dim;
		double decay = probe.decay[h], rate = probe.rate[h];
		double logDecay = std::log(std::max(decay, 1e-300));
		head.logDecay += logDecay;
		head.lowestDecay = std::min(head.lowestDecay, decay);
		head.highestDecay = std::max(head.highestDecay, decay);
		head.rate += rate;

		float* own = layer.traces.data() + now * stride + (size_t)h * dim;
		for (uint32_t i = 0; i < dim; i++)
			own[i] = (float)(rate * k[i]);
		layer.born.push_back(std::sqrt(SumProducts(own, own, dim)));
		layer.forgot.push_back(logDecay + (now ? layer.forgot[(size_t)(now - 1) * c.ssmValueHeads + h] : 0.0));
		for (uint32_t s = 0; s < now; s++)
		{
			float* w = layer.traces.data() + s * stride + (size_t)h * dim;
			double hit = rate * SumProducts(w, k, dim);
			for (uint32_t i = 0; i < dim; i++)
				w[i] = (float)(decay * (w[i] - hit * k[i]));
		}

		for (size_t a = 0; a < TRACE_AGES.size() && TRACE_AGES[a] <= now; a++)
		{
			size_t s = now - TRACE_AGES[a];
			size_t at = s * c.ssmValueHeads + h;
			const float* w = layer.traces.data() + s * stride + (size_t)h * dim;
			head.kept[a] += layer.born[at] > 0 ? std::sqrt(SumProducts(w, w, dim)) / layer.born[at] : 0.0;
			head.decayed[a] += std::exp(layer.forgot.back() - layer.forgot[at]);
		}

		double size = SumProducts(read, read, dim);
		if (size > 0)
		{
			for (uint32_t s = 0; s <= now; s++)
			{
				size_t at = s * stride + (size_t)h * dim;
				shares[s] = SumProducts(layer.traces.data() + at, q, dim) * readScale * SumProducts(layer.values.data() + at, read, dim) / size;
			}
			AddDelivery(trace, layer, head, shares);
		}
		AddSizes(head, read, probe.output.data() + (size_t)h * dim, dim);
	}
}

inline void TraceAttention(MemoryTrace& trace, LayerTrace& layer, const MemoryProbe::Layer& probe, const AttentionState& state, const ModelConfig& c)
{
	uint32_t dim = c.headDim;
	size_t stride = (size_t)c.kvHeads * dim;
	size_t count = probe.visible.size();
	for (uint32_t h = 0; h < c.heads; h++)
	{
		HeadTrace& head = layer.heads[h];
		const float* read = probe.read.data() + (size_t)h * dim;
		const float* values = state.values.data() + (size_t)(h / (c.heads / c.kvHeads)) * dim;
		double size = SumProducts(read, read, dim);
		if (size > 0)
		{
			std::vector<double> shares(trace.words + 1, 0.0);
			for (size_t j = 0; j < count; j++)
				shares[probe.visible[j]] = probe.weights[h * count + j] * SumProducts(values + probe.visible[j] * stride, read, dim) / size;
			AddDelivery(trace, layer, head, shares);
		}
		AddSizes(head, read, probe.output.data() + (size_t)h * dim, dim);
	}
}

struct Agreement
{
	double keep = 0;   // How much of a is in b, along a.
	double cosine = 0;
	double ratio = 0;  // |b| / |a|
};

inline Agreement CompareVectors(const std::vector<float>& a, const std::vector<float>& b)
{
	double sizeA = SumProducts(a.data(), a.data(), a.size()), sizeB = SumProducts(b.data(), b.data(), b.size());
	double both = SumProducts(a.data(), b.data(), a.size());
	Agreement out;
	if (sizeA <= 0)
		return out;
	out.keep = both / sizeA;
	out.ratio = std::sqrt(sizeB / sizeA);
	out.cosine = sizeB > 0 ? both / std::sqrt(sizeA * sizeB) : 0.0;
	return out;
}

inline void AddWrite(LayerTrace& layer, int part, const std::vector<float>& before, const std::vector<float>& after)
{
	std::vector<float> write(after.size());
	for (size_t i = 0; i < write.size(); i++)
		write[i] = after[i] - before[i];
	Agreement agreement = CompareVectors(before, write);
	layer.writeSize[part] += agreement.ratio;
	layer.writeCosine[part] += agreement.cosine;
}

// The state of the word, layer after layer, from the marks of the step.
inline void TraceStreams(MemoryTrace& trace, const StepTrace& step, const std::vector<float>& entry, const ModelConfig& c)
{
	std::vector<float> state = entry;
	for (const StepTrace::Mark& mark : step.marks)
	{
		if (mark.layer < 0)
			continue;
		LayerTrace& layer = trace.layers[(size_t)mark.layer];
		std::string name = mark.name;
		const float* values = step.values.data() + mark.start;
		if (name == "attn_inject" || name == "ffn_inject")
		{
			for (uint32_t s = 0; s < c.streams && s < 4; s++)
				(name == "attn_inject" ? layer.blockStreams : layer.expertStreams)[s] += 2.0 * GetSigmoid(values[s] / (float)c.streams);
			continue;
		}
		if (name != "res_ple" && name != "res_mid" && name != "res_layer")
			continue;
		std::vector<float> after(values, values + mark.count);
		if (name != "res_ple")
			AddWrite(layer, name == "res_mid" ? 0 : 1, state, after);
		if (name == "res_layer")
		{
			Agreement agreement = CompareVectors(entry, after);
			layer.size += std::sqrt(SumProducts(after.data(), after.data(), after.size()) / (double)after.size());
			layer.entryKept += agreement.keep;
			layer.entryCosine += agreement.cosine;
		}
		state = std::move(after);
	}
}

// Call after each StepToken that ran with run.probe and run.trace set.
inline void TraceWord(MemoryTrace& trace, const RunState& run, int32_t token)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	std::vector<float> entry(GetWideDim(c));
	for (uint32_t s = 0; s < c.streams; s++)
		DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)token), c.hidden, entry.data() + (size_t)s * c.hidden);
	TraceStreams(trace, *run.trace, entry, c);
	for (uint32_t i = 0; i < c.layers; i++)
	{
		if (trace.layers[i].linear)
			TraceLinear(trace, trace.layers[i], trace.probe.layers[i], c);
		else
			TraceAttention(trace, trace.layers[i], trace.probe.layers[i], run.attention[i], c);
	}
	trace.words++;
}

// Adds the words back together and compares with the memory the run really has.
inline void CheckMemory(MemoryTrace& trace, const RunState& run)
{
	const ModelConfig& c = run.model->config;
	uint32_t dim = c.ssmHeadDim;
	size_t stride = GetSsmValueDim(c);
	std::vector<double> rebuilt((size_t)dim * dim);
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerTrace& layer = trace.layers[i];
		for (uint32_t h = 0; layer.linear && h < c.ssmValueHeads; h++)
		{
			std::fill(rebuilt.begin(), rebuilt.end(), 0.0);
			for (uint32_t s = 0; s < trace.words; s++)
			{
				const float* v = layer.values.data() + s * stride + (size_t)h * dim;
				const float* w = layer.traces.data() + s * stride + (size_t)h * dim;
				for (uint32_t j = 0; j < dim; j++)
				{
					double* row = rebuilt.data() + (size_t)j * dim;
					double value = v[j];
					for (uint32_t k = 0; k < dim; k++)
						row[k] += value * w[k];
				}
			}
			const float* real = run.linear[i].memory.data() + (size_t)h * dim * dim;
			double gap = 0, size = 0;
			for (size_t k = 0; k < rebuilt.size(); k++)
			{
				gap += (rebuilt[k] - real[k]) * (rebuilt[k] - real[k]);
				size += (double)real[k] * real[k];
			}
			if (size > 0)
				trace.memoryGap = std::max(trace.memoryGap, std::sqrt(gap / size));
		}
	}
}

// Standard deviation of logs: 0 = always the same size.
inline double GetSpread(double sum, double squares, uint32_t count)
{
	if (count < 2)
		return 0;
	double mean = sum / count;
	return std::sqrt(std::max(0.0, squares / count - mean * mean));
}

inline std::string WriteHead(const HeadTrace& head, bool linear, uint32_t words)
{
	double shares[TRACE_BINS.size()];
	for (size_t b = 0; b < TRACE_BINS.size(); b++)
		shares[b] = head.deliveries ? head.delivered[b] / head.deliveries : NAN;
	uint32_t sizes = std::max(head.sizes, 1u);
	std::string out = "{\"delivered\":" + WriteReals(shares, TRACE_BINS.size(), 4)
		+ ",\"size_before\":" + WriteReal(std::exp(head.sizeBefore / sizes), 4) + ",\"size_after\":" + WriteReal(std::exp(head.sizeAfter / sizes), 4)
		+ ",\"spread_before\":" + WriteReal(GetSpread(head.sizeBefore, head.squareBefore, head.sizes), 4)
		+ ",\"spread_after\":" + WriteReal(GetSpread(head.sizeAfter, head.squareAfter, head.sizes), 4);
	if (!linear)
		return out + "}";
	double kept[TRACE_AGES.size()], decayed[TRACE_AGES.size()];
	size_t ages = 0;
	for (; ages < TRACE_AGES.size() && TRACE_AGES[ages] < words; ages++)
	{
		kept[ages] = head.kept[ages] / (words - TRACE_AGES[ages]);
		decayed[ages] = head.decayed[ages] / (words - TRACE_AGES[ages]);
	}
	return out + ",\"decay_fixed\":" + WriteReal(head.fixedDecay, 6) + ",\"decay\":" + WriteReal(std::exp(head.logDecay / words), 6)
		+ ",\"decay_low\":" + WriteReal(head.lowestDecay, 6) + ",\"decay_high\":" + WriteReal(head.highestDecay, 6)
		+ ",\"rate\":" + WriteReal(head.rate / words, 4) + ",\"kept\":" + WriteReals(kept, ages, 4) + ",\"decayed\":" + WriteReals(decayed, ages, 4) + "}";
}

inline std::string WriteLayerTrace(const LayerTrace& layer, uint32_t index, uint32_t words)
{
	double block[4], experts[4];
	for (int s = 0; s < 4; s++)
	{
		block[s] = layer.blockStreams[s] / words;
		experts[s] = layer.expertStreams[s] / words;
	}
	std::string out = "{\"event\":\"layer\",\"layer\":" + std::to_string(index) + ",\"linear\":" + (layer.linear ? "true" : "false")
		+ ",\"size\":" + WriteReal(layer.size / words, 5) + ",\"entry_kept\":" + WriteReal(layer.entryKept / words, 4) + ",\"entry_cosine\":" + WriteReal(layer.entryCosine / words, 4)
		+ ",\"write_size\":[" + WriteReal(layer.writeSize[0] / words, 4) + "," + WriteReal(layer.writeSize[1] / words, 4) + "]"
		+ ",\"write_cosine\":[" + WriteReal(layer.writeCosine[0] / words, 4) + "," + WriteReal(layer.writeCosine[1] / words, 4) + "]"
		+ ",\"streams\":[" + WriteReals(block, 4, 4) + "," + WriteReals(experts, 4, 4) + "],\"heads\":[";
	for (size_t h = 0; h < layer.heads.size(); h++)
		out += (h ? "," : "") + WriteHead(layer.heads[h], layer.linear, words);
	// Word by word at the end of the text: what is left of it, and its part of the last delivery.
	std::vector<double> left(layer.linear ? words : 0, 0.0);
	size_t heads = layer.heads.size(), dim = left.empty() ? 0 : layer.values.size() / words / heads;
	for (size_t s = 0; s < left.size(); s++)
	{
		for (size_t h = 0; h < heads; h++)
		{
			const float* w = layer.traces.data() + (s * heads + h) * dim;
			double born = layer.born[s * heads + h];
			left[s] += born > 0 ? std::sqrt(SumProducts(w, w, dim)) / born / (double)heads : 0.0;
		}
	}
	return out + "],\"word_left\":" + WriteReals(left.data(), left.size(), 3) + ",\"word_last\":" + WriteReals(layer.lastShare.data(), layer.lastShare.size(), 3) + "}";
}
