// Is the direction that walks back right, place by place? The sum closing does
// not say that alone. Here the held model runs FORWARD on random changes: a
// change of the state at a layer's entry, in every word at once, must move the
// distance by exactly pull . change. Same for the n-gram rows.
//
// test_frozen MODEL.gguf TOKENS.txt float32|decode TAKE [halves]     exit 1 when a layer is off

#include <random>

#include "../src/PathTrace.h"

using Wide = std::vector<std::vector<double>>; // [word][...]

static const double LIMIT = 1e-9; // Relative to the sizes of the terms. All of it is in double.

inline std::vector<double> RunPlain(const WeightView& w, uint64_t expert, const std::vector<double>& x)
{
	std::vector<float> row(w.cols);
	std::vector<double> out(w.rows, 0.0);
	for (uint64_t r = 0; r < w.rows; r++)
	{
		DecodeRow(w.type, GetWeightRow(w, expert, r), w.cols, row.data());
		for (uint64_t i = 0; i < w.cols; i++)
			out[r] += row[i] * x[i];
	}
	return out;
}

inline std::vector<double> MixChange(const RunState& run, const MixerWeights& mixer, const float* state, const std::vector<double>& change)
{
	std::vector<double> way = GetMixerWay(run, mixer, state), out(run.model->config.hidden, 0.0);
	for (size_t i = 0; i < way.size(); i++)
		out[i % out.size()] += way[i] * change[i];
	return out;
}

inline void WriteChange(const ModelConfig& c, const float* inject, const std::vector<double>& block, std::vector<double>& change)
{
	std::vector<double> weights = GetStreamWeights(c, inject);
	for (size_t i = 0; i < change.size(); i++)
		change[i] += weights[i / c.hidden] * block[i % c.hidden];
}

inline std::vector<double> RunHeldExpert(const RunState& run, const WeightView& gateWeight, const WeightView& upWeight, const WeightView& downWeight, uint64_t expert, const std::vector<float>& x, const std::vector<double>& change, bool halves)
{
	std::vector<float> gate(gateWeight.rows), up(upWeight.rows);
	RunMatVec(run.storage, gateWeight, expert, x.data(), gate.data());
	RunMatVec(run.storage, upWeight, expert, x.data(), up.data());
	std::vector<double> gateChange = RunPlain(gateWeight, expert, change), upChange = RunPlain(upWeight, expert, change);
	for (size_t i = 0; i < gate.size(); i++)
	{
		double held = GetSilu(gate[i]) * upChange[i];
		upChange[i] = halves ? 0.5 * held + 0.5 * GetSigmoid(gate[i]) * gateChange[i] * up[i] : held;
	}
	return RunPlain(downWeight, expert, upChange);
}

// One block of one layer over all the words, oldest first.
inline Wide RunHeldBlock(const PathWork& work, uint32_t index, const Wide& input)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[index];
	const std::vector<WordRecord>& words = *work.words;
	size_t count = words.size();
	uint32_t dim = layer.linear ? c.ssmHeadDim : c.headDim, heads = layer.linear ? c.ssmValueHeads : c.heads;
	Wide out(count), values(count);
	std::vector<std::vector<double>> memory(heads, std::vector<double>(layer.linear ? (size_t)dim * dim : 0, 0.0));
	std::vector<double> slopes;
	WeightView project;
	uint32_t first = 2 * GetSsmKeyDim(c);
	if (layer.linear)
	{
		project = TakeRows(layer.ssmQkv, first, GetSsmValueDim(c));
		slopes = GetValueSlopes(run, layer, project, words, index);
	}
	for (size_t t = 0; t < count; t++)
	{
		const MemoryProbe::Layer& probe = words[t].probe.layers[index];
		std::vector<double> read((size_t)heads * dim, 0.0);
		values[t] = RunPlain(layer.linear ? project : layer.attnV, 0, input[t]);
		for (uint32_t h = 0; h < heads; h++)
			for (uint32_t j = 0; j < dim; j++)
			{
				double& result = read[(size_t)h * dim + j];
				if (!layer.linear)
				{
					for (size_t p = 0; p < probe.visible.size(); p++)
						result += (double)probe.weights[h * probe.visible.size() + p] * values[probe.visible[p]][(size_t)(h / (c.heads / c.kvHeads)) * dim + j];
					continue;
				}
				uint32_t channel = h * dim + j;
				const float* taps = GetReals(layer.ssmConv) + (size_t)(first + channel) * c.ssmKernel;
				double v = 0;
				for (uint32_t tap = 0; tap < c.ssmKernel; tap++)
					if (c.ssmKernel - 1 - tap <= t)
						v += taps[tap] * values[t - (c.ssmKernel - 1 - tap)][channel];
				v *= slopes[t * GetSsmValueDim(c) + channel];
				const float* q = probe.queries.data() + (size_t)(h % c.ssmKeyHeads) * dim;
				const float* k = probe.keys.data() + (size_t)(h % c.ssmKeyHeads) * dim;
				double* row = memory[h].data() + (size_t)j * dim;
				double known = 0;
				for (uint32_t i = 0; i < dim; i++)
				{
					row[i] *= probe.decay[h];
					known += row[i] * k[i];
				}
				for (uint32_t i = 0; i < dim; i++)
				{
					row[i] += probe.rate[h] * (v - known) * k[i];
					result += row[i] * q[i] / std::sqrt((double)dim);
				}
			}
		for (size_t i = 0; i < read.size(); i++)
			read[i] = probe.read[i] != 0 ? read[i] * ((double)probe.output[i] / probe.read[i]) : 0.0;
		out[t] = RunPlain(layer.linear ? layer.ssmOut : layer.attnOut, 0, read);
	}
	return out;
}

// change: of the state each word brings to the block of layer `from`.
inline double RunHeldModel(const PathWork& work, uint32_t from, Wide change, const std::vector<double>& finalDirection)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	for (uint32_t i = from; i < c.layers; i++)
	{
		const LayerWeights& layer = run.model->layers[i];
		Wide input;
		for (size_t t = 0; t < change.size(); t++)
			input.push_back(MixChange(run, layer.attnMix, (*work.words)[t].layers[i].start, change[t]));
		Wide block = RunHeldBlock(work, i, input);
		for (size_t t = 0; t < change.size(); t++)
		{
			const LayerRecord& record = (*work.words)[t].layers[i];
			WriteChange(c, record.blockInject, block[t], change[t]);
			std::vector<double> mixed = MixChange(run, layer.ffnMix, record.middle, change[t]), sum(c.hidden, 0.0);
			std::vector<float> x(record.expertInput, record.expertInput + c.hidden);
			uint32_t misses = 0;
			std::vector<float> shares = GetExpertWeights(run, layer, x, record.chosen, misses);
			for (size_t e = 0; e <= shares.size(); e++)
			{
				bool shared = e == shares.size();
				double weight = shared ? GetSharedWeight(run, layer, x) : shares[e];
				std::vector<double> part = RunHeldExpert(run, shared ? layer.sharedGate : layer.expertGate, shared ? layer.sharedUp : layer.expertUp, shared ? layer.sharedDown : layer.expertDown,
					shared ? 0 : record.chosen[e], x, mixed, work.halves);
				for (uint32_t k = 0; k < c.hidden; k++)
					sum[k] += weight * part[k];
			}
			WriteChange(c, record.expertInject, sum, change[t]);
		}
	}
	double out = 0;
	for (size_t i = 0; i < finalDirection.size(); i++)
		out += finalDirection[i] * change.back()[i];
	return out;
}

inline Wide MakeChange(std::mt19937& random, size_t words, size_t size)
{
	std::normal_distribution<double> normal;
	Wide out(words, std::vector<double>(size));
	for (std::vector<double>& word : out)
		for (double& value : word)
			value = normal(random);
	return out;
}

// Returns how far apart the two sides are, against the sizes of the terms.
inline double CompareWays(const Wide& pull, const Wide& change, double forward)
{
	double back = 0, square = 0;
	for (size_t t = 0; t < pull.size(); t++)
		for (size_t i = 0; i < pull[t].size(); i++)
		{
			back += pull[t][i] * change[t][i];
			square += pull[t][i] * pull[t][i] * change[t][i] * change[t][i];
		}
	return std::fabs(back - forward) / (std::sqrt(square) + 1e-300);
}

int main(int argc, char** argv)
{
	std::string error;
	std::vector<int32_t> tokens;
	Model model;
	if (argc < 5)
		return PrintError("usage: test_frozen MODEL TOKENS float32|decode TAKE [halves]");
	if (!ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], true, model, error))
		return PrintError(error);
	tokens.resize(std::min(tokens.size(), (size_t)atol(argv[4])));
	const ModelConfig& c = model.config;
	RunState run;
	StartRun(run, model, std::string(argv[3]) == "decode" ? STORAGE_DECODE : STORAGE_FLOAT32, (uint32_t)tokens.size());
	std::vector<WordRecord> words(tokens.size());
	std::vector<float> logits, residual;
	for (size_t t = 0; t < tokens.size(); t++)
	{
		words[t].probe.layers.resize(c.layers);
		run.trace = &words[t].step;
		run.probe = &words[t].probe;
		if (!StepToken(run, tokens[t], &logits, &residual, error))
			return PrintError(error);
		IndexWord(words[t], model, tokens[t]);
	}
	PathTrace trace;
	PathWork work;
	Wide rows;
	std::vector<Wide> keep;
	work.halves = argc > 5;
	work.keep = &keep;
	work.keepRows = &rows;
	if (!TracePath(trace, work, run, words, residual, logits, 1, 2, error))
		return PrintError(error);
	std::vector<double> finalDirection = MakeFinalDirection(run, residual, DecodeDifference(model.output, 1, 2));

	std::mt19937 random(20261228);
	double worst = 0;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		Wide change = MakeChange(random, tokens.size(), GetWideDim(c));
		worst = std::max(worst, CompareWays(keep[i], change, RunHeldModel(work, i, change, finalDirection)));
	}
	double worstRows = 0;
	if (c.pleLayer >= 0)
	{
		const LayerWeights& layer = model.layers[(size_t)c.pleLayer];
		Wide change = MakeChange(random, tokens.size(), layer.pleValue.cols), states;
		std::vector<std::vector<double>> normed;
		std::vector<float> taps(c.pleKernel);
		for (size_t t = 0; t < tokens.size(); t++)
		{
			std::vector<double> value = RunPlain(layer.pleValue, 0, change[t]), state(GetWideDim(c));
			normed.push_back(state);
			for (size_t i = 0; i < state.size(); i++)
			{
				state[i] = value[i % c.hidden] * work.ple[t].gate[i / c.hidden];
				normed[t][i] = state[i] * work.ple[t].way[i];
			}
			for (size_t i = 0; i < state.size(); i++)
			{
				DecodeRow(layer.pleConv.type, GetWeightRow(layer.pleConv, 0, i), c.pleKernel, taps.data());
				for (uint32_t k = 0; k < c.pleKernel; k++)
					if ((size_t)(c.pleKernel - 1 - k) * c.pleNgram <= t)
						state[i] += work.ple[t].slope[i] * taps[k] * normed[t - (size_t)(c.pleKernel - 1 - k) * c.pleNgram][i];
			}
			states.push_back(state);
		}
		worstRows = CompareWays(rows, change, RunHeldModel(work, (uint32_t)c.pleLayer, states, finalDirection));
	}
	bool ok = worst <= LIMIT && worstRows <= LIMIT;
	PrintLine("{\"event\":\"frozen\",\"ok\":" + std::string(ok ? "true" : "false") + ",\"worst_layer\":" + WriteReal(worst, 3) + ",\"rows\":" + WriteReal(worstRows, 3) + ",\"words\":" + std::to_string(tokens.size()) + "}");
	CloseModel(model);
	return ok ? 0 : 1;
}
