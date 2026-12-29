#pragma once
// Which pieces made word A beat word B: the score distance split into one
// parcel per head, expert, entry word and n-gram table, all of the last word.
//
// The four streams only receive sums, so with the final norm and the final gate
// held at the values they had, the distance is a plain sum over the writes.
// That says how the sum was made, not who caused it: a piece that only opened a
// gate or chose a route gets nothing here.
//
// Changes nothing in StepToken. Reads the marks it leaves and redoes the pieces
// with the same functions.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../../direct_query/src/MemoryTrace.h"

enum PieceKind
{
	PIECE_ENTRY,
	PIECE_PLE,
	PIECE_LINEAR_HEAD,
	PIECE_ATTENTION_HEAD,
	PIECE_EXPERT,
	PIECE_SHARED,
	PIECE_KINDS
};

inline constexpr const char* PIECE_NAMES[PIECE_KINDS] = { "entry", "ple", "linear_head", "attention_head", "expert", "shared" };

struct Piece
{
	PieceKind kind = PIECE_ENTRY;
	int layer = -1;
	uint32_t index = 0;           // The head, or the number of the expert.
	std::vector<double> streams;  // Parcel through each stream.
	double credit = 0;            // Their sum.
	double size = 0;              // Energy of the write against the state it met.
	std::vector<double> words;    // Heads only, when the whole text was traced: parcel by word read.
	double wordRounding = 0;      // What the rounding of the head's output adds to them.
};

struct AnswerTrace
{
	std::vector<Piece> pieces;
	uint32_t a = 0, b = 0;
	double margin = 0;       // Score of A minus score of B, as the run gave them.
	double inputRounding = 0; // Parcel of the Q8 rounding of the last input. Not a piece.
	double sum = 0;          // Pieces plus inputRounding.
	double sizes = 0;        // The same, without signs.
	double stateGap = 0;     // Largest relative distance, by stream, between the rebuilt state and the real one.
	double writeGap = 0;     // Same, between each block and the sum of its pieces.
	double wordGap = 0;      // Largest distance between a head and the sum of its words, against their sizes.
	uint32_t routeMisses = 0; // Experts that are not the ones the run used.
};

// Everything needed to turn a write into its parcel.
struct AnswerWork
{
	const RunState* run = nullptr;
	const MemoryTrace* memory = nullptr; // Null: heads are not opened by word.
	std::vector<double> direction;       // [wide], final norm and gate included.
	std::vector<float> state;            // [wide], the real one before the write.
	std::vector<double> rebuilt;         // [wide], sum of the writes so far.
};

inline std::vector<double> DecodeDifference(const WeightView& w, uint32_t a, uint32_t b)
{
	std::vector<float> rowA(w.cols), rowB(w.cols);
	DecodeRow(w.type, GetWeightRow(w, 0, a), w.cols, rowA.data());
	DecodeRow(w.type, GetWeightRow(w, 0, b), w.cols, rowB.data());
	std::vector<double> out(w.cols);
	for (size_t i = 0; i < out.size(); i++)
		out[i] = (double)rowA[i] - (double)rowB[i];
	return out;
}

// What MixStreams multiplies each place of the state by, with the norm and the
// gate held at what this state gave them.
inline std::vector<double> GetMixerWay(const RunState& run, const MixerWeights& mixer, const float* state)
{
	const ModelConfig& c = run.model->config;
	std::vector<float> normed(state, state + GetWideDim(c)), low(c.mixRank), gate(GetWideDim(c));
	NormStreams(c, normed, mixer.norm);
	RunMatVec(run.storage, mixer.down, 0, normed.data(), low.data());
	for (float& value : low)
		value = GetSilu(value / (float)c.streams);
	RunMatVec(run.storage, mixer.up, 0, low.data(), gate.data());

	std::vector<double> out(GetWideDim(c));
	for (uint32_t s = 0; s < c.streams; s++)
	{
		size_t base = (size_t)s * c.hidden;
		double mean = SumProducts(state + base, state + base, c.hidden) / (double)c.hidden;
		double scale = 1.0 / std::sqrt(mean + (double)c.normEps);
		for (uint32_t i = 0; i < c.hidden; i++)
			out[base + i] = (double)GetSigmoid(gate[base + i]) * GetReals(mixer.norm)[base + i] * scale / (double)c.streams;
	}
	return out;
}

inline std::vector<double> MakeFinalDirection(const RunState& run, const std::vector<float>& residual, const std::vector<double>& difference)
{
	std::vector<double> out = GetMixerWay(run, run.model->headMix, residual.data());
	for (size_t i = 0; i < out.size(); i++)
		out[i] *= difference[i % difference.size()];
	return out;
}

// weights: how much of the write each stream takes. write: [hidden].
inline void AddPiece(AnswerTrace& trace, AnswerWork& work, Piece piece, const double* write, const std::vector<double>& weights)
{
	uint32_t hidden = work.run->model->config.hidden;
	double energy = 0;
	for (uint32_t i = 0; i < hidden; i++)
		energy += write[i] * write[i];
	for (size_t s = 0; s < weights.size(); s++)
	{
		size_t base = s * hidden;
		double parcel = 0;
		for (uint32_t i = 0; i < hidden; i++)
		{
			double value = weights[s] * write[i];
			parcel += work.direction[base + i] * value;
			work.rebuilt[base + i] += value;
		}
		piece.streams.push_back(parcel);
		piece.credit += parcel;
		double before = SumProducts(work.state.data() + base, work.state.data() + base, hidden);
		if (before > 0)
			piece.size += weights[s] * weights[s] * energy / before;
	}
	piece.size = std::sqrt(piece.size);
	trace.pieces.push_back(std::move(piece));
}

// A write that is already different in each stream: the entry word and the n-gram table.
inline void AddWidePiece(AnswerTrace& trace, AnswerWork& work, PieceKind kind, int layer, const std::vector<double>& write)
{
	const ModelConfig& c = work.run->model->config;
	Piece piece;
	piece.kind = kind;
	piece.layer = layer;
	for (uint32_t s = 0; s < c.streams; s++)
	{
		double parcel = 0, energy = 0;
		for (size_t i = (size_t)s * c.hidden; i < (size_t)(s + 1) * c.hidden; i++)
		{
			parcel += work.direction[i] * write[i];
			energy += write[i] * write[i];
			work.rebuilt[i] += write[i];
		}
		piece.streams.push_back(parcel);
		piece.credit += parcel;
		double before = SumProducts(work.state.data() + (size_t)s * c.hidden, work.state.data() + (size_t)s * c.hidden, c.hidden);
		if (before > 0)
			piece.size += energy / before;
	}
	piece.size = std::sqrt(piece.size);
	trace.pieces.push_back(std::move(piece));
}

inline double GetRelativeGap(const double* rebuilt, const float* real, size_t count)
{
	double gap = 0, size = 0;
	for (size_t i = 0; i < count; i++)
	{
		gap += (rebuilt[i] - real[i]) * (rebuilt[i] - real[i]);
		size += (double)real[i] * real[i];
	}
	return size > 0 ? std::sqrt(gap / size) : std::sqrt(gap);
}

inline void CheckStreams(AnswerTrace& trace, const AnswerWork& work)
{
	const ModelConfig& c = work.run->model->config;
	for (uint32_t s = 0; s < c.streams; s++)
		trace.stateGap = std::max(trace.stateGap, GetRelativeGap(work.rebuilt.data() + (size_t)s * c.hidden, work.state.data() + (size_t)s * c.hidden, c.hidden));
}

// Splits one head's parcel over the words it read. back: the head's part of the
// output matrix, transposed, times the direction.
inline void SplitWords(AnswerTrace& trace, const AnswerWork& work, Piece& piece, const MemoryProbe::Layer& probe, const double* back, const float* rounded, uint32_t dim)
{
	const ModelConfig& c = work.run->model->config;
	const float* read = probe.read.data() + (size_t)piece.index * dim;
	const float* output = probe.output.data() + (size_t)piece.index * dim;
	std::vector<double> through(dim); // Norm and gate, held as they were.
	for (uint32_t i = 0; i < dim; i++)
	{
		through[i] = read[i] != 0 ? back[i] * ((double)output[i] / read[i]) : 0.0;
		piece.wordRounding += back[i] * ((double)rounded[i] - output[i]);
	}
	piece.words.assign(work.memory->words, 0.0);
	if (piece.kind == PIECE_LINEAR_HEAD)
	{
		const LayerTrace& layer = work.memory->layers[(size_t)piece.layer];
		size_t stride = GetSsmValueDim(c);
		const float* q = probe.queries.data() + (size_t)(piece.index % c.ssmKeyHeads) * dim;
		double scale = 1.0 / std::sqrt((double)dim);
		for (uint32_t s = 0; s < work.memory->words; s++)
		{
			const float* v = layer.values.data() + s * stride + (size_t)piece.index * dim;
			double found = SumProducts(layer.traces.data() + s * stride + (size_t)piece.index * dim, q, dim) * scale;
			for (uint32_t i = 0; i < dim; i++)
				piece.words[s] += through[i] * v[i] * found;
		}
	}
	else
	{
		size_t stride = (size_t)c.kvHeads * dim, count = probe.visible.size();
		const float* values = work.run->attention[(size_t)piece.layer].values.data() + (size_t)(piece.index / (c.heads / c.kvHeads)) * dim;
		for (size_t j = 0; j < count; j++)
		{
			const float* v = values + probe.visible[j] * stride;
			double weight = probe.weights[(size_t)piece.index * count + j];
			for (uint32_t i = 0; i < dim; i++)
				piece.words[probe.visible[j]] += through[i] * v[i] * weight;
		}
	}
	double sum = piece.wordRounding, sizes = std::fabs(piece.wordRounding);
	for (double word : piece.words)
	{
		sum += word;
		sizes += std::fabs(word);
	}
	if (sizes > 0)
		trace.wordGap = std::max(trace.wordGap, std::fabs(sum - piece.credit) / sizes);
}

inline void AddHeads(AnswerTrace& trace, AnswerWork& work, int index, const std::vector<double>& weights, const float* block)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[(size_t)index];
	const MemoryProbe::Layer& probe = run.probe->layers[(size_t)index];
	const WeightView& out = layer.linear ? layer.ssmOut : layer.attnOut;
	uint32_t heads = layer.linear ? c.ssmValueHeads : c.heads;
	uint32_t dim = layer.linear ? c.ssmHeadDim : c.headDim;

	// The matrix met the rounded output, so each head keeps its part of that one.
	std::vector<float> input = probe.output, row(out.cols);
	if (run.storage == STORAGE_DECODE && out.type == TYPE_Q8_0)
		QuantizeInput(probe.output.data(), out.cols, input);
	std::vector<double> writes((size_t)heads * c.hidden), total(c.hidden, 0.0), back(out.cols, 0.0);
	for (uint32_t r = 0; r < c.hidden; r++)
	{
		DecodeRow(out.type, GetWeightRow(out, 0, r), out.cols, row.data());
		for (uint32_t h = 0; h < heads; h++)
		{
			double part = SumProducts(row.data() + (size_t)h * dim, input.data() + (size_t)h * dim, dim);
			writes[(size_t)h * c.hidden + r] = part;
			total[r] += part;
		}
		if (!work.memory)
			continue;
		double pull = 0;
		for (uint32_t s = 0; s < c.streams; s++)
			pull += weights[s] * work.direction[(size_t)s * c.hidden + r];
		for (size_t i = 0; i < back.size(); i++)
			back[i] += pull * row[i];
	}
	trace.writeGap = std::max(trace.writeGap, GetRelativeGap(total.data(), block, c.hidden));
	for (uint32_t h = 0; h < heads; h++)
	{
		Piece piece;
		piece.kind = layer.linear ? PIECE_LINEAR_HEAD : PIECE_ATTENTION_HEAD;
		piece.layer = index;
		piece.index = h;
		AddPiece(trace, work, piece, writes.data() + (size_t)h * c.hidden, weights);
		if (work.memory)
			SplitWords(trace, work, trace.pieces.back(), probe, back.data() + (size_t)h * dim, input.data() + (size_t)h * dim, dim);
	}
}

// The weights RunExperts gave to the experts it chose, in its order. misses
// counts the experts that should have been chosen instead.
inline std::vector<float> GetExpertWeights(const RunState& run, const LayerWeights& layer, const std::vector<float>& x, const std::vector<uint32_t>& chosen, uint32_t& misses)
{
	const ModelConfig& c = run.model->config;
	std::vector<float> share(c.experts), out;
	RunMatVec(run.storage, layer.router, 0, x.data(), share.data(), true);
	float best = *std::max_element(share.begin(), share.end());
	double all = 0;
	for (float& value : share)
	{
		value = std::exp(value - best);
		all += value;
	}
	for (float& value : share)
		value = (float)(value / all);
	float chosenTotal = 0, lowest = INFINITY;
	std::vector<bool> used(c.experts, false);
	for (uint32_t expert : chosen)
	{
		chosenTotal += share[expert];
		lowest = std::min(lowest, share[expert]);
		used[expert] = true;
	}
	chosenTotal = std::max(chosenTotal, 6.103515625e-5f);
	for (uint32_t e = 0; e < c.experts; e++)
		misses += !used[e] && share[e] > lowest;
	for (uint32_t expert : chosen)
		out.push_back(share[expert] / chosenTotal);
	return out;
}

inline float GetSharedWeight(const RunState& run, const LayerWeights& layer, const std::vector<float>& x)
{
	float open = 0;
	RunMatVec(run.storage, layer.sharedSwitch, 0, x.data(), &open, true);
	return GetSigmoid(open);
}

// chosen: the experts the run used, in its order.
inline void AddExperts(AnswerTrace& trace, AnswerWork& work, int index, const std::vector<double>& weights, const std::vector<float>& x, const std::vector<uint32_t>& chosen, const float* block)
{
	const RunState& run = *work.run;
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[(size_t)index];

	std::vector<float> part, shares = GetExpertWeights(run, layer, x, chosen, trace.routeMisses);
	std::vector<double> write(c.hidden), total(c.hidden, 0.0);
	auto add = [&](PieceKind kind, uint32_t number, float weight)
	{
		for (uint32_t i = 0; i < c.hidden; i++)
		{
			write[i] = (double)weight * part[i];
			total[i] += write[i];
		}
		Piece piece;
		piece.kind = kind;
		piece.layer = index;
		piece.index = number;
		AddPiece(trace, work, piece, write.data(), weights);
	};
	for (size_t i = 0; i < chosen.size(); i++)
	{
		RunExpert(run, layer.expertGate, layer.expertUp, layer.expertDown, chosen[i], x, part);
		add(PIECE_EXPERT, chosen[i], shares[i]);
	}
	RunExpert(run, layer.sharedGate, layer.sharedUp, layer.sharedDown, 0, x, part);
	add(PIECE_SHARED, 0, GetSharedWeight(run, layer, x));
	trace.writeGap = std::max(trace.writeGap, GetRelativeGap(total.data(), block, c.hidden));
}

inline std::vector<double> GetStreamWeights(const ModelConfig& c, const float* inject)
{
	std::vector<double> out;
	for (uint32_t s = 0; s < c.streams; s++)
		out.push_back(2.0f * GetSigmoid(inject[s] / (float)c.streams));
	return out;
}

// Call after a StepToken that ran with run.trace and run.probe set. residual and
// logits: what that call gave. memory: null, or the trace of the whole text up to
// this word.
inline bool TraceAnswer(AnswerTrace& trace, const RunState& run, int32_t token, const std::vector<float>& residual, const std::vector<float>& logits, uint32_t a, uint32_t b, const MemoryTrace* memory, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	if (!run.trace || !run.probe || a >= c.vocab || b >= c.vocab || a == b)
	{
		error = "the answer trace needs a traced step and two different words";
		return false;
	}
	trace = AnswerTrace{};
	trace.a = a;
	trace.b = b;
	trace.margin = (double)logits[a] - (double)logits[b];

	AnswerWork work;
	work.run = &run;
	work.memory = memory;
	std::vector<double> difference = DecodeDifference(model.output, a, b);
	work.direction = MakeFinalDirection(run, residual, difference);
	work.rebuilt.assign(GetWideDim(c), 0.0);
	work.state.assign(GetWideDim(c), 0.0f);

	std::vector<float> entry(c.hidden);
	DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)token), c.hidden, entry.data());
	std::vector<double> wide;
	for (uint32_t s = 0; s < c.streams; s++)
		wide.insert(wide.end(), entry.begin(), entry.end());
	AddWidePiece(trace, work, PIECE_ENTRY, -1, wide);
	work.state.assign(wide.begin(), wide.end());

	// The marks come in the order of the step.
	std::vector<double> weights;
	std::vector<float> mixed;
	std::vector<uint32_t> chosen;
	for (const StepTrace::Mark& mark : run.trace->marks)
	{
		std::string name = mark.name;
		const float* values = run.trace->values.data() + mark.start;
		if (name == "res_ple")
		{
			for (size_t i = 0; i < wide.size(); i++)
				wide[i] = (double)values[i] - (double)work.state[i];
			AddWidePiece(trace, work, PIECE_PLE, mark.layer, wide);
		}
		else if (name == "attn_inject" || name == "ffn_inject")
			weights = GetStreamWeights(c, values);
		else if (name == "ffn_mixed")
			mixed.assign(values, values + mark.count);
		else if (name == "experts")
			chosen.assign(values, values + mark.count);
		else if (name == "attn_block")
			AddHeads(trace, work, mark.layer, weights, values);
		else if (name == "ffn_block")
			AddExperts(trace, work, mark.layer, weights, mixed, chosen, values);
		if (name == "res_ple" || name == "res_mid" || name == "res_layer")
		{
			work.state.assign(values, values + mark.count);
			CheckStreams(trace, work);
		}
	}

	// The output matrix met a rounded input. Measured on its own, never as what is left over.
	std::vector<float> last, rounded;
	MixStreams(run, model.headMix, residual, last, nullptr);
	if (run.storage == STORAGE_DECODE && model.output.type == TYPE_Q8_0)
	{
		QuantizeInput(last.data(), c.hidden, rounded);
		for (uint32_t i = 0; i < c.hidden; i++)
			trace.inputRounding += difference[i] * ((double)rounded[i] - last[i]);
	}
	trace.sum = trace.inputRounding;
	trace.sizes = std::fabs(trace.inputRounding);
	for (const Piece& piece : trace.pieces)
	{
		trace.sum += piece.credit;
		for (double parcel : piece.streams)
			trace.sizes += std::fabs(parcel);
	}
	return true;
}

// The rule written in PLANO.md before the first run.
inline double GetAllowedGap(const AnswerTrace& trace)
{
	return 1e-5 + 1e-6 * trace.sizes;
}

inline std::string WritePiece(const Piece& piece)
{
	std::string out = "{\"event\":\"piece\",\"kind\":\"" + std::string(PIECE_NAMES[piece.kind]) + "\",\"layer\":" + std::to_string(piece.layer)
		+ ",\"index\":" + std::to_string(piece.index) + ",\"credit\":" + WriteReal(piece.credit) + ",\"size\":" + WriteReal(piece.size)
		+ ",\"streams\":" + WriteReals(piece.streams.data(), piece.streams.size(), 9);
	if (!piece.words.empty())
		out += ",\"word_rounding\":" + WriteReal(piece.wordRounding) + ",\"words\":" + WriteReals(piece.words.data(), piece.words.size(), 6);
	return out + "}";
}

inline std::string WriteAnswer(const AnswerTrace& trace)
{
	return "{\"event\":\"answer\",\"a\":" + std::to_string(trace.a) + ",\"b\":" + std::to_string(trace.b) + ",\"pieces\":" + std::to_string(trace.pieces.size())
		+ ",\"margin\":" + WriteReal(trace.margin) + ",\"sum\":" + WriteReal(trace.sum) + ",\"gap\":" + WriteReal(std::fabs(trace.sum - trace.margin))
		+ ",\"allowed\":" + WriteReal(GetAllowedGap(trace)) + ",\"sizes\":" + WriteReal(trace.sizes) + ",\"input_rounding\":" + WriteReal(trace.inputRounding)
		+ ",\"state_gap\":" + WriteReal(trace.stateGap) + ",\"write_gap\":" + WriteReal(trace.writeGap) + ",\"word_gap\":" + WriteReal(trace.wordGap)
		+ ",\"route_misses\":" + std::to_string(trace.routeMisses);
}
