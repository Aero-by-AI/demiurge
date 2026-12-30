#pragma once
// Changes one value, or a stretch of them, in one word and one layer, and lets
// everything after it react. StepTouched is StepToken with the places to touch:
// without a touch it gives the same bits.

#include "Pieces.h"

enum TouchPlace
{
	TOUCH_ENTRY,   // The word itself, in the streams. Layer 0.
	TOUCH_MEMORY,  // What a memory layer holds, before it reads the word.
	TOUCH_START,   // The streams, before the memory or the attention.
	TOUCH_BLOCK,   // What the memory or the attention writes.
	TOUCH_HEAD,    // One head of it: `first` is the head.
	TOUCH_MIDDLE,  // The streams, before the experts.
	TOUCH_EXPERTS, // What the experts write, together.
	TOUCH_EXPERT,  // One of them, if it is called: `first` is the expert.
	TOUCH_SHARED,  // The one that is always called.
	TOUCH_END,     // The streams, after the layer.
	TOUCH_PLACES
};
static const char* const TOUCH_NAMES[TOUCH_PLACES] = { "entry", "memory", "start", "block", "head", "middle", "experts", "expert", "shared", "end" };

enum TouchKind
{
	TOUCH_SCALE, // value * amount. 0 turns it off.
	TOUCH_ADD,   // value + amount * values[i], or + amount without a list.
	TOUCH_SET    // values[i], or amount without a list.
};

struct Touch
{
	uint32_t from = 0, to = 0; // Words, `to` left out.
	uint32_t layer = 0;
	TouchPlace place = TOUCH_BLOCK;
	TouchKind kind = TOUCH_SCALE;
	double amount = 0;
	size_t first = 0, count = 0; // Count 0: up to the end.
	std::vector<float> values;
};

inline bool IsPiece(TouchPlace place)
{
	return place == TOUCH_HEAD || place == TOUCH_EXPERT || place == TOUCH_SHARED;
}

inline bool CheckTouch(const Touch& touch, const Model& model, std::string& error)
{
	const ModelConfig& c = model.config;
	error = "";
	if (touch.from >= touch.to)
		error = "a touch needs at least one word";
	else if (touch.layer >= c.layers)
		error = "the model has no such layer";
	else if (IsPiece(touch.place) && touch.kind != TOUCH_SCALE)
		error = "a head or an expert can only be scaled";
	else if (touch.place == TOUCH_MEMORY && !model.layers[touch.layer].linear)
		error = "an attention layer has no memory to touch";
	if (!error.empty())
		return false;
	bool linear = model.layers[touch.layer].linear;
	size_t size = GetWideDim(c);
	if (touch.place == TOUCH_BLOCK || touch.place == TOUCH_EXPERTS)
		size = c.hidden;
	else if (touch.place == TOUCH_MEMORY)
		size = (size_t)c.ssmValueHeads * c.ssmHeadDim * c.ssmHeadDim;
	else if (touch.place == TOUCH_HEAD)
		size = linear ? c.ssmValueHeads : c.heads;
	else if (touch.place == TOUCH_EXPERT)
		size = c.experts;
	else if (touch.place == TOUCH_SHARED)
		size = 1;
	size_t count = touch.count ? touch.count : size - std::min(size, touch.first);
	if (touch.first >= size || count > size - touch.first)
		error = "the stretch does not fit the place";
	else if (!touch.values.empty() && touch.values.size() != count)
		error = "the list and the stretch have different sizes";
	return error.empty();
}

inline bool IsTouched(const Touch& touch, uint32_t word, uint32_t layer, TouchPlace place)
{
	return touch.place == place && touch.layer == layer && word >= touch.from && word < touch.to;
}

inline void ApplyTouches(const std::vector<Touch>& touches, uint32_t word, uint32_t layer, TouchPlace place, std::vector<float>& list)
{
	for (const Touch& touch : touches)
	{
		if (!IsTouched(touch, word, layer, place))
			continue;
		size_t first = touch.first;
		size_t count = touch.count ? touch.count : list.size() - first;
		for (size_t i = 0; i < count; i++)
		{
			float& value = list[first + i];
			double given = touch.values.empty() ? 1.0 : (double)touch.values[i];
			if (touch.kind == TOUCH_SCALE)
				value = (float)(value * touch.amount);
			else if (touch.kind == TOUCH_ADD)
				value = (float)(value + touch.amount * given);
			else
				value = touch.values.empty() ? (float)touch.amount : touch.values[i];
		}
	}
}

inline std::vector<Knock> GetPieces(const std::vector<Touch>& touches, uint32_t word, uint32_t layer, bool heads, bool linear)
{
	std::vector<Knock> out;
	for (const Touch& touch : touches)
	{
		if (!IsPiece(touch.place) || (touch.place == TOUCH_HEAD) != heads || !IsTouched(touch, word, layer, touch.place))
			continue;
		PieceKind kind = touch.place == TOUCH_SHARED ? PIECE_SHARED : touch.place == TOUCH_EXPERT ? PIECE_EXPERT : linear ? PIECE_LINEAR_HEAD : PIECE_ATTENTION_HEAD;
		out.push_back({ kind, (int)layer, (uint32_t)touch.first, 1 - touch.amount });
	}
	return out;
}

// StepToken with the touches. absent: experts to touch that the word did not call.
inline bool StepTouched(RunState& run, int32_t token, const std::vector<Touch>& touches, std::vector<float>* logits, std::vector<float>* wideOut, uint32_t& absent, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	uint32_t word = run.position;
	if (word >= run.maxContext)
	{
		error = "the context is full";
		return false;
	}
	if (token < 0 || (uint32_t)token >= c.vocab)
	{
		error = "token out of range";
		return false;
	}
	std::vector<float> residual(GetWideDim(c));
	for (uint32_t s = 0; s < c.streams; s++)
		DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)token), c.hidden, residual.data() + (size_t)s * c.hidden);
	ApplyTouches(touches, word, 0, TOUCH_ENTRY, residual);

	StepTrace own; // The route is needed even when nobody asked for the marks.
	StepTrace* asked = run.trace;
	StepTrace* trace = asked ? asked : &own;
	MemoryProbe probe;
	probe.layers.resize(c.layers);
	std::vector<float> mixed, inject, block;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		run.trace = trace;
		if ((int32_t)i == c.pleLayer)
		{
			if (!AddPle(run, layer, token, residual, error))
			{
				run.trace = asked;
				return false;
			}
			TraceReals(run, "res_ple", i, residual);
		}
		ApplyTouches(touches, word, i, TOUCH_START, residual);
		MixStreams(run, layer.attnMix, residual, mixed, &inject);
		TraceReals(run, "attn_mixed", i, mixed);
		TraceReals(run, "attn_inject", i, inject);
		std::vector<Knock> heads = GetPieces(touches, word, i, true, layer.linear);
		run.probe = heads.empty() ? nullptr : &probe;
		if (layer.linear)
		{
			ApplyTouches(touches, word, i, TOUCH_MEMORY, run.linear[i].memory);
			RunLinearAttention(run, layer, run.linear[i], mixed, block);
		}
		else
			RunAttention(run, layer, run.attention[i], mixed, block);
		run.probe = nullptr;
		if (!heads.empty())
			RemoveHeads(run, layer, probe.layers[i].output, heads, block);
		ApplyTouches(touches, word, i, TOUCH_BLOCK, block);
		TraceReals(run, "attn_block", i, block);
		AddToStreams(c, residual, block, inject);
		ApplyTouches(touches, word, i, TOUCH_MIDDLE, residual);
		TraceReals(run, "res_mid", i, residual);

		MixStreams(run, layer.ffnMix, residual, mixed, &inject);
		TraceReals(run, "ffn_mixed", i, mixed);
		TraceReals(run, "ffn_inject", i, inject);
		RunExperts(run, layer, mixed, block);
		std::vector<Knock> experts = GetPieces(touches, word, i, false, layer.linear);
		if (!experts.empty())
		{
			const StepTrace::Mark& route = trace->marks.back(); // The only mark RunExperts leaves.
			std::vector<uint32_t> chosen(trace->values.begin() + route.start, trace->values.begin() + route.start + route.count);
			KnockResult result;
			RemoveExperts(run, layer, mixed, chosen, experts, block, result);
			absent += result.absent;
		}
		ApplyTouches(touches, word, i, TOUCH_EXPERTS, block);
		TraceReals(run, "ffn_block", i, block);
		AddToStreams(c, residual, block, inject);
		ApplyTouches(touches, word, i, TOUCH_END, residual);
		TraceReals(run, "res_layer", i, residual);
	}
	run.trace = asked;
	if (logits)
		GetScores(run, residual, *logits);
	if (wideOut)
		*wideOut = residual;
	run.position++;
	return true;
}

// The words from the first touched one on, run again with the touches.
// tokens: what follows is forced to be these. write: then the model writes this many of its own.
struct Rerun
{
	uint32_t from = 0;
	std::vector<TapeWord> words;
	uint32_t absent = 0;
	RunState run; // After the last word.
};

inline bool RunAgain(const Tape& tape, const std::vector<Touch>& touches, uint32_t forced, uint32_t write, Rerun& again, std::string& error)
{
	again = Rerun{};
	again.from = (uint32_t)tape.words.size();
	for (const Touch& touch : touches)
	{
		if (!CheckTouch(touch, *tape.run.model, error))
			return false;
		again.from = std::min(again.from, touch.from);
	}
	if (forced > tape.words.size() || again.from >= forced)
	{
		error = "the touch is outside the words that are run again";
		return false;
	}
	if (!SeekTape(tape, again.from, again.run, error))
		return false;
	for (uint32_t at = again.from; at < forced + write; at++)
	{
		TapeWord word;
		std::vector<float> logits;
		word.token = at < forced ? tape.words[at].token : (int32_t)again.words.back().winner;
		again.run.trace = &word.step;
		bool ok = StepTouched(again.run, word.token, touches, &logits, &word.residual, again.absent, error);
		again.run.trace = nullptr;
		if (!ok)
			return false;
		ReadWinner(word, logits);
		again.words.push_back(std::move(word));
	}
	return true;
}
