#pragma once
// The tape of a run: what every word left in every layer, and states to go back to.
//
// The memory of the layers is large, so it is kept only every `every` words; the
// words in between are run again from the nearest one. Keys and values only grow,
// so the ones of the end serve every word: going back is taking the first ones.

#include <chrono>

#include "../../answer_trace/src/KnockOut.h"

struct TapeWord
{
	int32_t token = 0;
	StepTrace step;               // Every mark of StepToken.
	std::vector<float> residual;  // After the last layer: the scores come from it.
	uint32_t winner = 0, second = 0;
	double margin = 0;            // Between the two.
};

struct TapeStop
{
	uint32_t position = 0; // Words already read.
	std::vector<LinearState> linear;
	NgramWindow ngram;
	std::vector<float> pleHistory;
	uint32_t pleNext = 0;
};

struct Tape
{
	uint32_t every = 16;
	std::vector<TapeWord> words;
	std::vector<TapeStop> stops; // The first is before any word.
	RunState run;                // After the last word.
};

inline void ReadWinner(TapeWord& word, const std::vector<float>& logits)
{
	word.winner = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
	word.second = word.winner == 0 ? 1 : 0;
	for (uint32_t i = 0; i < logits.size(); i++)
		if (i != word.winner && logits[i] > logits[word.second])
			word.second = i;
	word.margin = (double)logits[word.winner] - (double)logits[word.second];
}

// The scores of a word, from the state it left.
inline void GetScores(const RunState& run, const std::vector<float>& residual, std::vector<float>& logits)
{
	std::vector<float> mixed;
	MixStreams(run, run.model->headMix, residual, mixed, nullptr);
	logits.resize(run.model->config.vocab);
	RunMatVec(run.storage, run.model->output, 0, mixed.data(), logits.data());
}

inline void AddStop(Tape& tape)
{
	const RunState& run = tape.run;
	TapeStop stop;
	stop.position = run.position;
	stop.linear = run.linear;
	stop.ngram = run.ngram;
	stop.pleHistory = run.pleHistory;
	stop.pleNext = run.pleNext;
	tape.stops.push_back(std::move(stop));
}

inline void StartTape(Tape& tape, const Model& model, Storage storage, uint32_t maxContext, uint32_t every)
{
	tape = Tape{};
	tape.every = std::max(every, 1u);
	StartRun(tape.run, model, storage, maxContext);
	AddStop(tape);
}

inline bool RecordWord(Tape& tape, int32_t token, std::vector<float>* logits, std::string& error)
{
	TapeWord word;
	std::vector<float> scores;
	word.token = token;
	tape.run.trace = &word.step;
	bool ok = StepToken(tape.run, token, &scores, &word.residual, error);
	tape.run.trace = nullptr;
	if (!ok)
		return false;
	ReadWinner(word, scores);
	if (logits)
		*logits = std::move(scores);
	tape.words.push_back(std::move(word));
	if (tape.run.position % tape.every == 0)
		AddStop(tape);
	return true;
}

// The keys and values of the first `position` words.
inline void CutAttention(const ModelConfig& c, const AttentionState& from, uint32_t position, AttentionState& to)
{
	size_t kept = (size_t)position * c.kvHeads * c.headDim;
	to = AttentionState{};
	to.keys.assign(from.keys.begin(), from.keys.begin() + kept);
	to.values.assign(from.values.begin(), from.values.begin() + kept);
	to.indexKeys.assign(from.indexKeys.begin(), from.indexKeys.begin() + (size_t)position * c.indexDim);
	to.blocks = position / c.blockSize;
	to.blockKeys.assign(from.blockKeys.begin(), from.blockKeys.begin() + (size_t)to.blocks * c.indexDim);
}

// `run` becomes the state before the word `position`, as it was then.
inline bool SeekTape(const Tape& tape, uint32_t position, RunState& run, std::string& error)
{
	if (position > tape.words.size())
	{
		error = "the tape has no such word";
		return false;
	}
	const ModelConfig& c = tape.run.model->config;
	size_t at = 0;
	while (at + 1 < tape.stops.size() && tape.stops[at + 1].position <= position)
		at++;
	const TapeStop& stop = tape.stops[at];
	StartRun(run, *tape.run.model, tape.run.storage, tape.run.maxContext);
	run.position = stop.position;
	run.linear = stop.linear;
	run.ngram = stop.ngram;
	run.pleHistory = stop.pleHistory;
	run.pleNext = stop.pleNext;
	for (uint32_t i = 0; i < c.layers; i++)
		if (!run.model->layers[i].linear)
			CutAttention(c, tape.run.attention[i], stop.position, run.attention[i]);
	std::vector<float> residual;
	while (run.position < position)
	{
		const TapeWord& word = tape.words[run.position];
		if (!StepToken(run, word.token, nullptr, &residual, error))
			return false;
		if (memcmp(residual.data(), word.residual.data(), residual.size() * sizeof(float)))
		{
			error = "word " + std::to_string(run.position - 1) + " did not come out as in the tape";
			return false;
		}
	}
	return true;
}

inline const StepTrace::Mark* FindMark(const StepTrace& step, const std::string& name, int layer)
{
	for (const StepTrace::Mark& mark : step.marks)
		if (mark.layer == layer && name == mark.name)
			return &mark;
	return nullptr;
}

// Where two runs of the same place part.
struct Parting
{
	bool found = false;
	int layer = -1;
	std::string place;
};

inline Parting FindParting(const StepTrace& a, const StepTrace& b)
{
	int layer = -1; // Some marks have no layer: they belong to the last one named.
	for (size_t i = 0; i < a.marks.size() && i < b.marks.size(); i++)
	{
		const StepTrace::Mark &x = a.marks[i], &y = b.marks[i];
		if (x.layer >= 0)
			layer = x.layer;
		if (x.count != y.count || memcmp(a.values.data() + x.start, b.values.data() + y.start, x.count * sizeof(float)))
			return { true, layer, x.name };
	}
	return { a.marks.size() != b.marks.size(), layer, a.marks.size() != b.marks.size() ? "marks" : "" };
}

// Relative distance of the state after each layer.
inline std::vector<double> GetLayerGaps(const StepTrace& a, const StepTrace& b, uint32_t layers)
{
	std::vector<double> gaps(layers, 0.0);
	for (uint32_t i = 0; i < layers; i++)
	{
		const StepTrace::Mark *x = FindMark(a, "res_layer", (int)i), *y = FindMark(b, "res_layer", (int)i);
		if (!x || !y)
			continue;
		double gap = 0, size = 0;
		for (size_t k = 0; k < x->count; k++)
		{
			double u = a.values[x->start + k], v = b.values[y->start + k];
			gap += (u - v) * (u - v);
			size += u * u;
		}
		gaps[i] = std::sqrt(gap / std::max(size, 1e-30));
	}
	return gaps;
}

// Kullback-Leibler from the first to the second, in nats.
inline double GetDivergence(const std::vector<float>& a, const std::vector<float>& b)
{
	auto getLog = [](const std::vector<float>& x)
	{
		double best = *std::max_element(x.begin(), x.end()), sum = 0;
		for (float value : x)
			sum += std::exp(value - best);
		return best + std::log(sum);
	};
	double totalA = getLog(a), totalB = getLog(b), sum = 0;
	for (size_t i = 0; i < a.size(); i++)
		sum += std::exp(a[i] - totalA) * ((a[i] - totalA) - (b[i] - totalB));
	return std::max(sum, 0.0);
}
