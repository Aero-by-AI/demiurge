#pragma once
// Reads a text many words at a time and leaves the record of each one as StepToken
// would, bit by bit: each matrix is read once for all the words of the block.
//
// Needs the Block.h that has BlockRecord.

#include "../../direct_query/src/Block.h"
#include "PathTrace.h"

struct RecordedText
{
	std::vector<int32_t> tokens;
	std::vector<WordRecord> words;
	std::vector<float> logits, residual; // After the last word.
	RunState run;                        // After the last word.
	RunState before;                     // Before the last word, for what is tried on it. Only with keepBefore.
	double seconds = 0;
};

// Bytes the records hold.
inline uint64_t GetRecordBytes(const std::vector<WordRecord>& words)
{
	uint64_t values = 0;
	for (const WordRecord& word : words)
	{
		values += word.entry.size() + word.step.values.size();
		for (const MemoryProbe::Layer& layer : word.probe.layers)
			values += layer.decay.size() + layer.rate.size() + layer.queries.size() + layer.keys.size() + layer.values.size() + layer.read.size() + layer.output.size() + layer.visible.size() + layer.weights.size();
	}
	return values * sizeof(float);
}

// Runs tokens[from, to) on `run`. words: null, or one record per token of the whole text.
inline bool ReadBlocks(RunState& run, const std::vector<int32_t>& tokens, size_t from, size_t to, uint32_t blockSize, std::vector<WordRecord>* words, std::vector<float>* logits, std::vector<float>* residual, std::string& error)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
	BlockWork work;
	ExpertStream stream;
	work.asked = &asked;
	work.stream = &stream;
	FetchCommon(model, to - from >= g_streamFrom ? 0 : -1);
	bool ok = true;
	for (size_t at = from; ok && at < to; at += blockSize)
	{
		uint32_t count = (uint32_t)std::min<size_t>(blockSize, to - at);
		bool last = at + count == to;
		BlockRecord record;
		if (words)
		{
			for (uint32_t t = 0; t < count; t++)
			{
				WordRecord& word = (*words)[at + t];
				word.step = StepTrace{};
				word.probe.layers.assign(c.layers, MemoryProbe::Layer{});
				record.steps.push_back(&word.step);
				record.probes.push_back(&word.probe);
			}
			work.record = &record;
		}
		std::vector<float> wide;
		ok = RunBlock(run, work, tokens.data() + at, count, last && logits ? count - 1 : count, last ? logits : nullptr, last && residual ? &wide : nullptr, nullptr, error);
		if (ok && last && residual)
			residual->assign(wide.end() - GetWideDim(c), wide.end());
	}
	work.stream = nullptr;
	CloseStream(stream);
	return ok;
}

// The whole text. The last word goes alone, so that the state before it can be kept.
inline bool ReadRecorded(RecordedText& text, const Model& model, Storage storage, const std::vector<int32_t>& tokens, uint32_t blockSize, bool keepBefore, std::string& error)
{
	auto start = std::chrono::steady_clock::now();
	text.tokens = tokens;
	text.words.assign(tokens.size(), WordRecord{});
	text.logits.clear();
	StartRun(text.run, model, storage, (uint32_t)tokens.size());
	size_t last = tokens.size() - 1;
	if (last > 0 && !ReadBlocks(text.run, tokens, 0, last, blockSize, &text.words, nullptr, nullptr, error))
		return false;
	if (keepBefore)
		text.before = text.run;
	if (!ReadBlocks(text.run, tokens, last, last + 1, 1, &text.words, &text.logits, &text.residual, error))
		return false;
	for (size_t t = 0; t < tokens.size(); t++)
		IndexWord(text.words[t], model, tokens[t]);
	text.run.trace = &text.words.back().step;
	text.run.probe = &text.words.back().probe;
	text.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	return true;
}
