// A long text read as today and with the memories in chunks at the same time (MemoryChunks.h). One JSON object per line.
//
// dq_chunks MODEL.gguf TOKENS.txt [--last N] [--generate N] KIND...
//   KIND: today | compose:CHUNKS | warm:CHUNKS:TOKENS | verify:CHUNKS:TOKENS      The first one must be "today".
//   For the last N positions: distance between the chances of the next word (KL, today against it) and whether the most
//   likely word is the same. Then N words are written from each reading.

#include <sstream>

#include "../src/Lines.h"
#include "../src/Predict.h"

int main(int argc, char** argv)
{
	std::vector<std::string> kinds;
	uint32_t last = 64, generate = 16;
	bool anyShape = false;
	for (int i = 3; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--any-shape")
			anyShape = true;
		else if (name == "--last" && i + 1 < argc)
			last = (uint32_t)atoi(argv[++i]);
		else if (name == "--generate" && i + 1 < argc)
			generate = (uint32_t)atoi(argv[++i]);
		else
			kinds.push_back(name);
	}
	if (argc < 4 || kinds.empty() || kinds[0] != "today")
		return PrintError("usage: dq_chunks MODEL.gguf TOKENS.txt today KIND...");
	std::string error;
	std::vector<int32_t> prompt;
	Model model;
	if (!ReadTokens(argv[2], prompt, error) || !OpenModel(argv[1], anyShape, model, error))
		return PrintError(error);
	const ModelConfig& c = model.config;
	uint32_t count = (uint32_t)prompt.size();
	last = std::min(last, count);
	std::vector<float> truth;
	std::vector<int32_t> said;
	uint64_t trueState = 0;
	std::vector<std::vector<float>> trueMemories;
	for (const std::string& kind : kinds)
	{
		ChunkPlan plan;
		std::stringstream text(kind);
		std::string mode, part;
		std::getline(text, mode, ':');
		plan.chunks = std::getline(text, part, ':') ? (uint32_t)atoi(part.c_str()) : 1;
		plan.warm = std::getline(text, part, ':') ? (uint32_t)atoi(part.c_str()) : 0;
		plan.mode = mode == "compose" ? CHUNKS_COMPOSE : mode == "warm" ? CHUNKS_WARM : mode == "nudge" ? CHUNKS_NUDGE : CHUNKS_VERIFY;
		if (mode != "today" && mode != "cut" && ((mode != "compose" && mode != "warm" && mode != "verify" && mode != "nudge") || plan.chunks < 2))
			return PrintError("unknown kind " + kind);
		RunState run;
		StartRun(run, model, STORAGE_DECODE, count + generate + 1);
		std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
		ExpertStream stream;
		BlockWork work;
		work.stream = &stream;
		work.asked = &asked;
		work.chunks = mode == "today" || mode == "cut" ? nullptr : &plan;
		uint32_t skip = mode == "cut" ? count - std::min(count, std::max(plan.chunks, last)) : 0; // cut:TOKENS reads only the end of the text.
		std::vector<float> scores;
		double begin = GetSeconds();
		uint64_t disk = GetDiskBytes();
		if (!RunBlock(run, work, prompt.data() + skip, count - skip, count - skip - last, &scores, nullptr, nullptr, error))
			return PrintError(error);
		double seconds = GetSeconds() - begin;
		disk = GetDiskBytes() - disk;
		CloseStream(stream);
		work.stream = nullptr;
		work.chunks = nullptr;
		uint64_t state = 0;
		std::vector<std::vector<float>> memories;
		for (const LinearState& linear : run.linear)
		{
			state = state * 31 + HashScores(linear.memory.data(), linear.memory.size());
			memories.push_back(linear.memory);
		}
		double memory = work.parts[PART_MEMORY], wait = work.parts[PART_DISK];
		std::vector<int32_t> words = { FindBest(scores.data() + (size_t)(last - 1) * c.vocab, c.vocab) };
		std::vector<float> next;
		while (words.size() < generate)
		{
			int32_t token = words.back();
			if (!RunBlock(run, work, &token, 1, 0, &next, nullptr, nullptr, error))
				return PrintError(error);
			words.push_back(FindBest(next.data(), c.vocab));
		}
		std::string line = "{\"event\":\"reading\",\"kind\":\"" + kind + "\",\"tokens\":" + std::to_string(count) + ",\"seconds\":" + WriteReal(seconds, 5) + ",\"memory_seconds\":" + WriteReal(memory, 4) + ",\"disk_wait\":" + WriteReal(wait, 4) + ",\"disk\":" + std::to_string(disk);
		if (truth.empty())
		{
			truth = scores;
			said = words;
			trueState = state;
			trueMemories = memories;
		}
		std::string gaps; // Of the memory at the end of the text, layer by layer: |other - today| / |today|.
		for (size_t i = 0; i < run.linear.size(); i++)
		{
			double gap = 0, all = 0;
			for (size_t j = 0; j < trueMemories[i].size(); j++)
			{
				double a = trueMemories[i][j], b = memories[i][j];
				gap += (a - b) * (a - b);
				all += a * a;
			}
			if (all > 0)
				gaps += (gaps.empty() ? "" : ",") + std::string("[") + std::to_string(i) + "," + WriteReal(std::sqrt(gap / all), 3) + "]";
		}
		double worst = 0, mean = 0;
		uint32_t otherWord = 0, bits = 0, same = 0;
		for (uint32_t t = 0; t < last; t++)
		{
			const float *a = truth.data() + (size_t)t * c.vocab, *b = scores.data() + (size_t)t * c.vocab;
			double topA = a[FindBest(a, c.vocab)], topB = b[FindBest(b, c.vocab)], sumA = 0, sumB = 0, kl = 0;
			for (uint32_t i = 0; i < c.vocab; i++)
			{
				sumA += std::exp(a[i] - topA);
				sumB += std::exp(b[i] - topB);
			}
			for (uint32_t i = 0; i < c.vocab; i++)
				kl += std::exp(a[i] - topA) / sumA * ((a[i] - topA - std::log(sumA)) - (b[i] - topB - std::log(sumB)));
			worst = std::max(worst, kl);
			mean += kl / last;
			otherWord += FindBest(a, c.vocab) != FindBest(b, c.vocab);
			bits += HashScores(a, c.vocab) != HashScores(b, c.vocab);
		}
		while (same < generate && said[same] == words[same])
			same++;
		line += ",\"kl_mean\":" + WriteReal(mean, 3) + ",\"kl_most\":" + WriteReal(worst, 3) + ",\"other_word\":" + std::to_string(otherWord) + ",\"positions\":" + std::to_string(last) + ",\"other_bits\":" + std::to_string(bits) + ",\"same_state\":" + (state == trueState ? "true" : "false") + ",\"same_words\":" + std::to_string(same) + ",\"words\":" + std::to_string(generate) + ",\"redone\":" + WriteReal(plan.tokens ? (double)plan.redone / plan.tokens : 0, 4);
		PrintLine(line + ",\"memory_gaps\":[" + gaps + "]}");
	}
	return 0;
}
