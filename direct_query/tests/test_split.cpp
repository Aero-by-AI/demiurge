// Split.h against the model as it is, on a tiny model.
//
// test_split MODEL TOKENS.txt float32|decode FOLDER [--control]
//   every expert joined x the bytes of the file; then the scores of a text, in one block and word by word,
//   with the experts whole x cut, bit by bit; with all the layers cut, with some of them, and with the
//   answer going through ExpertCache, as in the chat: read by its readers, and kept from the question
//   --control: one byte of each rest changes after the file was opened, and the scores must show it

#include <cstdio>
#include <fstream>

#include "Compare.h"
#include "../src/Block.h"

static bool RunText(const Model& model, Storage storage, const std::vector<int32_t>& tokens, int cut, std::vector<float>& scores, std::string& error)
{
	RunState run;
	StartRun(run, model, storage, (uint32_t)tokens.size() + 1);
	BlockWork work;
	ExpertStream stream;
	if (cut)
		work.stream = &stream;
	uint32_t half = (uint32_t)tokens.size() / 2;
	bool good = true;
	for (uint32_t at = 0; good && at < tokens.size();)
	{
		uint32_t count = at == 0 ? half : 1;
		if (cut == 2 && at) // The chat drops the stream after the question.
			work.stream = nullptr;
		std::vector<float> part;
		good = RunBlock(run, work, tokens.data() + at, count, 0, &part, nullptr, nullptr, error);
		scores.insert(scores.end(), part.begin(), part.end());
		at += count;
	}
	CloseStream(stream);
	return good;
}

int main(int argc, char** argv)
{
	if (argc < 5)
		return 2;
	bool control = argc > 5;
	std::vector<int32_t> tokens;
	std::ifstream list(argv[2]);
	for (int32_t token; list >> token;)
		tokens.push_back(token);
	Storage storage = std::string(argv[3]) == "decode" ? STORAGE_DECODE : STORAGE_FLOAT32;
	std::string error, name = std::string(argv[4]) + "/split";
	Model model;
	if (!OpenModel(argv[1], true, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	if (ListSplitViews(model).empty())
		return printf("SPLIT\t%s\tno Q8_0 experts, nothing to cut\n", argv[1]), 0;
	std::vector<float> whole;
	if (!WriteSplit(model, name, error) || !RunText(model, storage, tokens, 0, whole, error))
		return printf("write or run: %s\n", error.c_str()), 2;
	g_streamFrom = 1;
	uint64_t all = 0, wrong = 0, joined = 0, different = 0, pieces = 0;
	for (int kind = 0; kind < 4; kind++) // All the layers, about half of them, all with the cache, all with the cache and what the question read.
	{
		if (!OpenSplit(model, name, kind == 1 ? all / 2 + 1 : 0, error))
			return printf("open split: %s\n", error.c_str()), 2;
		SplitStore& s = GetSplit();
		if (kind == 0)
			all = s.held;
		else if (kind == 1 && s.held >= all)
			return printf("the limit of memory was not obeyed\n"), 1;
		for (const WeightView* w : ListSplitViews(model))
			for (uint32_t e = 0; e < w->experts && s.tensors.count(w->data); e++, joined++)
			{
				std::vector<uint8_t> bytes(w->rows * w->rowBytes);
				wrong += !ReadSplit(*w, e, bytes.data()) || memcmp(bytes.data(), GetWeightRow(*w, e, 0), bytes.size()) != 0;
			}
		if (control)
		{
			FILE* file = fopen((name + ".rest").c_str(), "r+b");
			for (auto& [data, t] : s.tensors)
				for (uint64_t e = 0; e < t.experts; e++)
				{
					fseek(file, (long)(t.rest + e * t.restBytes), SEEK_SET);
					int old = fgetc(file);
					fseek(file, -1, SEEK_CUR);
					fputc(old ^ 0x77, file);
				}
			fclose(file);
		}
		if (kind == 2 && !OpenExpertCache(model, 64 << 20, 2))
			return printf("the cache did not open\n"), 1;
		ExpertCache& cache = GetExpertCache();
		cache.keep = kind == 3;
		if (kind == 3) // Empty again, as when it opened.
		{
			std::unique_lock<std::mutex> hold(cache.lock);
			cache.idle.wait(hold, [&] { return cache.busy == 0 && cache.tasks.empty(); });
			std::fill(cache.place.begin(), cache.place.end(), -1);
			for (CachedExpert& entry : cache.entries)
				entry = CachedExpert{};
		}
		s.pieces = 0;
		std::vector<float> cut;
		if (!RunText(model, storage, tokens, kind >= 2 ? 2 : 1, cut, error))
			return printf("run: %s\n", error.c_str()), 2;
		CompareCount count;
		CompareFloats(count, kind == 0 ? "all layers" : kind == 1 ? "some layers" : kind == 2 ? "cache" : "cache with the question", whole.data(), whole.size(), cut.data(), cut.size());
		different += count.different;
		pieces += s.pieces;
		if ((kind == 2 && cache.misses == 0) || (kind == 3 && cache.kept == 0))
			return printf("the answer did not go through the cache\n"), 1;
		if (s.failed)
			return printf("the disk failed\n"), 1;
		if (control)
			break;
	}
	CloseSplit();
	for (long place : { 7l, 16l }) // Another version, another model: refused, though every weight is right.
	{
		FILE* file = fopen((name + ".base").c_str(), "r+b");
		fseek(file, place, SEEK_SET);
		int old = fgetc(file);
		for (int way = 0; way < 2; way++)
		{
			fseek(file, place, SEEK_SET);
			fputc(way ? old : old ^ 1, file);
			fflush(file);
			std::string why;
			if (!way && (OpenSplit(model, name, 0, why) || why.find("again") == std::string::npos))
				return printf("the cut of another %s was taken\n", place == 7 ? "version" : "model"), 1;
		}
		fclose(file);
	}
	printf("SPLIT%s\t%s\t%s\texperts joined %llu, WRONG %llu\tscores %llu, DIFFERENT %llu\tpieces read in the run %llu\n", control ? " control" : "", argv[1], argv[3],
		(unsigned long long)joined, (unsigned long long)wrong, (unsigned long long)whole.size(), (unsigned long long)different, (unsigned long long)pieces);
	if (wrong || !pieces)
		return 1;
	return control ? different == 0 : different != 0;
}
