// Several answers to the same start, one at a time and all in the same pass. One JSON object per line. CPU and disk.
//
// dq_branches MODEL.gguf TOKENS.txt FOLDER [--branches N] [--generate N] [--turns N] [--control]
//   The start is read once and kept in FOLDER; every branch takes it by address (Reading.h). Branch b begins with the
//   b-th most likely word and goes on with the most likely ones. Each turn runs both ways; the scores of every word and
//   the states at the end are compared bit by bit.

#include "../src/Branches.h"
#include "../src/Lines.h"
#include "../src/Predict.h"

struct Answers
{
	std::vector<std::vector<int32_t>> tokens; // [branch][words]
	std::vector<std::vector<uint64_t>> marks; // Of the scores behind each word.
	std::vector<uint64_t> ends;               // Of the states.
	double seconds = 0;
	uint64_t disk = 0;
	uint32_t experts = 0;
};

static uint64_t HashState(const RunState& run)
{
	uint64_t hash = run.position;
	auto add = [&](const std::vector<float>& list) { hash = hash * 31 + HashScores(list.data(), list.size()); };
	add(run.pleHistory);
	for (size_t i = 0; i < run.linear.size(); i++)
	{
		add(run.linear[i].conv);
		add(run.linear[i].memory);
		add(run.attention[i].keys);
		add(run.attention[i].values);
		add(run.attention[i].indexKeys);
		add(run.attention[i].blockKeys);
	}
	return hash;
}

int main(int argc, char** argv)
{
	if (argc < 4)
		return PrintError("usage: dq_branches MODEL.gguf TOKENS.txt FOLDER [options]");
	uint32_t many = 2, generate = 24, turns = 3;
	bool control = false, anyShape = false;
	for (int i = 4; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--control")
			control = true;
		else if (name == "--any-shape")
			anyShape = true;
		else if (i + 1 >= argc)
			return PrintError("option without a value: " + name);
		else if (name == "--branches")
			many = (uint32_t)atoi(argv[++i]);
		else if (name == "--generate")
			generate = (uint32_t)atoi(argv[++i]);
		else if (name == "--turns")
			turns = (uint32_t)atoi(argv[++i]);
		else
			return PrintError("unknown option " + name);
	}
	if (many < 2 || many > 64 || generate < 1 || turns < 1)
		return PrintError("bad option value");
	std::string error;
	std::vector<int32_t> prompt;
	Model model;
	if (!ReadTokens(argv[2], prompt, error) || !OpenModel(argv[1], anyShape, model, error))
		return PrintError(error);
	const ModelConfig& c = model.config;
	uint32_t most = (uint32_t)prompt.size() + generate + 2;

	ReadingStore store;
	store.folder = argv[3];
	store.key = MakeReadingKey(model, STORAGE_DECODE, "", "");
	RunState first;
	StartRun(first, model, STORAGE_DECODE, most);
	PredictOptions options;
	options.generate = 1;
	options.readings = &store;
	PredictResult start;
	if (!RunPredict(first, prompt, options, nullptr, start, error))
		return PrintError(error);
	std::vector<int32_t> order(c.vocab);
	for (uint32_t i = 0; i < c.vocab; i++)
		order[i] = (int32_t)i;
	std::partial_sort(order.begin(), order.begin() + many, order.end(), [&](int32_t a, int32_t b) { return start.promptScores[a] > start.promptScores[b] || (start.promptScores[a] == start.promptScores[b] && a < b); });

	uint32_t reused = 0;
	double loading = 0;
	auto open = [&](std::vector<RunState>& runs)
	{
		runs = std::vector<RunState>(many);
		BlockWork work;
		for (RunState& run : runs)
		{
			std::vector<float> hidden;
			StartRun(run, model, STORAGE_DECODE, most);
			double begin = GetSeconds();
			reused = LoadReading(store, run, nullptr, prompt, hidden);
			loading = GetSeconds() - begin;
			if (!RunBlock(run, work, prompt.data() + reused, (uint32_t)prompt.size() - reused, (uint32_t)prompt.size() - reused, nullptr, nullptr, nullptr, error))
				return false;
		}
		return true;
	};
	std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
	auto answer = [&](bool together, Answers& out)
	{
		std::vector<RunState> runs;
		if (!open(runs))
			return false;
		out.tokens.assign(many, {});
		out.marks.assign(many, {});
		BlockWork work;
		work.asked = &asked;
		std::vector<float> scores;
		double begin = GetSeconds();
		uint64_t disk = GetDiskBytes();
		auto take = [&](uint32_t b, const float* list)
		{
			out.marks[b].push_back(HashScores(list, c.vocab));
			out.tokens[b].push_back(FindBest(list, c.vocab));
		};
		for (uint32_t b = 0; b < many; b++)
			out.tokens[b].push_back(order[b]);
		if (together)
			for (uint32_t i = 0; i < generate; i++)
			{
				std::vector<Branch> list;
				for (uint32_t b = 0; b < many; b++)
					list.push_back({ &runs[b], &out.tokens[b].back(), 1 });
				if (!RunBranches(list, work, scores, error))
					return false;
				if (control && i == 0) // Before the first word they are the same.
					std::swap(runs[0].linear, runs[1].linear);
				for (uint32_t b = 0; b < many; b++)
					take(b, scores.data() + (size_t)b * c.vocab);
			}
		else
			for (uint32_t b = 0; b < many; b++)
				for (uint32_t i = 0; i < generate; i++)
				{
					int32_t token = out.tokens[b].back();
					if (!RunBlock(runs[b], work, &token, 1, 0, &scores, nullptr, nullptr, error))
						return false;
					take(b, scores.data());
				}
		out.seconds = GetSeconds() - begin;
		out.disk = GetDiskBytes() - disk;
		out.experts = work.expertsRead;
		out.ends.clear();
		for (const RunState& run : runs)
			out.ends.push_back(HashState(run));
		return true;
	};
	uint64_t wrong = 0, compared = 0;
	for (uint32_t turn = 0; turn < turns; turn++)
	{
		Answers alone, together;
		// The order changes each turn, so that neither always finds the weights already in memory.
		for (int way = 0; way < 2; way++)
			if (!((way == 0) == (turn % 2 == 0) ? answer(false, alone) : answer(true, together)))
				return PrintError(error);
		uint64_t before = wrong;
		for (uint32_t b = 0; b < many; b++)
		{
			for (uint32_t i = 0; i < generate; i++, compared++)
				wrong += alone.marks[b][i] != together.marks[b][i] || alone.tokens[b][i + 1] != together.tokens[b][i + 1];
			wrong += alone.ends[b] != together.ends[b];
		}
		uint32_t words = many * generate;
		PrintLine("{\"event\":\"turn\",\"branches\":" + std::to_string(many) + ",\"words\":" + std::to_string(words) + ",\"alone_ms\":" + WriteReal(alone.seconds * 1e3 / words, 4) + ",\"together_ms\":" + WriteReal(together.seconds * 1e3 / words, 4) + ",\"gain\":" + WriteReal(alone.seconds / together.seconds, 4) + ",\"pass_ms\":" + WriteReal(together.seconds * 1e3 / generate, 4) + ",\"alone_disk\":" + std::to_string(alone.disk) + ",\"together_disk\":" + std::to_string(together.disk) + ",\"experts_pass\":" + std::to_string(together.experts / generate) + ",\"different\":" + std::to_string(wrong - before) + "}");
		if (turn == 0)
			for (uint32_t b = 0; b < many; b++)
			{
				std::string ids;
				for (int32_t token : alone.tokens[b])
					ids += (ids.empty() ? "" : ",") + std::to_string(token);
				PrintLine("{\"event\":\"branch\",\"tokens\":[" + ids + "]}");
			}
	}
	PrintLine("{\"event\":\"end\",\"prompt_tokens\":" + std::to_string(prompt.size()) + ",\"by_address\":" + std::to_string(reused) + ",\"load_seconds\":" + WriteReal(loading, 4) + ",\"prompt_seconds\":" + WriteReal(start.promptSeconds, 4) + ",\"words_compared\":" + std::to_string(compared) + ",\"different\":" + std::to_string(wrong) + "}");
	return control ? wrong == 0 : wrong != 0;
}
