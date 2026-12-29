// Written answers when only some attention heads see the old part of a talk (PLANO-MEMORIA-DAS-CABECAS.md, step 0b).
//
// dq_heads_answer MODEL.gguf OUT.jsonl [--generate N] [--stop ID]... [--memory right|empty|both] [--check] [--group NAME=LAYER.HEAD,...]... -- TALK.txt...
//   TALK: line 1, the tokens of the old part; line 2, the tokens of the new question. Other lines are not read.
//   The old part is read once, by everything. Then each case answers from there, always taking the best token:
//     all          every head sees the old part
//     none         no head sees it
//     group NAME   only the heads of the list see it
//   The question and the answer are seen by every head. Positions go on from the old part.
//   --memory right: the linear memories come from the old part. empty: they start at zero, and so do the n-gram window and its history.
//   --check: `all` and `none` run once more by the path of the groups; every score must have the same bits.

#include <cstring>
#include <fstream>
#include <sstream>

#include "../src/Lines.h"
#include "../src/Predict.h"

struct AnswerTalk
{
	std::string name;
	std::vector<int32_t> old, question;
};

struct AnswerCase
{
	std::string name;
	bool sees = false;                       // Without a list: what every head does.
	std::vector<std::vector<uint8_t>> heads; // [layers][heads], the ones that see the old part.
};

struct Answer
{
	std::vector<int32_t> tokens;
	std::vector<uint64_t> marks; // HashScores behind each token.
	double readSeconds = 0, seconds = 0;
};

static bool ReadAnswerTalk(const std::string& path, AnswerTalk& talk)
{
	std::ifstream in(path);
	std::string line;
	for (std::vector<int32_t>* part : { &talk.old, &talk.question })
	{
		if (!std::getline(in, line))
			return false;
		std::istringstream row(line);
		for (int32_t value; row >> value;)
			part->push_back(value);
	}
	talk.name = path.substr(path.find_last_of("/\\") + 1);
	return !talk.old.empty() && !talk.question.empty();
}

// Runs tokens in blocks; the scores of the last one go to `scores`, if it is not null.
static bool ReadPart(RunState& run, BlockWork& work, const std::vector<int32_t>& tokens, std::vector<float>* scores, std::string& error)
{
	ExpertStream stream;
	work.stream = &stream;
	bool good = true;
	for (uint32_t at = 0, count = (uint32_t)tokens.size(); good && at < count; at += PROMPT_MOST)
	{
		uint32_t size = std::min<uint32_t>(PROMPT_MOST, count - at);
		bool last = scores && at + size == count;
		good = RunBlock(run, work, tokens.data() + at, size, last ? size - 1 : size, last ? scores : nullptr, nullptr, nullptr, error);
	}
	work.stream = nullptr;
	CloseStream(stream);
	return good;
}

// The attention of a layer once more, now without the old part. The heads that see it keep the row they had.
static void HideOldPart(RunState& run, BlockWork& work, uint32_t layerIndex, uint32_t old, const std::vector<uint8_t>& sees)
{
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers[layerIndex];
	AttentionState& state = run.attention[layerIndex];
	std::vector<float> rows = work.read.x;
	state.seenFrom = old;
	RunAttentionBlock(run, work, layer, state, run.position); // Leaves the same keys and values again, in the same place.
	state.seenFrom = 0;
	for (uint32_t t = 0; t < work.count; t++)
		for (uint32_t h = 0; h < c.heads; h++)
			if (sees[h])
				std::copy_n(rows.data() + (size_t)t * work.read.cols + (size_t)h * c.headDim, c.headDim, GetInput(work.read, t) + (size_t)h * c.headDim);
	PrepareInputs(work.read, UsesDigits(work, layer.attnOut));
	work.products.clear();
	AddProduct(work.products, layer.attnOut, 0, work.read, work.block.data());
	RunProducts(work.storage, work.products);
}

static bool WriteAnswer(RunState run, const AnswerTalk& talk, const AnswerCase& one, uint32_t generate, const std::vector<int32_t>& stops, Answer& answer, std::string& error)
{
	const ModelConfig& c = run.model->config;
	uint32_t old = (uint32_t)talk.old.size();
	BlockWork work;
	if (one.heads.empty())
		for (AttentionState& state : run.attention)
			state.seenFrom = one.sees ? 0 : old;
	else
		work.blockDone = [&](uint32_t i)
		{
			if (!run.model->layers[i].linear)
				HideOldPart(run, work, i, old, one.heads[i]);
		};
	std::vector<float> scores;
	double begin = GetSeconds();
	if (!ReadPart(run, work, talk.question, &scores, error))
		return false;
	answer.readSeconds = GetSeconds() - begin;
	begin = GetSeconds();
	while (true)
	{
		int32_t next = FindBest(scores.data(), c.vocab);
		answer.tokens.push_back(next);
		answer.marks.push_back(HashScores(scores.data(), c.vocab));
		if (answer.tokens.size() >= generate || std::find(stops.begin(), stops.end(), next) != stops.end())
			break;
		if (!RunBlock(run, work, &next, 1, 0, &scores, nullptr, nullptr, error))
			return false;
	}
	answer.seconds = GetSeconds() - begin;
	return true;
}

int main(int argc, char** argv)
{
	uint32_t generate = 200;
	std::vector<int32_t> stops;
	std::string memory = "both", error;
	bool check = false, bad = argc < 5;
	std::vector<std::pair<std::string, std::string>> groups;
	std::vector<AnswerTalk> talks;
	int at = 3;
	for (; at < argc && std::string(argv[at]) != "--"; at++)
	{
		std::string text = argv[at];
		if (text == "--check")
			check = true;
		else if (at + 1 >= argc)
			bad = true;
		else if (text == "--generate")
			generate = (uint32_t)std::max(1, atoi(argv[++at]));
		else if (text == "--stop")
			stops.push_back(atoi(argv[++at]));
		else if (text == "--memory")
			memory = argv[++at];
		else if (text == "--group" && strchr(argv[at + 1], '='))
		{
			std::string group = argv[++at];
			groups.push_back({ group.substr(0, group.find('=')), group.substr(group.find('=') + 1) });
		}
		else
			bad = true;
	}
	for (at++; at < argc; at++)
	{
		talks.emplace_back();
		if (!ReadAnswerTalk(argv[at], talks.back()))
			return printf("talk: %s\n", argv[at]), 2;
	}
	if (bad || talks.empty() || (memory != "right" && memory != "empty" && memory != "both"))
		return printf("usage: dq_heads_answer MODEL.gguf OUT.jsonl [--generate N] [--stop ID]... [--memory right|empty|both] [--check] [--group NAME=L.H,L.H]... -- TALK.txt...\n"), 2;
	Model model;
	if (!OpenModel(argv[1], true, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;

	std::vector<AnswerCase> cases(2);
	cases[0].name = "all";
	cases[0].sees = true;
	cases[1].name = "none";
	if (check)
		for (uint8_t sees : { 1, 0 })
		{
			cases.emplace_back();
			cases.back().name = sees ? "all, as a group" : "none, as a group";
			cases.back().heads.assign(c.layers, std::vector<uint8_t>(c.heads, sees));
		}
	for (auto& [name, list] : groups)
	{
		cases.emplace_back();
		cases.back().name = name;
		cases.back().heads.assign(c.layers, std::vector<uint8_t>(c.heads, 0));
		std::istringstream in(list);
		for (std::string one; std::getline(in, one, ',');)
		{
			uint32_t layer = 0, head = 0;
			if (sscanf(one.c_str(), "%u.%u", &layer, &head) != 2 || layer >= c.layers || model.layers[layer].linear || head >= c.heads)
				return printf("group: %s\n", one.c_str()), 2;
			cases.back().heads[layer][head] = 1;
		}
	}

	FILE* out = fopen(argv[2], "w");
	if (!out)
		return printf("cannot write %s\n", argv[2]), 2;
	FetchCommon(model, -1);
	uint32_t wrong = 0;
	for (const AnswerTalk& talk : talks)
	{
		RunState read, blank;
		uint32_t most = (uint32_t)(talk.old.size() + talk.question.size()) + generate + 1;
		StartRun(read, model, STORAGE_DECODE, most);
		StartRun(blank, model, STORAGE_DECODE, most);
		BlockWork work;
		double begin = GetSeconds();
		if (!ReadPart(read, work, talk.old, nullptr, error))
			return printf("read: %s\n", error.c_str()), 1;
		printf("%s: %zu old tokens in %.1f s\n", talk.name.c_str(), talk.old.size(), GetSeconds() - begin);
		fflush(stdout);
		std::vector<int32_t> full; // The answer that saw everything.
		for (const char* kind : { "right", "empty" })
		{
			bool empty = std::string(kind) == "empty";
			if (empty)
			{
				read.linear = blank.linear;
				read.ngram = blank.ngram;
				read.pleHistory = blank.pleHistory;
				read.pleNext = blank.pleNext;
			}
			std::vector<Answer> answers;
			for (const AnswerCase& one : cases)
			{
				bool needed = !empty && &one == &cases[0]; // What the others are compared with.
				if (memory != "both" && memory != kind && !needed)
					continue;
				answers.emplace_back();
				Answer& answer = answers.back();
				if (!WriteAnswer(read, talk, one, generate, stops, answer, error))
					return printf("run: %s\n", error.c_str()), 1;
				if (needed)
					full = answer.tokens;
				size_t same = 0;
				while (same < full.size() && same < answer.tokens.size() && full[same] == answer.tokens[same])
					same++;
				if (check && (answers.size() == 3 || answers.size() == 4))
					wrong += answer.marks != answers[answers.size() - 3].marks || answer.tokens != answers[answers.size() - 3].tokens;
				fprintf(out, "{\"talk\":\"%s\",\"case\":\"%s\",\"memory\":\"%s\",\"old\":%zu,\"question\":%zu,\"same_start\":%zu,\"read_seconds\":%.3f,\"seconds\":%.3f,\"tokens\":[", talk.name.c_str(), one.name.c_str(), kind, talk.old.size(), talk.question.size(), same, answer.readSeconds, answer.seconds);
				for (size_t i = 0; i < answer.tokens.size(); i++)
					fprintf(out, i ? ",%d" : "%d", answer.tokens[i]);
				fprintf(out, "]}\n");
				fflush(out);
				printf("  %s, memory %s: %zu tokens in %.1f s\n", one.name.c_str(), kind, answer.tokens.size(), answer.readSeconds + answer.seconds);
				fflush(stdout);
			}
		}
	}
	fclose(out);
	if (check)
		printf("all and none by the path of the groups, with other bits: %u\n", wrong);
	return wrong ? 1 : 0;
}
