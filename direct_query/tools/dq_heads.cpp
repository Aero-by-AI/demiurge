// Which attention heads carry the part of a talk that the window no longer sees (PLANO-INCLINAR.md, the variant with the heads).
//
// dq_heads MODEL.gguf OUT.jsonl [--groups-only] [--whole] [--group NAME=LAYER.HEAD,LAYER.HEAD,...]... -- TALK.txt...
//   Nothing leans. The window sees the end of the talk without its old part; the old part is given back to some heads only:
//     layer L      all the heads of layer L          without L    the teacher, with layer L reading as the window
//     head L.H     one head                          others L.H   the other heads of layer L
//     group NAME   the heads of the list             nudge L.S    none: the last bit of what layer L gives is moved (the noise)
//     all, none    every head and no head, by the same path: must have the bits of the teacher and of the window.
//   Same input, twice: the layer reads once with the old part and once without; each head takes its row from one or the other.
//   --groups-only: no layer, without, head or others. --whole: does not start at the layer that changes (a check: same bits).

#define main RunFirstLean
#include "dq_lean.cpp"
#undef main
#include "../src/Together.h"

struct HeadTrack
{
	std::string what, place;
	uint32_t talk = 0;
	bool teacher = false;                  // What the heads that are not in the list read.
	std::vector<std::vector<uint8_t>> takes; // [layers][heads], the ones that read the other way. Empty: none.
	uint32_t first = 0;                    // Before this layer it is the window, or the teacher.
	int nudge = -1;
	uint32_t seed = 0;
	std::vector<float> residual;
	double push = 0;
};

static void NudgeBits(std::vector<float>& values, uint32_t seed)
{
	for (size_t v = 0; v < values.size(); v++)
		values[v] = std::nextafter(values[v], ((uint32_t)v * 2654435761u ^ seed * 40503u) & 4096 ? 1e30f : -1e30f);
}

int main(int argc, char** argv)
{
	bool groupsOnly = false, whole = false, bad = argc < 5;
	std::vector<std::pair<std::string, std::string>> groups;
	std::vector<Talk> talks;
	int at = 3;
	for (; at < argc && std::string(argv[at]) != "--"; at++)
	{
		std::string text = argv[at];
		if (text == "--groups-only")
			groupsOnly = true;
		else if (text == "--whole")
			whole = true;
		else if (text == "--group" && at + 1 < argc && strchr(argv[at + 1], '='))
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
		if (!ReadTalk(argv[at], talks.back()))
			return printf("talk: %s\n", argv[at]), 2;
	}
	if (bad || talks.empty())
		return printf("usage: dq_heads MODEL.gguf OUT.jsonl [--groups-only] [--whole] [--group NAME=L.H,L.H]... -- TALK.txt...\n"), 2;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], true, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;
	double begin = GetSeconds();
	uint32_t wide = GetWideDim(c), count = (uint32_t)talks.size();
	std::vector<uint32_t> readers;
	for (uint32_t i = 0; i < c.layers; i++)
		if (!model.layers[i].linear)
			readers.push_back(i);

	std::vector<HeadTrack> tracks;
	auto add = [&](const std::string& what, const std::string& place, uint32_t talk, bool teacher, uint32_t first) -> HeadTrack&
	{
		tracks.emplace_back();
		HeadTrack& track = tracks.back();
		track.what = what;
		track.place = place;
		track.talk = talk;
		track.teacher = teacher;
		track.first = whole ? 0 : first;
		return track;
	};
	auto take = [&](HeadTrack& track, uint32_t layer, uint32_t head, bool others)
	{
		if (track.takes.empty())
			track.takes.resize(c.layers);
		if (track.takes[layer].empty())
			track.takes[layer].assign(c.heads, 0);
		for (uint32_t h = 0; h < c.heads; h++)
			if (head == c.heads || (h == head) != others)
				track.takes[layer][h] = 1;
	};
	for (uint32_t k = 0; k < count; k++) // The teacher and the window of each talk come first.
	{
		add("teacher", "", k, true, 0);
		add("window", "", k, false, 0);
	}
	for (uint32_t k = 0; k < count; k++)
	{
		HeadTrack& all = add("all", "", k, false, 0);
		for (uint32_t i : readers)
			take(all, i, c.heads, false);
		HeadTrack& none = add("none", "", k, false, 0);
		none.takes.assign(c.layers, std::vector<uint8_t>());
		for (uint32_t i : readers)
			none.takes[i].assign(c.heads, 0);
		for (uint32_t i : readers)
			for (uint32_t s = 1; s <= 3; s++)
			{
				HeadTrack& nudge = add("nudge", std::to_string(i) + "." + std::to_string(s), k, false, i);
				nudge.nudge = (int)i;
				nudge.seed = s;
			}
		for (auto& [name, list] : groups)
		{
			HeadTrack& group = add("group", name, k, false, 0);
			std::istringstream in(list);
			for (std::string one; std::getline(in, one, ',');)
			{
				uint32_t layer = 0, head = 0;
				if (sscanf(one.c_str(), "%u.%u", &layer, &head) != 2 || layer >= c.layers || model.layers[layer].linear || head >= c.heads)
					return printf("group: %s\n", one.c_str()), 2;
				take(group, layer, head, false);
			}
		}
		for (uint32_t i : readers)
		{
			if (groupsOnly)
				break;
			take(add("layer", std::to_string(i), k, false, i), i, c.heads, false);
			take(add("without", std::to_string(i), k, true, i), i, c.heads, false);
			for (uint32_t h = 0; h < c.heads; h++)
			{
				std::string place = std::to_string(i) + "." + std::to_string(h);
				take(add("head", place, k, false, i), i, h, false);
				take(add("others", place, k, false, i), i, h, true);
			}
		}
	}

	// The old and the recent part, as the teacher reads them: where every track starts from.
	RunState blank;
	StartRun(blank, model, STORAGE_DECODE, 1 << 16);
	std::vector<LinearState> zero(c.layers);
	std::swap(zero, blank.linear);
	std::vector<RunState> before(count, blank);
	std::vector<std::vector<int32_t>> head(count);
	std::vector<std::vector<float>> reads(count);
	auto embed = [&](const std::vector<int32_t>& tokens, std::vector<float>& residual)
	{
		residual.resize(tokens.size() * wide);
		for (size_t t = 0; t < tokens.size(); t++)
			for (uint32_t s = 0; s < c.streams; s++)
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, residual.data() + t * wide + (size_t)s * c.hidden);
	};
	for (uint32_t k = 0; k < count; k++)
	{
		head[k] = talks[k].old;
		head[k].insert(head[k].end(), talks[k].recent.begin(), talks[k].recent.end());
		for (const std::vector<int32_t>* part : { &head[k], &talks[k].end })
			for (int32_t token : *part)
				if (token < 0 || (uint32_t)token >= c.vocab)
					return printf("token out of range\n"), 2;
		embed(head[k], reads[k]);
	}
	for (HeadTrack& track : tracks)
		if (track.first == 0)
			embed(talks[track.talk].end, track.residual);
	printf("%zu tracks\n", tracks.size());
	FetchCommon(model, -1);
	BlockWork work, joint;
	RunState run = blank;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		const WeightView* views[3] = { &layer.expertGate, &layer.expertUp, &layer.expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		work.blockDone = nullptr;
		for (uint32_t k = 0; k < count; k++)
		{
			before[k].linear[i] = zero[i];
			before[k].position = 0;
			StartBlockWork(work, before[k], (uint32_t)head[k].size());
			std::swap(work.residual, reads[k]);
			if (!RunLayerBlock(before[k], work, i, head[k].data(), nullptr, error))
				return printf("run: %s\n", error.c_str()), 1;
			std::swap(work.residual, reads[k]);
		}
		for (HeadTrack& track : tracks) // Before the teacher and the window move.
			if (track.first == i && i > 0)
				track.residual = tracks[track.talk * 2 + (track.teacher ? 0 : 1)].residual;
		for (HeadTrack& track : tracks)
		{
			if (track.first > i)
				continue;
			const Talk& talk = talks[track.talk];
			const RunState& from = before[track.talk];
			uint32_t old = (uint32_t)talk.old.size();
			run.position = (uint32_t)head[track.talk].size();
			run.linear[i] = from.linear[i];
			run.attention[i] = from.attention[i];
			run.attention[i].seenFrom = track.teacher ? 0 : old;
			if ((int32_t)i == c.pleLayer)
			{
				run.ngram = from.ngram;
				run.pleHistory = from.pleHistory;
				run.pleNext = from.pleNext;
			}
			StartBlockWork(work, run, (uint32_t)talk.end.size());
			std::swap(work.residual, track.residual);
			work.blockDone = [&](uint32_t)
			{
				if (track.nudge == (int)i)
					NudgeBits(work.block, track.seed);
				if (track.takes.empty() || track.takes[i].empty())
					return;
				std::vector<float> rows = work.read.x, plain = work.block;
				AttentionState other = from.attention[i];
				other.seenFrom = track.teacher ? old : 0;
				RunAttentionBlock(run, work, layer, other, run.position);
				for (uint32_t t = 0; t < work.count; t++)
					for (uint32_t h = 0; h < c.heads; h++)
						if (!track.takes[i][h])
							std::copy_n(rows.data() + (size_t)t * work.read.cols + (size_t)h * c.headDim, c.headDim, GetInput(work.read, t) + (size_t)h * c.headDim);
				PrepareInputs(work.read, UsesDigits(work, layer.attnOut));
				work.products.clear();
				AddProduct(work.products, layer.attnOut, 0, work.read, work.block.data());
				RunProducts(work.storage, work.products);
				double moved = 0, all = SumPairs(work.residual.data(), work.residual.data(), work.residual.size());
				for (uint32_t t = 0; t < work.count; t++)
				{
					double give = 0, size = 0;
					for (uint32_t s = 0; s < c.streams; s++)
					{
						double one = 2.0 * GetSigmoid(work.inject[(size_t)t * c.streams + s] / (float)c.streams);
						give += one * one;
					}
					for (uint32_t j = 0; j < c.hidden; j++)
					{
						double d = (double)work.block[(size_t)t * c.hidden + j] - plain[(size_t)t * c.hidden + j];
						size += d * d;
					}
					moved += give * size;
				}
				track.push += moved / all;
			};
			if (!RunFirstHalf(run, work, i, talk.end.data(), error))
				return printf("run: %s\n", error.c_str()), 1;
			std::swap(work.residual, track.residual);
			run.linear[i] = LinearState{};
			run.attention[i] = AttentionState{};
		}
		std::vector<std::vector<float>*> residuals;
		for (HeadTrack& track : tracks)
			if (track.first <= i)
				residuals.push_back(&track.residual);
		RunSecondHalf(run, joint, i, residuals, nullptr, nullptr);
		for (uint32_t k = 0; k < count; k++)
		{
			before[k].linear[i] = LinearState{};
			before[k].attention[i] = AttentionState{};
		}
		printf("layer %u, %.1f s\n", i, GetSeconds() - begin);
		fflush(stdout);
	}
	work.blockDone = nullptr;

	uint32_t wrong = 0;
	for (HeadTrack& track : tracks) // Every head and no head: the bits of the teacher and of the window.
		if (track.what == "all" || track.what == "none")
			wrong += track.residual != tracks[track.talk * 2 + (track.what == "all" ? 0 : 1)].residual;
	FILE* out = fopen(argv[2], "w");
	if (!out)
		return 2;
	for (HeadTrack& track : tracks)
	{
		Talk& talk = talks[track.talk];
		work.count = (uint32_t)talk.end.size();
		work.residual = std::move(track.residual);
		std::vector<std::vector<float>> scores;
		ScoreBlock(work, model.headMix, { model.output }, 0, scores);
		if (track.what == "teacher")
			talk.scores = scores[0];
		Marks marks = CompareScores(c, talk, scores[0]);
		fprintf(out, "{\"what\":\"%s\",\"place\":\"%s\",\"talk\":\"%s\",\"push\":%.7f", track.what.c_str(), track.place.c_str(), talk.name.c_str(), std::sqrt(track.push));
		auto list = [&](const char* name, auto& values, size_t from, const char* shape)
		{
			fprintf(out, ",\"%s\":[", name);
			for (size_t t = from; t < values.size(); t++)
				fprintf(out, shape, t > from ? "," : "", (double)values[t]);
			fprintf(out, "]");
		};
		list("kl", marks.kl, 0, "%s%.7f");
		list("right", marks.right, 0, "%s%.5f");
		list("same", marks.same, 0, "%s%.0f");
		list("fact", talk.fact, 1, "%s%.0f");
		fprintf(out, "}\n");
	}
	fclose(out);
	printf("done %.1f s, all and none with other bits: %u of %u\n", GetSeconds() - begin, wrong, count * 2);
	return wrong ? 1 : 0;
}
