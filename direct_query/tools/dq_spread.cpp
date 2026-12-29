// How far the smallest change spreads: a text read as it is and again with the last bits of something changed.
//
// dq_spread MODEL.gguf OUT_FOLDER [--any-shape] TEXT.txt... -- TRACK...
//   TRACK: TEXT:PIECE:FIRST-LAST:FROM-TO:BITS:SEED[:FLAGS]
//     TEXT   index in the list; the first number of a text file is a token, as in the other tools.
//     PIECE  none | raw (what the memory gives before its norm, as dq_chunks nudge) | block (ssm_out, attn_output) | experts | mixer | residual (after the layer)
//     FIRST-LAST layers, FROM-TO tokens (TO excluded; 0-0: all), BITS of the end of each float, SEED of the signs.
//     FLAGS  i: the positions the attention reads are those of the reference; r: the experts too; f: no rounding of the inputs to 8 bits,
//            with a reference of its own; m, b, e: the same only in the mixers, in the blocks (ssm, attention) or in the experts;
//            x: against the reference without the rounding; w: do not skip the layers before the change (a test of the skipping).
// Every track goes with its reference, a layer at a time. OUT_FOLDER/tracks.jsonl, and per track N.gap (float [layers][tokens], relative
// distance of the residual), N.route and N.index (uint8 [layers][tokens], experts changed, and 1 when other positions were read), N.kl (float [tokens]),
// N.same (uint8 [tokens], same most likely word), N.right and N.sure (float [tokens], log chance of the true next word, chance of the most likely). References: N.margin (float [layers][tokens]).

#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>

#include "../src/Lines.h"
#include "../src/Predict.h"

struct Track
{
	std::string text, piece = "none";
	uint32_t source = 0, first = 0, last = 0, from = 0, to = 0, bits = 0, seed = 0;
	bool index = false, routes = false, plain = false, walk = false, mixers = false, blocks = false, experts = false, ideal = false;
	int reference = -1; // -1: it is one.
	std::vector<float> residual, before; // before: at the start of the layer, only of references.
	std::vector<float> mixed[2];
	BlockChoices choices;
	std::vector<float> gaps, kl, margins, right, sure, digits, inputs; // digits, inputs: [layers][2], how far the inputs are after and before the 8 bits.
	std::vector<uint8_t> route, visible, same;
};

static void Nudge(std::vector<float>& list, uint32_t width, const Track& track, uint32_t layer)
{
	int32_t most = (int32_t)((1u << track.bits) - 1);
	#pragma omp parallel for schedule(static)
	for (int64_t t = track.from; t < (int64_t)track.to; t++)
	{
		std::mt19937 random(track.seed * 1000003u + layer * 4099u + (uint32_t)t);
		for (uint32_t j = 0; j < width; j++)
		{
			float& value = list[t * width + j];
			int32_t bits;
			memcpy(&bits, &value, 4);
			if ((bits & 0x7fffffff) < (int32_t)(32u << 23)) // Zero, or so small that it does not count.
				continue;
			bits += random() & 1024 ? most : -most;
			memcpy(&value, &bits, 4);
		}
	}
}

static void WriteList(const std::string& path, const void* data, size_t bytes)
{
	FILE* out = fopen(path.c_str(), "wb");
	if (out)
	{
		fwrite(data, 1, bytes, out);
		fclose(out);
	}
}

int main(int argc, char** argv)
{
	std::vector<std::vector<int32_t>> texts;
	std::vector<Track> tracks;
	std::string error;
	bool anyShape = false, listing = false;
	std::vector<std::string> asked;
	for (int i = 3; i < argc; i++)
	{
		std::string text = argv[i];
		if (text == "--any-shape")
			anyShape = true;
		else if (text == "--")
			listing = true;
		else if (listing)
			asked.push_back(text);
		else
		{
			texts.emplace_back();
			if (!ReadTokens(text, texts.back(), error))
				return PrintError(error);
		}
	}
	Model model;
	if (asked.empty() || texts.empty() || !OpenModel(argv[1], anyShape, model, error))
		return PrintError("usage: dq_spread MODEL.gguf OUT_FOLDER TEXT.txt... -- TRACK... " + error);
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c);
	for (const std::string& text : asked)
	{
		Track track;
		track.text = text;
		char piece[16] = "", flags[16] = "";
		int read = sscanf(text.c_str(), "%u:%15[a-z]:%u-%u:%u-%u:%u:%u:%15s", &track.source, piece, &track.first, &track.last, &track.from, &track.to, &track.bits, &track.seed, flags);
		track.piece = piece;
		if (read < 8 || track.source >= texts.size() || track.bits > 20)
			return PrintError("bad track " + text);
		uint32_t count = (uint32_t)texts[track.source].size();
		track.to = track.to ? std::min(track.to, count) : count;
		track.last = std::min(track.last, c.layers - 1);
		track.index = strchr(flags, 'i');
		track.routes = strchr(flags, 'r');
		track.plain = strchr(flags, 'f');
		track.walk = strchr(flags, 'w');
		track.mixers = track.plain || strchr(flags, 'm');
		track.blocks = track.plain || strchr(flags, 'b');
		track.experts = track.plain || strchr(flags, 'e');
		track.ideal = track.plain || strchr(flags, 'x');
		for (size_t i = 0; i < tracks.size() && track.reference < 0; i++)
			if (tracks[i].reference < 0 && tracks[i].source == track.source && tracks[i].ideal == track.ideal)
				track.reference = (int)i;
		if (track.reference < 0)
		{
			Track first;
			first.text = "reference " + std::to_string(track.source) + (track.ideal ? " f" : "");
			first.source = track.source;
			first.plain = first.mixers = first.blocks = first.experts = first.ideal = track.ideal;
			track.reference = (int)tracks.size();
			tracks.push_back(first);
		}
		tracks.push_back(track);
	}
	double begin = GetSeconds();
	for (Track& track : tracks)
	{
		const std::vector<int32_t>& tokens = texts[track.source];
		if (track.reference >= 0)
			continue;
		track.residual.resize(tokens.size() * wide);
		for (size_t t = 0; t < tokens.size(); t++)
			for (uint32_t s = 0; s < c.streams; s++)
			{
				if (tokens[t] < 0 || (uint32_t)tokens[t] >= c.vocab)
					return PrintError("token out of range");
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, track.residual.data() + t * wide + (size_t)s * c.hidden);
			}
	}
	FetchCommon(model, -1);
	BlockWork work;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const WeightView* views[3] = { &model.layers[i].expertGate, &model.layers[i].expertUp, &model.layers[i].expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		for (Track& track : tracks)
		{
			const std::vector<int32_t>& tokens = texts[track.source];
			uint32_t count = (uint32_t)tokens.size();
			Track* first = track.reference < 0 ? nullptr : &tracks[track.reference];
			track.gaps.resize((size_t)c.layers * count);
			track.route.resize((size_t)c.layers * count);
			track.visible.resize((size_t)c.layers * count);
			track.margins.resize(first ? 0 : (size_t)c.layers * count);
			track.digits.resize((size_t)c.layers * 2);
			track.inputs.resize((size_t)c.layers * 2);
			if (first && !track.walk && i < track.first)
				continue;
			if (first && track.residual.empty())
				track.residual = first->before;
			if (!first)
				track.before = track.residual;
			bool here = first && track.bits && i >= track.first && i <= track.last;
			RunState run;
			StartRun(run, model, track.plain ? STORAGE_FLOAT32 : STORAGE_DECODE, count + 1);
			StartBlockWork(work, run, count);
			std::swap(work.residual, track.residual);
			auto store = [](bool plain) { return plain ? STORAGE_FLOAT32 : STORAGE_DECODE; };
			work.storage = store(track.mixers);
			ChunkPlan plan;
			plan.mode = CHUNKS_NUDGE;
			plan.chunks = 2;
			work.chunks = here && track.piece == "raw" ? &plan : nullptr;
			track.choices.takeVisible = track.index;
			track.choices.takeExperts = track.routes;
			if (track.index)
				track.choices.visible = first->choices.visible;
			if (track.routes)
				track.choices.experts = first->choices.experts;
			work.choices = &track.choices;
			work.mixDone = [&](uint32_t, int half)
			{
				work.storage = store(half ? track.experts : track.blocks);
				if (here && half == 0 && track.piece == "mixer")
					Nudge(work.mixed, c.hidden, track, i);
				if (!first)
				{
					track.mixed[half] = work.mixed;
					return;
				}
				double change[2] = {}, size[2] = {};
				FewInputs rows[2];
				for (int k = 0; k < 2; k++)
				{
					SetInputs(rows[k], count, c.hidden);
					rows[k].x = k ? work.mixed : first->mixed[half];
					PrepareInputs(rows[k], true);
				}
				uint64_t blocks = c.hidden / 32;
				for (uint32_t t = track.from; t < count; t++)
					for (uint32_t j = 0; j < c.hidden; j++)
					{
						size_t at = (size_t)t * c.hidden + j;
						double value[2];
						for (int k = 0; k < 2; k++)
							value[k] = ((double)rows[k].digits[at] - 127) * rows[k].scales[t * blocks + GetScaleSlot(j / 32, blocks)];
						change[0] += (value[1] - value[0]) * (value[1] - value[0]);
						size[0] += value[0] * value[0];
						change[1] += ((double)rows[1].x[at] - rows[0].x[at]) * ((double)rows[1].x[at] - rows[0].x[at]);
						size[1] += (double)rows[0].x[at] * rows[0].x[at];
					}
				track.digits[(size_t)i * 2 + half] = (float)std::sqrt(change[0] / size[0]);
				track.inputs[(size_t)i * 2 + half] = (float)std::sqrt(change[1] / size[1]);
			};
			work.blockDone = [&](uint32_t)
			{
				work.storage = store(track.mixers);
				if (here && track.piece == "block")
					Nudge(work.block, c.hidden, track, i);
			};
			work.expertsDone = [&](uint32_t, const std::vector<uint32_t>&, const std::vector<float>&, const std::vector<float>&)
			{
				if (here && track.piece == "experts")
					Nudge(work.block, c.hidden, track, i);
			};
			if (!RunLayerBlock(run, work, i, tokens.data(), nullptr, error))
				return PrintError(error);
			std::swap(work.residual, track.residual);
			if (here && track.piece == "residual")
				Nudge(track.residual, wide, track, i);
			if (!first)
			{
				std::copy(track.choices.margins.begin(), track.choices.margins.end(), track.margins.begin() + (size_t)i * count);
				continue;
			}
			#pragma omp parallel for schedule(static)
			for (int64_t t = 0; t < (int64_t)count; t++)
			{
				double change = 0, size = 0;
				const float *a = first->residual.data() + t * wide, *b = track.residual.data() + t * wide;
				for (uint32_t j = 0; j < wide; j++)
				{
					change += ((double)b[j] - a[j]) * ((double)b[j] - a[j]);
					size += (double)a[j] * a[j];
				}
				track.gaps[(size_t)i * count + t] = (float)std::sqrt(change / size);
				const uint32_t* mine = track.choices.experts.data() + t * c.expertsUsed;
				const uint32_t* theirs = first->choices.experts.data() + t * c.expertsUsed;
				for (uint32_t e = 0; e < c.expertsUsed; e++)
					track.route[(size_t)i * count + t] += std::find(theirs, theirs + c.expertsUsed, mine[e]) == theirs + c.expertsUsed;
				if (!model.layers[i].linear)
					track.visible[(size_t)i * count + t] = track.choices.visible[t] != first->choices.visible[t];
			}
		}
		if (i % 5 == 4 || i + 1 == c.layers)
			PrintLine("{\"event\":\"layer\",\"layer\":" + std::to_string(i) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 4) + "}");
	}
	work.mixDone = nullptr;
	work.blockDone = nullptr;
	work.expertsDone = nullptr;
	work.choices = nullptr;
	work.chunks = nullptr;

	// Scores of every position, some at a time: all of them do not fit.
	const uint32_t PART = 96;
	for (uint32_t source = 0; source < texts.size(); source++)
		for (uint32_t from = 0, count = (uint32_t)texts[source].size(); from < count; from += PART)
		{
			uint32_t now = std::min(PART, count - from);
			std::vector<std::vector<float>> truth(2);
			for (Track& track : tracks)
			{
				if (track.source != source)
					continue;
				bool untouched = track.residual.empty();
				const std::vector<float>& residual = untouched ? tracks[track.reference].residual : track.residual;
				RunState run;
				StartRun(run, model, track.plain ? STORAGE_FLOAT32 : STORAGE_DECODE, 2);
				StartBlockWork(work, run, now);
				work.residual.assign(residual.begin() + (size_t)from * wide, residual.begin() + (size_t)(from + now) * wide);
				std::vector<std::vector<float>> scores;
				ScoreBlock(work, model.headMix, { model.output }, 0, scores);
				track.kl.resize(count);
				track.same.resize(count);
				track.right.resize(count);
				track.sure.resize(count);
				#pragma omp parallel for schedule(dynamic, 1)
				for (int64_t t = 0; t < (int64_t)now; t++)
				{
					const float* list = scores[0].data() + t * c.vocab;
					double top = list[FindBest(list, c.vocab)], sum = 0;
					for (uint32_t i = 0; i < c.vocab; i++)
						sum += std::exp((double)list[i] - top);
					track.sure[from + t] = (float)(1 / sum);
					track.right[from + t] = from + t + 1 < count ? (float)(list[texts[source][from + t + 1]] - top - std::log(sum)) : 0.0f;
				}
				if (track.reference < 0)
				{
					truth[track.ideal] = std::move(scores[0]);
					continue;
				}
				#pragma omp parallel for schedule(dynamic, 1)
				for (int64_t t = 0; t < (int64_t)now; t++)
				{
					const float *a = truth[track.ideal].data() + t * c.vocab, *b = scores[0].data() + t * c.vocab;
					uint32_t topA = FindBest(a, c.vocab), topB = FindBest(b, c.vocab);
					double sumA = 0, sumB = 0, kl = 0;
					for (uint32_t i = 0; i < c.vocab; i++)
					{
						sumA += std::exp((double)a[i] - a[topA]);
						sumB += std::exp((double)b[i] - b[topB]);
					}
					double logA = std::log(sumA) + a[topA], logB = std::log(sumB) + b[topB];
					for (uint32_t i = 0; i < c.vocab; i++)
						if (a[i] - logA > -40)
							kl += std::exp(a[i] - logA) * ((a[i] - logA) - (b[i] - logB));
					track.kl[from + t] = (float)kl;
					track.same[from + t] = topA == topB;
				}
			}
		}
	std::string folder = argv[2];
	FILE* list = fopen((folder + "/tracks.jsonl").c_str(), "w");
	if (!list)
		return PrintError("cannot write in " + folder);
	for (size_t i = 0; i < tracks.size(); i++)
	{
		const Track& track = tracks[i];
		uint32_t count = (uint32_t)texts[track.source].size();
		std::string name = folder + "/" + std::to_string(i);
		std::string digits, inputs;
		for (size_t k = 0; k < track.digits.size(); k++)
		{
			digits += (k ? "," : "") + WriteReal(track.digits[k], 4);
			inputs += (k ? "," : "") + WriteReal(track.inputs[k], 4);
		}
		fprintf(list, "{\"id\":%zu,\"track\":\"%s\",\"reference\":%d,\"tokens\":%u,\"layers\":%u,\"digits\":[%s],\"inputs\":[%s]}\n", i, track.text.c_str(), track.reference, count, c.layers, digits.c_str(), inputs.c_str());
		WriteList(name + ".right", track.right.data(), track.right.size() * 4);
		WriteList(name + ".sure", track.sure.data(), track.sure.size() * 4);
		if (track.reference < 0)
		{
			WriteList(name + ".margin", track.margins.data(), track.margins.size() * 4);
			continue;
		}
		WriteList(name + ".gap", track.gaps.data(), track.gaps.size() * 4);
		WriteList(name + ".route", track.route.data(), track.route.size());
		WriteList(name + ".index", track.visible.data(), track.visible.size());
		WriteList(name + ".kl", track.kl.data(), track.kl.size() * 4);
		WriteList(name + ".same", track.same.data(), track.same.size());
	}
	fclose(list);
	PrintLine("{\"event\":\"end\",\"tracks\":" + std::to_string(tracks.size()) + ",\"seconds\":" + WriteReal(GetSeconds() - begin, 4) + "}");
	return 0;
}
