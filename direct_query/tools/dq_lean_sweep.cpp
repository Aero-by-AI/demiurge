// How far, where and in which piece the weights can lean towards a talk (PLANO-INCLINAR.md, "Próxima etapa").
//
// dq_lean_sweep MODEL.gguf OUT.jsonl [--controls] [--any-shape] CONFIG... -- TALK.txt...
//   CONFIG: PIECE:DOSE[:FIRST-LAST][=N]
//     PIECE  experts (the routed ones) | shared (the shared one) | ffn (both, as in dq_lean) | block (ssm_out, attn_output) | joint (all)
//     SOURCE/PIECE  what to imitate: nothing, all that is missing after the layer; heads/, what the attention heads of the
//            layer brought from the old part (the layer reads twice, with and without it); NAME/, only those of --group NAME=L.H,L.H
//     attn   as FIRST-LAST: the attention layers only. Always so with a source.
//     =N     pushes as much as config N (counted from 0, earlier in the list) in every layer.
//   For each config: the test (the attention does not see the old part) and the harm (the change of another talk, all seen).
//   --controls: also the wrong places, the change of another talk and the missing parts of other tokens, each pushing
//   as much as the test in every layer.
//
// Push of a layer: |what the change added to the residual| / |residual|, over the tokens of the end.

#define main RunFirstLean
#include "dq_lean.cpp"
#undef main
#include "../src/Together.h"
#include <map>

enum Half { HALF_BLOCK, HALF_FFN, HALVES };

struct Config
{
	std::string text;
	bool block = false, experts = false, shared = false, readers = false;
	std::string source;
	double dose = 0;
	uint32_t first = 0, last = UINT32_MAX;
	int equal = -1;
};

struct Sweep
{
	std::string what;
	int config = -1;
	uint32_t talk = 0;
	const std::vector<int32_t>* tokens = nullptr;
	int from = -1;
	uint32_t hidden = 0;
	bool scored = false, shuffled = false, elsewhere = false;
	TrackRole role = TRACK_PLAIN;
	int maker = -1;
	int follows = -1; // The track whose push it repeats.
	uint32_t wave = 0; // Those of a layer that wait for the whole push of another one go after it.
	RunState run;
	std::vector<float> residual;
	LeanLayer lean[HALVES];
	double push[HALVES] = {}; // Of the layer being run.
	std::vector<double> pushes;
	double before = 0, after = 0;
	uint64_t routes = 0, changed = 0;
	std::vector<uint32_t> chosen; // Of the window, in the layer being run.
	std::vector<float> wish; // [tokens][wide], what the heads of the source would still add to the residual, in the layer being run.
};

static double g_farFromMatrix = 0, g_farFromPush = 0;
static uint32_t g_proven = 0, g_tooSmall = 0; // Layers where the change is above the rounding of what it is added to, and the others.

static bool ReadConfig(const std::string& text, size_t index, Config& config)
{
	config.text = text;
	std::string body = text;
	size_t at = body.find('=');
	if (at != std::string::npos)
	{
		config.equal = atoi(body.c_str() + at + 1);
		body.resize(at);
	}
	at = body.find('/');
	if (at != std::string::npos)
	{
		config.source = body.substr(0, at);
		body = body.substr(at + 1);
	}
	config.readers = !config.source.empty();
	std::stringstream in(body);
	std::string piece, dose, band;
	std::getline(in, piece, ':');
	std::getline(in, dose, ':');
	std::getline(in, band, ':');
	config.block = piece == "block" || piece == "joint";
	config.experts = piece == "experts" || piece == "ffn" || piece == "joint";
	config.shared = piece == "shared" || piece == "ffn" || piece == "joint";
	config.dose = atof(dose.c_str());
	if (band == "attn")
		config.readers = true;
	else if (!band.empty() && sscanf(band.c_str(), "%u-%u", &config.first, &config.last) != 2)
		return false;
	return (config.block || config.experts || config.shared) && !dose.empty() && config.equal < (int)index;
}

static std::vector<float> GetGives(const BlockWork& work, const ModelConfig& c)
{
	std::vector<float> gives((size_t)work.count * c.streams);
	for (size_t i = 0; i < gives.size(); i++)
		gives[i] = 2.0f * GetSigmoid(work.inject[i] / (float)c.streams);
	return gives;
}

static std::vector<float> MoveColumns(const std::vector<float>& rows, uint32_t width, uint32_t seed)
{
	std::vector<uint32_t> order(width);
	std::iota(order.begin(), order.end(), 0u);
	std::mt19937 random(seed);
	std::shuffle(order.begin(), order.end(), random);
	std::vector<float> out(rows.size());
	for (size_t i = 0; i < rows.size(); i++)
		out[i] = rows[i / width * width + order[i % width]];
	return out;
}

// What the block or the experts have in hand for the tokens of the work.
struct Hand
{
	std::vector<uint32_t> chosen;
	std::vector<float> weights, dense, routed, wide; // `dense`: weight of the piece every token goes through; `wide` what enters it.
	uint32_t width = 0;
};

static void MatchHand(const ModelConfig& c, const LeanLayer& lean, bool routed, const Hand& hand, uint32_t count, const std::vector<uint32_t>* moved, std::vector<double>& match)
{
	match.assign((size_t)count * lean.count, 0.0);
	std::vector<float> other;
	if (moved)
		other = MoveColumns(hand.wide, hand.width, 11);
	const std::vector<float>& wide = moved ? other : hand.wide;
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		double* row = match.data() + t * lean.count;
		for (uint32_t i = 0; routed && i < c.expertsUsed; i++)
		{
			uint32_t slot = (uint32_t)t * c.expertsUsed + i, e = moved ? (*moved)[hand.chosen[slot]] : hand.chosen[slot];
			for (uint32_t o : lean.users[e])
				row[o / c.expertsUsed] += (double)hand.weights[slot] * lean.weights[o] * SumPairs(hand.routed.data() + (size_t)slot * c.expertWidth, lean.inputs.data() + (size_t)o * c.expertWidth, c.expertWidth);
		}
		for (uint32_t s = 0; s < lean.count; s++)
			if (hand.dense[t] != 0 && lean.shared[s] != 0)
				row[s] += (double)hand.dense[t] * lean.shared[s] * SumPairs(wide.data() + (size_t)t * hand.width, lean.sharedInputs.data() + (size_t)s * hand.width, hand.width);
	}
}

// Adds the change to work.block. target < 0: as it comes; otherwise scaled until its push is `target`. Returns the push.
static double AddChange(const ModelConfig& c, BlockWork& work, LeanLayer& lean, const std::vector<double>& match, double target, bool keepScale)
{
	std::vector<double> add((size_t)work.count * c.hidden, 0.0);
	std::vector<float> gives = GetGives(work, c);
	uint32_t wide = GetWideDim(c);
	double moved = 0, whole = 0;
	#pragma omp parallel for schedule(static)
	for (int64_t t = 0; t < (int64_t)work.count; t++)
		for (uint32_t s = 0; s < lean.count; s++)
		{
			double k = match[t * lean.count + s];
			const float* alpha = lean.alpha.data() + (size_t)s * c.hidden;
			double* row = add.data() + t * c.hidden;
			#pragma omp simd
			for (uint32_t j = 0; j < c.hidden; j++)
				row[j] += k * alpha[j];
		}
	for (uint32_t t = 0; t < work.count; t++)
	{
		double give = 0, size = 0;
		for (uint32_t s = 0; s < c.streams; s++)
			give += (double)gives[(size_t)t * c.streams + s] * gives[(size_t)t * c.streams + s];
		for (uint32_t j = 0; j < c.hidden; j++)
			size += add[(size_t)t * c.hidden + j] * add[(size_t)t * c.hidden + j];
		moved += give * size;
		whole += SumPairs(work.residual.data() + (size_t)t * wide, work.residual.data() + (size_t)t * wide, wide);
	}
	double push = whole > 0 ? std::sqrt(moved / whole) : 0, scale = target >= 0 && push > 0 ? target / push : 1;
	for (size_t i = 0; i < add.size(); i++)
		work.block[i] += (float)(scale * add[i]);
	if (keepScale && scale != 1)
		for (float& value : lean.alpha)
			value = (float)(value * scale);
	return push * scale;
}

static bool MakeChange(const ModelConfig& c, BlockWork& work, Sweep& maker, const Config& config, Half half, const std::vector<float>& truth, Hand& hand, double target, std::mt19937& random, bool prove)
{
	uint32_t count = work.count, wide = GetWideDim(c);
	std::vector<double> missing((size_t)count * c.hidden, 0.0);
	std::vector<float> gives = GetGives(work, c);
	#pragma omp parallel for schedule(static)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		double total = 0;
		for (uint32_t s = 0; s < c.streams; s++)
		{
			double give = gives[t * c.streams + s];
			size_t at = (size_t)t * wide + (size_t)s * c.hidden;
			total += give * give;
			for (uint32_t j = 0; j < c.hidden; j++)
				missing[t * c.hidden + j] += give * ((double)truth[at + j] - work.residual[at + j] - give * work.block[t * c.hidden + j]);
		}
		for (uint32_t j = 0; j < c.hidden; j++)
			missing[t * c.hidden + j] /= total + 1e-12;
	}
	if (maker.shuffled)
	{
		std::vector<uint32_t> order(count);
		std::iota(order.begin(), order.end(), 0u);
		std::shuffle(order.begin(), order.end(), random);
		std::vector<double> moved(missing.size());
		for (uint32_t t = 0; t < count; t++)
			std::copy_n(missing.begin() + (size_t)order[t] * c.hidden, c.hidden, moved.begin() + (size_t)t * c.hidden);
		missing = std::move(moved);
	}
	LeanLayer& mine = maker.lean[half];
	bool routed = half == HALF_FFN && config.experts;
	mine = LeanLayer{};
	mine.count = count;
	mine.users.resize(c.experts);
	for (uint32_t slot = 0; routed && slot < hand.chosen.size(); slot++)
		mine.users[hand.chosen[slot]].push_back(slot);
	mine.weights = hand.weights;
	mine.shared = hand.dense;
	mine.inputs = hand.routed;
	mine.sharedInputs = hand.wide;
	std::vector<double> match, solved;
	MatchHand(c, mine, routed, hand, count, nullptr, match);
	solved = match;
	if (!SolveLean(solved, count, c.hidden, config.dose, 0.1, missing, mine.alpha))
		return false;
	std::vector<float> plain = work.block;
	maker.push[half] = AddChange(c, work, mine, match, target, true);
	for (size_t i = 0; i < missing.size(); i++)
	{
		double d = missing[i] - ((double)work.block[i] - plain[i]);
		maker.before += missing[i] * missing[i];
		maker.after += d * d;
	}
	if (prove && half == HALF_BLOCK) // The change as a real matrix, on what enters ssm_out or attn_output.
	{
		std::vector<double> matrix((size_t)c.hidden * hand.width, 0.0);
		for (uint32_t s = 0; s < count; s++)
			for (uint32_t j = 0; j < c.hidden; j++)
				for (uint32_t i = 0; i < hand.width; i++)
					matrix[(size_t)j * hand.width + i] += (double)mine.alpha[(size_t)s * c.hidden + j] * mine.sharedInputs[(size_t)s * hand.width + i];
		double gap = 0, all = 0, size = SumPairs(plain.data(), plain.data(), plain.size());
		for (uint32_t t = 0; t < count; t++)
			for (uint32_t j = 0; j < c.hidden; j++)
			{
				double sum = 0, added = (double)work.block[(size_t)t * c.hidden + j] - plain[(size_t)t * c.hidden + j];
				for (uint32_t i = 0; i < hand.width; i++)
					sum += matrix[(size_t)j * hand.width + i] * hand.wide[(size_t)t * hand.width + i];
				gap += (sum - added) * (sum - added);
				all += sum * sum;
			}
		(all > 1e-8 * size ? g_proven : g_tooSmall)++;
		if (all > 1e-8 * size)
			g_farFromMatrix = std::max(g_farFromMatrix, std::sqrt(gap / all));
	}
	return true;
}

int main(int argc, char** argv)
{
	bool anyShape = false, controls = false, bad = argc < 6;
	std::vector<Config> configs;
	std::vector<Talk> talks;
	std::map<std::string, std::vector<std::vector<uint8_t>>> groups; // [layers][heads]
	std::vector<std::string> lists;
	int at = 3;
	for (; at < argc && std::string(argv[at]) != "--"; at++)
	{
		std::string text = argv[at];
		if (text == "--any-shape")
			anyShape = true;
		else if (text == "--controls")
			controls = true;
		else if (text == "--group" && at + 1 < argc)
			lists.push_back(argv[++at]);
		else
		{
			configs.emplace_back();
			bad = !ReadConfig(text, configs.size() - 1, configs.back()) || bad;
		}
	}
	for (at++; at < argc; at++)
	{
		talks.emplace_back();
		if (!ReadTalk(argv[at], talks.back()))
			return printf("talk: %s\n", argv[at]), 2;
	}
	if (bad || configs.empty() || talks.size() < 2)
		return printf("usage: dq_lean_sweep MODEL.gguf OUT.jsonl [--controls] [--any-shape] CONFIG... -- TALK.txt TALK.txt...\n"), 2;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], anyShape, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;
	for (const std::string& list : lists)
	{
		std::vector<std::vector<uint8_t>>& group = groups[list.substr(0, list.find('='))];
		group.assign(c.layers, std::vector<uint8_t>(c.heads, list.back() == '*')); // NAME=* is every head.
		if (list.back() == '*')
			continue;
		std::stringstream in(list.substr(list.find('=') + 1));
		for (std::string one; std::getline(in, one, ',');)
		{
			uint32_t layer = 0, head = 0;
			if (sscanf(one.c_str(), "%u.%u", &layer, &head) != 2 || layer >= c.layers || model.layers[layer].linear || head >= c.heads)
				return printf("group: %s\n", one.c_str()), 2;
			group[layer][head] = 1;
		}
	}
	for (const Config& config : configs)
		if (!config.source.empty() && config.source != "heads" && !groups.count(config.source))
			return printf("no group %s\n", config.source.c_str()), 2;
	FILE* out = fopen(argv[2], "w");
	if (!out)
		return 2;
	double begin = GetSeconds();

	std::vector<Sweep> tracks;
	auto add = [&](const std::string& what, uint32_t talk, const std::vector<int32_t>& tokens, int from, uint32_t hidden, TrackRole role = TRACK_PLAIN) -> int
	{
		tracks.emplace_back();
		Sweep& track = tracks.back();
		track.what = what;
		track.talk = talk;
		track.tokens = &tokens;
		track.from = from;
		track.hidden = hidden;
		track.role = role;
		track.scored = &tokens == &talks[talk].end;
		return (int)tracks.size() - 1;
	};
	uint32_t count = (uint32_t)talks.size();
	std::vector<int> recents(count), windows(count);
	std::vector<std::vector<int>> makers(count), tests(count);
	for (uint32_t i = 0; i < count; i++)
	{
		const Talk& talk = talks[i];
		uint32_t old = (uint32_t)talk.old.size();
		int first = add("", i, talk.old, -1, 0);
		recents[i] = add("", i, talk.recent, first, 0, TRACK_TRUTH);
		add("teacher", i, talk.end, recents[i], 0);
		add("noise", i, talk.end, recents[i], 0); // The teacher with the last bit of the first layer changed: the least a KL can mean.
		windows[i] = add("window", i, talk.end, recents[i], old);
		for (uint32_t more : { 16u, 64u })
			if (more < old)
				add("window+" + std::to_string(more), i, talk.end, recents[i], old - more);
		for (size_t k = 0; k < configs.size(); k++)
		{
			int leads = configs[k].equal;
			int maker = add("", i, talk.recent, first, old, TRACK_MAKER);
			int test = add("test", i, talk.end, recents[i], old, TRACK_USER);
			tracks[maker].config = tracks[test].config = (int)k;
			tracks[test].maker = maker;
			tracks[maker].follows = leads < 0 ? -1 : makers[i][leads];
			tracks[test].follows = leads < 0 ? -1 : tests[i][leads];
			makers[i].push_back(maker);
			tests[i].push_back(test);
			if (!controls)
				continue;
			int wrong = add("elsewhere", i, talk.end, recents[i], old, TRACK_USER);
			tracks[wrong].elsewhere = true;
			tracks[wrong].maker = maker;
			int mixer = add("", i, talk.recent, first, old, TRACK_MAKER);
			tracks[mixer].shuffled = true;
			tracks[mixer].follows = maker;
			int mixed = add("shuffled", i, talk.end, recents[i], old, TRACK_USER);
			tracks[mixed].maker = mixer;
			tracks[wrong].follows = tracks[mixed].follows = test;
			tracks[wrong].config = tracks[mixer].config = tracks[mixed].config = (int)k;
		}
	}
	for (uint32_t i = 0; i < count; i++) // After all the makers.
		for (size_t k = 0; k < configs.size(); k++)
			for (bool harm : { false, true })
			{
				if (!harm && !controls)
					continue;
				int track = add(harm ? "harm" : "other talk", i, talks[i].end, recents[i], harm ? 0 : (uint32_t)talks[i].old.size(), TRACK_USER);
				tracks[track].config = (int)k;
				tracks[track].maker = makers[(i + 1) % count][k];
				tracks[track].follows = harm ? -1 : tests[i][k];
			}

	uint32_t waves = 1;
	for (Sweep& track : tracks) // A maker and the one it follows come earlier in the list.
	{
		if (track.maker >= 0)
			track.wave = tracks[track.maker].wave;
		if (track.follows >= 0)
		{
			const Config &mine = configs[track.config], &other = configs[tracks[track.follows].config];
			bool waits = mine.block && !(mine.experts || mine.shared) && (other.experts || other.shared);
			track.wave = std::max(track.wave, tracks[track.follows].wave + (waits ? 1 : 0));
		}
		waves = std::max(waves, track.wave + 1);
	}

	RunState blank;
	StartRun(blank, model, STORAGE_DECODE, 1 << 16);
	std::vector<LinearState> zero(c.layers);
	std::swap(zero, blank.linear);
	std::mt19937 random(7);
	std::vector<uint32_t> moved(c.experts);
	std::iota(moved.begin(), moved.end(), 0u);
	std::shuffle(moved.begin(), moved.end(), random);
	uint32_t wide = GetWideDim(c);
	size_t total = 0;
	for (Sweep& track : tracks)
	{
		track.run = blank;
		track.run.position = track.from < 0 ? 0 : tracks[track.from].run.position + (uint32_t)tracks[track.from].tokens->size();
		track.residual.resize(track.tokens->size() * wide);
		total += track.tokens->size();
		for (size_t t = 0; t < track.tokens->size(); t++)
			for (uint32_t s = 0; s < c.streams; s++)
			{
				if ((*track.tokens)[t] < 0 || (uint32_t)(*track.tokens)[t] >= c.vocab)
					return printf("token out of range\n"), 2;
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)(*track.tokens)[t]), c.hidden, track.residual.data() + t * wide + (size_t)s * c.hidden);
			}
	}
	printf("%zu tracks, %zu tokens\n", tracks.size(), total);
	FetchCommon(model, -1);
	BlockWork work, joint;
	bool ok = true;
	std::vector<std::vector<float>> middle(count); // Residual of each teacher after ssm_out or attn_output.
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const WeightView* views[3] = { &model.layers[i].expertGate, &model.layers[i].expertUp, &model.layers[i].expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		// What to push in this half. A config with one half only takes the whole push of the one it follows.
		auto target = [&](const Sweep& track, Half half)
		{
			if (track.follows < 0)
				return -1.0;
			const Config& config = configs[track.config];
			const double* push = tracks[track.follows].push;
			bool both = config.block && (config.experts || config.shared);
			return both ? push[half] : std::sqrt(push[0] * push[0] + push[1] * push[1]);
		};
		auto lean = [&](Sweep& track, BlockWork& work, Half half, Hand& hand)
		{
			const Config& config = configs[track.config];
			double wanted = target(track, half);
			if (track.role == TRACK_MAKER)
			{
				std::vector<float> truth;
				if (!config.source.empty()) // What it has now, and what those heads would still add.
				{
					std::vector<float> gives = GetGives(work, c);
					truth = work.residual;
					for (size_t v = 0; v < truth.size(); v++)
						truth[v] += gives[v / wide * c.streams + v % wide / c.hidden] * work.block[v / wide * c.hidden + v % c.hidden] + track.wish[v];
				}
				ok = MakeChange(c, work, track, config, half, !config.source.empty() ? truth : half == HALF_BLOCK ? middle[track.talk] : talks[track.talk].truth, hand, wanted, random, anyShape) && ok;
				return;
			}
			std::vector<double> match;
			LeanLayer& made = tracks[track.maker].lean[half];
			MatchHand(c, made, half == HALF_FFN && config.experts, hand, work.count, track.elsewhere ? &moved : nullptr, match);
			track.push[half] = AddChange(c, work, made, match, wanted, false);
			if (track.follows >= 0 && wanted > 0)
				g_farFromPush = std::max(g_farFromPush, std::fabs(track.push[half] / wanted - 1));
		};
		auto leans = [&](const Sweep& track) { return track.config >= 0 && i >= configs[track.config].first && i <= configs[track.config].last && !(configs[track.config].readers && model.layers[i].linear); };
		for (uint32_t wave = 0; wave < waves; wave++)
		{
		for (size_t w = 0; w < tracks.size(); w++)
		{
			Sweep& track = tracks[w];
			if (track.wave != wave)
				continue;
			RunState& run = track.run;
			const Sweep* from = track.from < 0 ? nullptr : &tracks[track.from];
			run.linear[i] = from ? from->run.linear[i] : zero[i];
			run.attention[i] = from ? from->run.attention[i] : AttentionState{};
			run.attention[i].seenFrom = track.hidden;
			if ((int32_t)i == c.pleLayer && from)
			{
				run.ngram = from->run.ngram;
				run.pleHistory = from->run.pleHistory;
				run.pleNext = from->run.pleNext;
			}
			StartBlockWork(work, run, (uint32_t)track.tokens->size());
			std::swap(work.residual, track.residual);
			track.push[HALF_BLOCK] = track.push[HALF_FFN] = 0;
			work.blockDone = [&](uint32_t)
			{
				if (track.role == TRACK_TRUTH)
				{
					std::vector<float> gives = GetGives(work, c);
					middle[track.talk] = work.residual;
					for (size_t v = 0; v < middle[track.talk].size(); v++)
					{
						size_t t = v / wide, s = v % wide / c.hidden, j = v % c.hidden;
						middle[track.talk][v] += gives[t * c.streams + s] * work.block[t * c.hidden + j];
					}
				}
				if (track.what == "noise" && i == 0)
					for (size_t v = 0; v < work.block.size(); v++)
						work.block[v] = std::nextafter(work.block[v], v * 2654435761u & 4096 ? 1e30f : -1e30f);
				if (!leans(track))
					return;
				Hand hand;
				hand.width = work.read.cols;
				hand.wide.assign(work.read.x.begin(), work.read.x.begin() + (size_t)work.count * hand.width);
				hand.dense.assign(work.count, 1.0f);
				const std::string& source = configs[track.config].source;
				bool imitates = track.role == TRACK_MAKER && !source.empty();
				std::vector<float> full, gives = GetGives(work, c);
				auto wish = [&]()
				{
					track.wish.resize(work.residual.size());
					for (size_t v = 0; v < track.wish.size(); v++)
						track.wish[v] = gives[v / wide * c.streams + v % wide / c.hidden] * (full[v / wide * c.hidden + v % c.hidden] - work.block[v / wide * c.hidden + v % c.hidden]);
				};
				if (imitates) // The same layer, on the same input, with those heads seeing the old part.
				{
					std::vector<float> plain = work.block;
					AttentionState all = from->run.attention[i];
					all.seenFrom = 0;
					RunAttentionBlock(run, work, model.layers[i], all, run.position);
					if (source != "heads")
					{
						for (size_t at = 0; at < (size_t)work.count * c.heads; at++)
							if (!groups[source][i][at % c.heads])
								std::copy_n(hand.wide.data() + at * c.headDim, c.headDim, work.read.x.data() + at * c.headDim);
						PrepareInputs(work.read, UsesDigits(work, model.layers[i].attnOut));
						work.products.clear();
						AddProduct(work.products, model.layers[i].attnOut, 0, work.read, work.block.data());
						RunProducts(work.storage, work.products);
					}
					full = work.block;
					work.block = plain;
					wish();
				}
				if (configs[track.config].block)
					lean(track, work, HALF_BLOCK, hand);
				if (imitates)
					wish();
			};
			if (!RunFirstHalf(run, work, i, track.tokens->data(), error))
				return printf("run: %s\n", error.c_str()), 1;
			std::swap(work.residual, track.residual);
		}
		std::vector<Sweep*> list;
		std::vector<std::vector<float>*> residuals;
		for (Sweep& track : tracks)
			if (track.wave == wave)
			{
				list.push_back(&track);
				residuals.push_back(&track.residual);
			}
		RunSecondHalf(blank, joint, i, residuals, [&](size_t k, ExpertsPart& part)
		{
			Sweep& track = *list[k];
			if (track.what == "window")
				track.chosen = part.chosen;
			if (track.role == TRACK_USER && track.what != "harm")
				for (size_t slot = 0; slot < part.chosen.size(); slot++, track.routes++)
				{
					auto begins = tracks[windows[track.talk]].chosen.begin() + slot / c.expertsUsed * c.expertsUsed;
					track.changed += std::find(begins, begins + c.expertsUsed, part.chosen[slot]) == begins + c.expertsUsed;
				}
			if (!leans(track) || !(configs[track.config].experts || configs[track.config].shared))
				return;
			Hand hand;
			hand.chosen = part.chosen;
			hand.weights = part.weights;
			hand.routed = part.gated;
			hand.width = c.sharedWidth;
			hand.wide = part.sharedGated;
			hand.dense = configs[track.config].shared ? OpenSwitches(part.shared) : std::vector<float>(part.work.count, 0.0f);
			lean(track, part.work, HALF_FFN, hand);
		}, [&](size_t k)
		{
			if (list[k]->role == TRACK_TRUTH)
				talks[list[k]->talk].truth = list[k]->residual;
		});
		}
		for (Sweep& track : tracks)
			track.pushes.push_back(std::sqrt(track.push[0] * track.push[0] + track.push[1] * track.push[1]));
		for (Sweep& track : tracks)
		{
			track.run.linear[i] = LinearState{};
			track.run.attention[i] = AttentionState{};
			track.lean[0] = track.lean[1] = LeanLayer{};
			track.wish.clear();
		}
		printf("layer %u, %.1f s\n", i, GetSeconds() - begin);
		fflush(stdout);
	}
	work.blockDone = nullptr;

	for (Sweep& track : tracks)
	{
		if (!track.scored)
			continue;
		Talk& talk = talks[track.talk];
		work.count = (uint32_t)track.tokens->size();
		work.residual = std::move(track.residual);
		std::vector<std::vector<float>> scores;
		ScoreBlock(work, model.headMix, { model.output }, 0, scores);
		if (track.what == "teacher")
			talk.scores = scores[0];
		Marks marks = CompareScores(c, talk, scores[0]);
		double left = track.maker >= 0 && tracks[track.maker].before > 0 ? tracks[track.maker].after / tracks[track.maker].before : 0;
		double push = 0;
		for (double one : track.pushes)
			push += one * one;
		fprintf(out, "{\"what\":\"%s\",\"config\":\"%s\",\"talk\":\"%s\",\"left\":%.4f,\"push\":%.6f,\"routes\":%.5f", track.what.c_str(), track.config < 0 ? "" : configs[track.config].text.c_str(), talk.name.c_str(), left, std::sqrt(push), track.routes ? (double)track.changed / track.routes : 0);
		auto list = [&](const char* name, auto& values, size_t from, const char* shape)
		{
			fprintf(out, ",\"%s\":[", name);
			for (size_t t = from; t < values.size(); t++)
				fprintf(out, shape, t > from ? "," : "", (double)values[t]);
			fprintf(out, "]");
		};
		list("pushes", track.pushes, 0, "%s%.5f");
		list("kl", marks.kl, 0, "%s%.6f");
		list("right", marks.right, 0, "%s%.5f");
		list("same", marks.same, 0, "%s%.0f");
		list("fact", talk.fact, 1, "%s%.0f");
		fprintf(out, "}\n");
	}
	fclose(out);
	printf("done %.1f s, solved: %s, change x real matrix %.2g (%u layers, %u too small to tell), push x target %.2g\n", GetSeconds() - begin, ok ? "all" : "NOT ALL", g_farFromMatrix, g_proven, g_tooSmall, g_farFromPush);
	return ok && (!anyShape || g_proven > 0) && g_farFromMatrix < 1e-3 && g_farFromPush < 1e-3 ? 0 : 1;
}
