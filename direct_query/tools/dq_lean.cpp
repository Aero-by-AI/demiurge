// Can a small change to the weights where a talk has passed carry the part of it that the attention no longer sees?
//
// dq_lean MODEL.gguf OUT.jsonl TALK.txt... [--any-shape]
//   TALK: four lines of numbers: the old part, the recent part, the end, and a 1 for each token of the end that is a fact of the old part.
//
// The teacher reads everything. The student has the same memories in the linear layers, but its attention does not see the
// old part. While the recent part goes by, layer after layer, the down matrices of the experts each token went through
// are leaned so that the student leaves what the teacher left (LeanLayer). Then both go on over the end, which no change has seen.
//
// The change of the weights is dD_e = sum over the tokens t of w_te * alpha_t * a_te^T, with a_te what entered D_e. Here it is
// kept as alpha and a, and added to what the experts give: the same numbers as with the weights changed in float32. The file is not touched.

#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

#include "../src/Lines.h"
#include "../src/Predict.h"

enum LeanShape { LEAN_PASSED, LEAN_SHARED, LEAN_DIRECTION };

struct LeanLayer
{
	uint32_t count = 0;
	std::vector<std::vector<uint32_t>> users; // [experts], slots (token * used + i). The shared expert is the last one, slots are tokens.
	std::vector<float> weights, shared;       // [count * used], [count]
	std::vector<float> inputs, sharedInputs;  // [count * used][width], [count][shared width]
	std::vector<float> alpha;                 // [count][hidden]
	std::vector<float> mean;                  // [hidden], for LEAN_DIRECTION.
};

struct Talk
{
	std::string name;
	std::vector<int32_t> old, recent, end;
	std::vector<int32_t> fact;
	std::vector<float> truth;  // Residual of the teacher in the recent part, after the layer being run.
	std::vector<float> scores; // [end][vocab], of the teacher.
};

struct Spent
{
	double change = 0; // Sum of the squares of what was added,
	double whole = 0;  // and of what the experts gave.
	double seen = 0;   // Weight of the experts that the change knows,
	double all = 0;    // of all.
};

static bool ReadTalk(const std::string& path, Talk& talk)
{
	std::ifstream in(path);
	std::string line;
	std::vector<int32_t>* parts[] = { &talk.old, &talk.recent, &talk.end, &talk.fact };
	for (std::vector<int32_t>* part : parts)
	{
		if (!std::getline(in, line))
			return false;
		std::istringstream row(line);
		for (int32_t value; row >> value;)
			part->push_back(value);
	}
	talk.name = path.substr(path.find_last_of("/\\") + 1);
	return !talk.old.empty() && !talk.recent.empty() && talk.end.size() > 1 && talk.fact.size() == talk.end.size();
}

static double SumPairs(const float* a, const float* b, size_t count)
{
	double sum = 0;
	#pragma omp simd reduction(+ : sum)
	for (size_t i = 0; i < count; i++)
		sum += (double)a[i] * b[i];
	return sum;
}

// The weight of the shared expert for each token, from its raw switch.
static std::vector<float> OpenSwitches(const std::vector<float>& shared)
{
	std::vector<float> open(shared.size());
	for (size_t t = 0; t < shared.size(); t++)
		open[t] = GetSigmoid(shared[t]);
	return open;
}

// How much each token of the block shares, in the same experts, with the tokens the change came from: [count][samples].
// `moved`: expert -> the one whose change it gets, for the control.
static void MatchTokens(const ModelConfig& c, const LeanLayer& lean, LeanShape shape, uint32_t count, const std::vector<uint32_t>& chosen, const std::vector<float>& weights, const std::vector<float>& shared, const float* inputs, const float* sharedInputs, const std::vector<uint32_t>* moved, std::vector<double>& match, Spent* spent)
{
	uint32_t used = c.expertsUsed;
	match.assign((size_t)count * lean.count, 0.0);
	std::vector<double> seen(count, 0.0);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		double* row = match.data() + t * lean.count;
		if (shape == LEAN_PASSED)
			for (uint32_t i = 0; i < used; i++)
			{
				uint32_t slot = (uint32_t)t * used + i, e = moved ? (*moved)[chosen[slot]] : chosen[slot];
				seen[t] += lean.users[e].empty() ? 0.0 : weights[slot];
				for (uint32_t other : lean.users[e])
					row[other / used] += (double)weights[slot] * lean.weights[other] * SumPairs(inputs + (size_t)slot * c.expertWidth, lean.inputs.data() + (size_t)other * c.expertWidth, c.expertWidth);
			}
		for (uint32_t s = 0; s < lean.count; s++)
			row[s] += (double)shared[t] * lean.shared[s] * SumPairs(sharedInputs + (size_t)t * c.sharedWidth, lean.sharedInputs.data() + (size_t)s * c.sharedWidth, c.sharedWidth);
	}
	for (uint32_t t = 0; spent && t < count; t++)
	{
		spent->seen += seen[t];
		spent->all += 1;
	}
}

static void AddLean(const ModelConfig& c, const LeanLayer& lean, LeanShape shape, uint32_t count, const std::vector<double>& match, std::vector<float>& block, Spent* spent)
{
	std::vector<double> change(count, 0.0), whole(count, 0.0);
	#pragma omp parallel for schedule(static)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		std::vector<double> add(c.hidden, 0.0);
		if (shape == LEAN_DIRECTION)
			add.assign(lean.mean.begin(), lean.mean.end());
		else
			for (uint32_t s = 0; s < lean.count; s++)
			{
				double k = match[t * lean.count + s];
				const float* alpha = lean.alpha.data() + (size_t)s * c.hidden;
				#pragma omp simd
				for (uint32_t j = 0; j < c.hidden; j++)
					add[j] += k * alpha[j];
			}
		float* out = block.data() + t * c.hidden;
		for (uint32_t j = 0; j < c.hidden; j++)
		{
			whole[t] += (double)out[j] * out[j];
			change[t] += add[j] * add[j];
			out[j] += (float)add[j];
		}
	}
	for (uint32_t t = 0; spent && t < count; t++)
	{
		spent->change += change[t];
		spent->whole += whole[t];
	}
}

// alpha = dose * (match + ridge)^-1 * missing.
static bool SolveLean(std::vector<double>& match, uint32_t count, uint32_t hidden, double dose, double ridge, const std::vector<double>& missing, std::vector<float>& alpha)
{
	double mean = 0;
	for (uint32_t i = 0; i < count; i++)
		mean += match[(size_t)i * count + i] / count;
	for (uint32_t i = 0; i < count; i++)
		match[(size_t)i * count + i] += ridge * mean + 1e-12;
	for (uint32_t i = 0; i < count; i++)
		for (uint32_t j = 0; j <= i; j++)
		{
			double sum = match[(size_t)i * count + j];
			for (uint32_t k = 0; k < j; k++)
				sum -= match[(size_t)i * count + k] * match[(size_t)j * count + k];
			if (i == j && !(sum > 0))
				return false;
			match[(size_t)i * count + j] = i == j ? std::sqrt(sum) : sum / match[(size_t)j * count + j];
		}
	alpha.resize((size_t)count * hidden);
	const uint32_t PART = 64;
	#pragma omp parallel for schedule(static)
	for (int64_t first = 0; first < (int64_t)hidden; first += PART)
	{
		uint32_t wide = std::min<uint32_t>(PART, hidden - (uint32_t)first);
		std::vector<double> y((size_t)count * wide);
		for (uint32_t i = 0; i < count; i++)
			for (uint32_t j = 0; j < wide; j++)
			{
				double sum = missing[(size_t)i * hidden + first + j];
				for (uint32_t k = 0; k < i; k++)
					sum -= match[(size_t)i * count + k] * y[(size_t)k * wide + j];
				y[(size_t)i * wide + j] = sum / match[(size_t)i * count + i];
			}
		for (uint32_t i = count; i-- > 0;)
			for (uint32_t j = 0; j < wide; j++)
			{
				double sum = y[(size_t)i * wide + j];
				for (uint32_t k = i + 1; k < count; k++)
					sum -= match[(size_t)k * count + i] * y[(size_t)k * wide + j];
				y[(size_t)i * wide + j] = sum / match[(size_t)i * count + i];
				alpha[(size_t)i * hidden + first + j] = (float)(dose * y[(size_t)i * wide + j]);
			}
	}
	return true;
}

enum TrackRole { TRACK_PLAIN, TRACK_TRUTH, TRACK_MAKER, TRACK_USER };

// One text going up the layers. All of them go together, a layer at a time: the model is read once.
struct Track
{
	std::string what;
	uint32_t talk = 0;
	const std::vector<int32_t>* tokens = nullptr;
	int from = -1;       // The track whose state it starts with; it comes earlier in the list.
	uint32_t hidden = 0; // The attention does not see the positions before.
	bool scored = false;
	TrackRole role = TRACK_PLAIN;
	LeanShape shape = LEAN_PASSED;
	double dose = 0;
	bool shuffled = false;
	int maker = -1;      // TRACK_USER: whose change it takes,
	bool elsewhere = false; // in the wrong experts, for the control.
	RunState run;
	std::vector<float> residual;
	LeanLayer lean;      // Of the layer being run.
	double before = 0, after = 0; // What was missing, and what still is with the change.
	Spent spent;
};

// Leans the weights of a layer: the recent part has just gone through its experts without seeing the old one.
static bool MakeLean(const ModelConfig& c, BlockWork& work, Track& maker, const Talk& talk, std::mt19937& random, const std::vector<uint32_t>& chosen, const std::vector<float>& weights, const std::vector<float>& shared)
{
	uint32_t count = work.count, wide = GetWideDim(c);
	LeanLayer& mine = maker.lean;
	bool solved_ = true;
	// What the block should also give so that the residual ends as the teacher's: least squares over the streams it writes to.
	std::vector<double> missing((size_t)count * c.hidden, 0.0);
	std::vector<float> gives((size_t)count * c.streams);
	for (size_t i = 0; i < gives.size(); i++)
		gives[i] = 2.0f * GetSigmoid(work.inject[i] / (float)c.streams);
	double most = 0;
	#pragma omp parallel for schedule(static) reduction(+ : most)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		double total = 0;
		for (uint32_t s = 0; s < c.streams; s++)
		{
			double give = gives[t * c.streams + s];
			size_t at = (size_t)t * wide + (size_t)s * c.hidden;
			total += give * give;
			for (uint32_t j = 0; j < c.hidden; j++)
				missing[t * c.hidden + j] += give * ((double)talk.truth[at + j] - work.residual[at + j] - give * work.block[t * c.hidden + j]);
		}
		for (uint32_t j = 0; j < c.hidden; j++)
		{
			missing[t * c.hidden + j] /= total + 1e-12;
			most += missing[t * c.hidden + j] * missing[t * c.hidden + j];
		}
	}
	maker.before += most;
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
	mine = LeanLayer{};
	mine.count = count;
	std::vector<double> match;
	if (maker.shape == LEAN_DIRECTION)
	{
		mine.mean.assign(c.hidden, 0.0f);
		for (uint32_t t = 0; t < count; t++)
			for (uint32_t j = 0; j < c.hidden; j++)
				mine.mean[j] += (float)(maker.dose * missing[(size_t)t * c.hidden + j] / count);
	}
	else
	{
		mine.users.resize(c.experts);
		for (uint32_t slot = 0; slot < chosen.size(); slot++)
			mine.users[chosen[slot]].push_back(slot);
		mine.weights = weights;
		mine.shared = OpenSwitches(shared);
		mine.inputs = work.gated.x;
		mine.sharedInputs = work.sharedGated.x;
		MatchTokens(c, mine, maker.shape, count, chosen, weights, mine.shared, mine.inputs.data(), mine.sharedInputs.data(), nullptr, match, nullptr);
		std::vector<double> solved = match;
		solved_ = SolveLean(solved, count, c.hidden, maker.dose, 0.1, missing, mine.alpha) && solved_;
	}
	std::vector<float> plain = work.block;
	AddLean(c, mine, maker.shape, count, match, work.block, nullptr);
	double rest = 0;
	if (!maker.shuffled)
		for (size_t i = 0; i < missing.size(); i++)
		{
			double d = missing[i] - ((double)work.block[i] - plain[i]);
			rest += d * d;
		}
	maker.after += rest;
	return solved_;
}

struct Marks
{
	std::vector<double> kl, right; // [end - 1], and the log chance of the true next token.
	std::vector<int> same;         // The most likely token is the teacher's.
};

static Marks CompareScores(const ModelConfig& c, const Talk& talk, const std::vector<float>& scores)
{
	size_t count = talk.end.size() - 1;
	Marks marks;
	marks.kl.resize(count);
	marks.right.resize(count);
	marks.same.resize(count);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		const float* p = talk.scores.data() + (size_t)t * c.vocab;
		const float* q = scores.data() + (size_t)t * c.vocab;
		const float *bestP = std::max_element(p, p + c.vocab), *bestQ = std::max_element(q, q + c.vocab);
		double sumP = 0, sumQ = 0, kl = 0;
		for (uint32_t i = 0; i < c.vocab; i++)
		{
			sumP += std::exp((double)p[i] - *bestP);
			sumQ += std::exp((double)q[i] - *bestQ);
		}
		double logP = std::log(sumP) + *bestP, logQ = std::log(sumQ) + *bestQ;
		for (uint32_t i = 0; i < c.vocab; i++)
		{
			double a = p[i] - logP;
			if (a > -40)
				kl += std::exp(a) * (a - (q[i] - logQ));
		}
		marks.kl[t] = kl;
		marks.right[t] = q[talk.end[t + 1]] - logQ;
		marks.same[t] = bestP - p == bestQ - q;
	}
	return marks;
}

int main(int argc, char** argv)
{
	bool anyShape = argc > 3 && std::string(argv[argc - 1]) == "--any-shape";
	std::string error;
	Model model;
	if (argc < 4 || !OpenModel(argv[1], anyShape, model, error))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	const ModelConfig& c = model.config;
	std::vector<Talk> talks;
	for (int i = 3; i < argc - (anyShape ? 1 : 0); i++)
	{
		talks.emplace_back();
		if (!ReadTalk(argv[i], talks.back()))
			return printf("talk: %s\n", argv[i]), 2;
	}
	FILE* out = fopen(argv[2], "w");
	if (!out)
		return 2;
	double begin = GetSeconds();
	std::vector<Track> tracks;
	auto add = [&](const std::string& what, uint32_t talk, const std::vector<int32_t>& tokens, int from, uint32_t hidden, TrackRole role = TRACK_PLAIN) -> Track&
	{
		tracks.emplace_back();
		Track& track = tracks.back();
		track.what = what;
		track.talk = talk;
		track.tokens = &tokens;
		track.from = from;
		track.hidden = hidden;
		track.role = role;
		return track;
	};
	uint32_t count = (uint32_t)talks.size();
	std::vector<int> ends; // The track of each teacher in the end.
	for (uint32_t i = 0; i < count; i++)
	{
		const Talk& talk = talks[i];
		add("", i, talk.old, -1, 0);
		add("", i, talk.recent, (int)tracks.size() - 1, 0, TRACK_TRUTH);
		add("", i, talk.end, (int)tracks.size() - 1, 0).scored = true;
		ends.push_back((int)tracks.size() - 1);
	}
	const double doses[] = { 0.25, 1 };
	std::vector<std::vector<int>> passed(count); // [talk][dose], the makers.
	for (uint32_t i = 0; i < count; i++)
	{
		const Talk& talk = talks[i];
		uint32_t old = (uint32_t)talk.old.size(), all = old + (uint32_t)talk.recent.size();
		int before = ends[i] - 2, recent = ends[i] - 1; // Where the recent part and the end start.
		auto end = [&](const std::string& what, uint32_t hidden, int maker, double dose, bool elsewhere = false)
		{
			Track& track = add(what, i, talk.end, recent, hidden, maker < 0 ? TRACK_PLAIN : TRACK_USER);
			track.scored = true;
			track.maker = maker;
			track.dose = dose;
			track.elsewhere = elsewhere;
		};
		end("teacher", 0, -1, 0);
		end("window", old, -1, 0);
		for (uint32_t more : { 16u, 64u, 128u })
			if (more < old)
				end("window+" + std::to_string(more), old - more, -1, 0);
		end("nothing", all, -1, 0);
		for (double dose : doses)
			for (int kind = 0; kind < 4; kind++)
			{
				Track& maker = add("", i, talk.recent, before, old, TRACK_MAKER);
				maker.shape = kind == 1 ? LEAN_SHARED : kind == 2 ? LEAN_DIRECTION : LEAN_PASSED;
				maker.dose = dose;
				maker.shuffled = kind == 3;
				int at = (int)tracks.size() - 1;
				const char* names[] = { "passed", "shared", "direction", "passed, shuffled" };
				end(names[kind], old, at, dose);
				if (kind == 0)
				{
					end("passed, elsewhere", old, at, dose, true);
					end("passed, nothing seen", all, at, dose);
					passed[i].push_back(at);
				}
			}
	}
	for (uint32_t i = 0; count > 1 && i < count; i++)
		for (size_t d = 0; d < 2; d++)
			for (bool harm : { false, true }) // Harm: everything seen, and the change of another talk.
			{
				Track& track = add(harm ? "harm" : "passed, other talk", i, talks[i].end, ends[i] - 1, harm ? 0 : (uint32_t)talks[i].old.size(), TRACK_USER);
				track.scored = true;
				track.maker = passed[(i + 1) % count][d];
				track.dose = doses[d];
			}

	RunState blank;
	StartRun(blank, model, STORAGE_DECODE, 1 << 16);
	std::vector<LinearState> zero(c.layers);
	std::swap(zero, blank.linear); // The tracks take theirs at each layer.
	std::mt19937 random(7);
	std::vector<uint32_t> moved(c.experts);
	std::iota(moved.begin(), moved.end(), 0u);
	std::shuffle(moved.begin(), moved.end(), random);
	uint32_t wide = GetWideDim(c);
	size_t total = 0;
	for (Track& track : tracks)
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
	BlockWork work;
	bool ok = true;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const WeightView* views[3] = { &model.layers[i].expertGate, &model.layers[i].expertUp, &model.layers[i].expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		for (Track& track : tracks)
		{
			RunState& run = track.run;
			Talk& talk = talks[track.talk];
			const Track* from = track.from < 0 ? nullptr : &tracks[track.from];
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
			work.expertsDone = nullptr;
			if (track.role == TRACK_MAKER)
				work.expertsDone = [&](uint32_t, const std::vector<uint32_t>& chosen, const std::vector<float>& weights, const std::vector<float>& shared) { ok = MakeLean(c, work, track, talk, random, chosen, weights, shared) && ok; };
			else if (track.role == TRACK_USER)
				work.expertsDone = [&](uint32_t, const std::vector<uint32_t>& chosen, const std::vector<float>& weights, const std::vector<float>& shared)
				{
					const Track& maker = tracks[track.maker];
					std::vector<double> match;
					if (maker.shape != LEAN_DIRECTION)
						MatchTokens(c, maker.lean, maker.shape, work.count, chosen, weights, OpenSwitches(shared), work.gated.x.data(), work.sharedGated.x.data(), track.elsewhere ? &moved : nullptr, match, &track.spent);
					AddLean(c, maker.lean, maker.shape, work.count, match, work.block, &track.spent);
				};
			if (!RunLayerBlock(run, work, i, track.tokens->data(), nullptr, error))
				return printf("run: %s\n", error.c_str()), 1;
			std::swap(work.residual, track.residual);
			if (track.role == TRACK_TRUTH)
				talk.truth = track.residual;
		}
		for (Track& track : tracks)
		{
			track.run.linear[i] = LinearState{};
			track.run.attention[i] = AttentionState{};
			track.lean = LeanLayer{};
		}
		printf("layer %u, %.1f s\n", i, GetSeconds() - begin);
		fflush(stdout);
	}
	work.expertsDone = nullptr;

	bool sane = true;
	for (size_t at = 0; at < tracks.size(); at++)
	{
		Track& track = tracks[at];
		Talk& talk = talks[track.talk];
		if (!track.scored)
			continue;
		work.count = (uint32_t)track.tokens->size();
		work.residual = std::move(track.residual);
		std::vector<std::vector<float>> scores;
		ScoreBlock(work, model.headMix, { model.output }, 0, scores);
		if (track.what.empty())
		{
			talk.scores = std::move(scores[0]);
			if (anyShape) // The tracks against the engine: the same text in one go.
			{
				std::vector<int32_t> whole = talk.old;
				whole.insert(whole.end(), talk.recent.begin(), talk.recent.end());
				uint32_t skip = (uint32_t)whole.size();
				whole.insert(whole.end(), talk.end.begin(), talk.end.end());
				RunState run;
				BlockWork plain;
				std::vector<float> logits;
				StartRun(run, model, STORAGE_DECODE, (uint32_t)whole.size() + 1);
				sane = RunBlock(run, plain, whole.data(), (uint32_t)whole.size(), skip, &logits, nullptr, nullptr, error) && logits == talk.scores && sane;
			}
			continue;
		}
		Marks marks = CompareScores(c, talk, scores[0]);
		double left = 0;
		if (track.maker >= 0 && tracks[track.maker].before > 0)
			left = tracks[track.maker].after / tracks[track.maker].before;
		if (track.what == "teacher")
			sane = sane && scores[0] == talk.scores;
		const Spent& spent = track.spent;
		fprintf(out, "{\"what\":\"%s\",\"talk\":\"%s\",\"dose\":%g,\"left\":%.4f,\"size\":%.5f,\"seen\":%.4f,\"kl\":[", track.what.c_str(), talk.name.c_str(), track.dose, left, spent.whole > 0 ? std::sqrt(spent.change / spent.whole) : 0, spent.all > 0 ? spent.seen / spent.all : 0);
		for (size_t t = 0; t < marks.kl.size(); t++)
			fprintf(out, "%s%.6f", t ? "," : "", marks.kl[t]);
		fprintf(out, "],\"right\":[");
		for (size_t t = 0; t < marks.right.size(); t++)
			fprintf(out, "%s%.5f", t ? "," : "", marks.right[t]);
		fprintf(out, "],\"same\":[");
		for (size_t t = 0; t < marks.same.size(); t++)
			fprintf(out, "%s%d", t ? "," : "", marks.same[t]);
		fprintf(out, "],\"fact\":[");
		for (size_t t = 1; t < talk.fact.size(); t++)
			fprintf(out, "%s%d", t > 1 ? "," : "", talk.fact[t]);
		fprintf(out, "]}\n");
	}
	fclose(out);
	printf("done %.1f s, teacher against itself: %s, solved: %s\n", GetSeconds() - begin, sane ? "equal" : "DIFFERENT", ok ? "all" : "NOT ALL");
	return sane && ok ? 0 : 1;
}
