#pragma once
// Context injection. The engine holds a conversation; what that conversation changes in its answers becomes a small change of a few
// output matrices; the engine starts again empty, with that change plugged in, and answers as if it still held the conversation.
//
// The probes are questions about the conversation with their answers. Each one is read twice: by the teacher, after the conversation,
// and by the student, from an empty state. At each place (attn_output or ssm_out of a layer, or the shared ffn_down) the student's row x
// that enters the matrix should give what is missing, d:
//     state: the difference of the residual between the two, seen through the way back of the block (what the Pulse uses, word by word)
//     heads: what the heads of that layer would have brought from the conversation
//     change = min |change x - d|^2 + ridge |change|^2 + |change n|^2, of rank R, n: rows of unrelated text
//     K = A A^T, A the rows (weighted);  alpha = (K + ridge)^-1 T;  whole = alpha^T A;  rank R: its part along the first R
//     eigenvectors of T^T K (K + ridge)^-1 T, which is [D X^T C^-1/2]_R C^-1/2
// From the lowest place to the highest, each with the ones below already in. A row that teaches is carried up with the change made
// without its own wording (`cross`), so the places above see what a new question would leave missing, and not a gap already closed.
//
// The file has the two factors of each place in 16 bits and nothing of the words. The GGUF is not written: the change is added to what the
// matrix gives, which is the same as adding it to the matrix. Without the hook the bits are those of the engine alone.

#include <fstream>

#include "../../pulse_language/src/PulseDemiurge.h"
#include "ModelMark.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "Predict.h"
#include "Route.h"
#include "Together.h"

constexpr uint32_t INJECT_FOLDS = 4;
constexpr uint32_t INJECT_SPARE = 16;  // Directions beyond the rank, while looking for them.
constexpr uint32_t INJECT_TURNS = 30;
constexpr double INJECT_ASKED = 0.25;  // Weight of a word of the question. A word of the answer: 1.
constexpr double INJECT_LEAST = 0.2;   // With weights by KL: of an answer word the conversation does not change,
constexpr double INJECT_MOST = 4;      // and the most that the KL adds.
constexpr double INJECT_RIDGES[] = { 0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10 }; // Over the mean of the diagonal.

enum InjectKind { INJECT_ATTENTION, INJECT_LINEAR, INJECT_SHARED, INJECT_KINDS };
inline constexpr const char* INJECT_NAMES[INJECT_KINDS] = { "attn", "ssm", "shared" };

struct InjectPlace // change = up^T read
{
	uint32_t layer = 0;
	InjectKind kind = INJECT_ATTENTION;
	uint32_t rank = 0, width = 0, hidden = 0;
	std::vector<float> up;   // [rank][hidden]
	std::vector<float> read; // [rank][width]
	double pushed = 0, size = 0; // Sums over the words: |what it added to the streams|^2 and |streams|^2.
};

struct Inject
{
	std::vector<InjectPlace> places; // By layer; the block of a layer before its shared expert.
};

enum ProbeKind { PROBE_FIT, PROBE_GUARD, PROBE_CHECK, PROBE_LEAK, PROBE_KINDS };
inline constexpr const char* PROBE_NAMES[PROBE_KINDS] = { "fit", "guard", "check", "leak" };

struct InjectProbe
{
	ProbeKind kind = PROBE_FIT; // check and leak only measure.
	uint32_t fold = 0;          // The wordings of one fact have different ones.
	uint32_t start = 0;         // The rows before it are equal in every probe and are asked for no change.
	uint32_t from = 0;          // The scores of this one give the first word of the answer.
	std::vector<int32_t> tokens;
	std::vector<double> weights;          // [tokens]
	std::vector<float> truth, plain, now; // Scores from `from` on: the teacher, the student without and with the change.
};

struct InjectOptions
{
	uint32_t rank = 16;
	uint32_t first = 19;    // Layer.
	bool kinds[INJECT_KINDS] = { true, false, false };
	bool state = true;      // False: what the heads would bring; only for attention.
	bool cross = true;
	bool byKl = true;       // Weights of the answer words.
	double ridge = 0;       // Over the mean of the diagonal. 0: chosen by leaving a wording out.
	double guard = 1;       // All the unrelated rows together, over all the ones that teach.
};

struct InjectSolve // What was measured at one place.
{
	uint32_t layer = 0;
	InjectKind kind = INJECT_ATTENTION;
	uint32_t rows = 0;
	double ridge = 0, left = 0;          // Share still missing in the wording left out.
	double fit = 0, check = 0, push = 0; // Share given back on the answers; and the push on them, over the streams.
	double cut = 0;                      // Distance between the factors in 16 bits and the math, over its size.
};

struct InjectReport
{
	std::vector<InjectSolve> solves;
	double klPlain = 0, klNow = 0, rightPlain = 0, rightNow = 0, rightTruth = 0, moved = 0; // On check and, `moved`, on leak.
	uint32_t checks = 0, leaks = 0; // Words.
};

// Rows of `rows` [count][wide] made perpendicular and of size one.
inline void SetPerpendicular(std::vector<double>& rows, uint32_t count, uint32_t wide)
{
	for (uint32_t i = 0; i < count; i++)
	{
		double* mine = rows.data() + (size_t)i * wide;
		for (int turn = 0; turn < 2; turn++)
			for (uint32_t k = 0; k < i; k++)
			{
				const double* other = rows.data() + (size_t)k * wide;
				double along = 0;
				#pragma omp simd reduction(+ : along)
				for (uint32_t j = 0; j < wide; j++)
					along += mine[j] * other[j];
				#pragma omp simd
				for (uint32_t j = 0; j < wide; j++)
					mine[j] -= along * other[j];
			}
		double size = 0;
		for (uint32_t j = 0; j < wide; j++)
			size += mine[j] * mine[j];
		size = size > 1e-300 ? 1 / std::sqrt(size) : 0;
		for (uint32_t j = 0; j < wide; j++)
			mine[j] *= size;
	}
}

// Eigenvectors, in the rows of `turns`, of a small symmetric matrix, the largest value first (Jacobi).
inline void SplitMatrix(std::vector<double> matrix, uint32_t count, std::vector<double>& turns)
{
	turns.assign((size_t)count * count, 0.0);
	for (uint32_t i = 0; i < count; i++)
		turns[(size_t)i * count + i] = 1;
	for (int round = 0; round < 60; round++)
	{
		double off = 0, all = 0;
		for (uint32_t i = 0; i < count; i++)
			for (uint32_t j = 0; j < count; j++)
				(i == j ? all : off) += matrix[(size_t)i * count + j] * matrix[(size_t)i * count + j];
		if (off <= 1e-24 * all)
			break;
		for (uint32_t p = 0; p < count; p++)
			for (uint32_t q = p + 1; q < count; q++)
			{
				double apq = matrix[(size_t)p * count + q];
				if (apq == 0)
					continue;
				double theta = (matrix[(size_t)q * count + q] - matrix[(size_t)p * count + p]) / (2 * apq);
				double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1)), cs = 1 / std::sqrt(t * t + 1), sn = t * cs;
				for (uint32_t k = 0; k < count; k++)
				{
					double a = matrix[(size_t)k * count + p], b = matrix[(size_t)k * count + q];
					matrix[(size_t)k * count + p] = cs * a - sn * b;
					matrix[(size_t)k * count + q] = sn * a + cs * b;
				}
				for (uint32_t k = 0; k < count; k++)
				{
					double a = matrix[(size_t)p * count + k], b = matrix[(size_t)q * count + k];
					matrix[(size_t)p * count + k] = cs * a - sn * b;
					matrix[(size_t)q * count + k] = sn * a + cs * b;
					a = turns[(size_t)p * count + k], b = turns[(size_t)q * count + k];
					turns[(size_t)p * count + k] = cs * a - sn * b;
					turns[(size_t)q * count + k] = sn * a + cs * b;
				}
			}
	}
	std::vector<uint32_t> order(count);
	std::iota(order.begin(), order.end(), 0u);
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return matrix[(size_t)a * count + a] > matrix[(size_t)b * count + b]; });
	std::vector<double> sorted(turns.size());
	for (uint32_t i = 0; i < count; i++)
		std::copy_n(turns.data() + (size_t)order[i] * count, count, sorted.data() + (size_t)i * count);
	turns = std::move(sorted);
}

// out [a][wide] = left [a][b] * right [b][wide]
template <class Left, class Right>
inline void MultiplyRows(const Left* left, uint32_t a, uint32_t b, const Right* right, uint32_t wide, std::vector<double>& out)
{
	out.assign((size_t)a * wide, 0.0);
	#pragma omp parallel for schedule(static)
	for (int64_t i = 0; i < (int64_t)a; i++)
	{
		double* row = out.data() + i * wide;
		for (uint32_t k = 0; k < b; k++)
		{
			double times = left[i * b + k];
			const Right* other = right + (size_t)k * wide;
			#pragma omp simd
			for (uint32_t j = 0; j < wide; j++)
				row[j] += times * other[j];
		}
	}
}

template <class Value>
inline std::vector<double> SwapSides(const Value* rows, uint32_t count, uint32_t wide)
{
	std::vector<double> out((size_t)count * wide);
	#pragma omp parallel for schedule(static)
	for (int64_t j = 0; j < (int64_t)wide; j++)
		for (uint32_t i = 0; i < count; i++)
			out[j * count + i] = rows[(size_t)i * wide + j];
	return out;
}

// (K + ridge)^-1 T for the rows `in` only: [in.size()][wide].
inline bool SolvePart(const std::vector<double>& match, uint32_t count, const std::vector<uint32_t>& in, double ridge, const std::vector<double>& wishes, uint32_t wide, std::vector<double>& solved)
{
	uint32_t size = (uint32_t)in.size();
	std::vector<double> part((size_t)size * size);
	solved.resize((size_t)size * wide);
	for (uint32_t a = 0; a < size; a++)
	{
		for (uint32_t b = 0; b < size; b++)
			part[(size_t)a * size + b] = match[(size_t)in[a] * count + in[b]];
		part[(size_t)a * size + a] += ridge;
		std::copy_n(wishes.data() + (size_t)in[a] * wide, wide, solved.data() + (size_t)a * wide);
	}
	if (!FactorRoute(part, size))
		return false;
	SolveRoute(part, size, solved, wide);
	return true;
}

inline void SplitFolds(const std::vector<uint32_t>& folds, uint32_t fold, std::vector<uint32_t>& in, std::vector<uint32_t>& out)
{
	in.clear();
	out.clear();
	for (uint32_t i = 0; i < folds.size(); i++)
		(folds[i] == fold ? out : in).push_back(i);
}

// What the rows `in`, solved, give to the rows `out`: [out.size()][wide].
inline void GivePart(const std::vector<double>& match, uint32_t count, const std::vector<uint32_t>& in, const std::vector<uint32_t>& out, const std::vector<double>& solved, uint32_t wide, std::vector<double>& give)
{
	std::vector<double> near(out.size() * in.size());
	for (size_t a = 0; a < out.size(); a++)
		for (size_t b = 0; b < in.size(); b++)
			near[a * in.size() + b] = match[(size_t)out[a] * count + in[b]];
	MultiplyRows(near.data(), (uint32_t)out.size(), (uint32_t)in.size(), solved.data(), wide, give);
}

struct InjectRows // Of one place: what teaches, already times the root of its weight.
{
	uint32_t count = 0, width = 0, hidden = 0;
	std::vector<float> x;       // [count][width]
	std::vector<double> wishes; // [count][hidden]
	std::vector<uint32_t> folds;
};

inline double ChooseRidge(const InjectRows& rows, const std::vector<double>& match, double mean, double& left)
{
	const uint32_t SHORT = 48; // The wishes seen from this many drawn directions.
	std::mt19937 random(5);
	std::normal_distribution<double> draw;
	std::vector<double> seen((size_t)rows.hidden * SHORT), small;
	for (double& value : seen)
		value = draw(random);
	MultiplyRows(rows.wishes.data(), rows.count, rows.hidden, seen.data(), SHORT, small);
	double best = 1;
	left = INFINITY;
	for (double ridge : INJECT_RIDGES)
	{
		double missed = 0, whole = 0;
		bool good = true;
		for (uint32_t fold = 0; fold < INJECT_FOLDS && good; fold++)
		{
			std::vector<uint32_t> in, out;
			std::vector<double> solved, give;
			SplitFolds(rows.folds, fold, in, out);
			if (in.empty() || out.empty())
				continue;
			good = SolvePart(match, rows.count, in, ridge * mean, small, SHORT, solved);
			if (!good)
				break;
			GivePart(match, rows.count, in, out, solved, SHORT, give);
			for (size_t a = 0; a < out.size(); a++)
				for (uint32_t j = 0; j < SHORT; j++)
				{
					double wish = small[(size_t)out[a] * SHORT + j], gap = wish - give[a * SHORT + j];
					missed += gap * gap;
					whole += wish * wish;
				}
		}
		if (good && whole > 0 && missed / whole < left)
		{
			left = missed / whole;
			best = ridge;
		}
	}
	return best;
}

// The first eigenvectors of T^T K alpha, [rank][hidden], by turning a few directions through it again and again.
inline void FindDirections(const InjectRows& rows, const std::vector<double>& match, const std::vector<double>& alpha, uint32_t rank, std::vector<double>& axes)
{
	uint32_t count = rows.count, hidden = rows.hidden, many = std::min({ rank + INJECT_SPARE, count, hidden });
	std::mt19937 random(9);
	std::normal_distribution<double> draw;
	std::vector<double> a, b, sides = SwapSides(rows.wishes.data(), count, hidden);
	axes.resize((size_t)many * hidden);
	for (double& value : axes)
		value = draw(random);
	SetPerpendicular(axes, many, hidden);
	auto pass = [&] // axes [many][hidden] -> the matrix times each, in a [hidden][many]
	{
		std::vector<double> turned = SwapSides(axes.data(), many, hidden);
		MultiplyRows(alpha.data(), count, hidden, turned.data(), many, a);
		MultiplyRows(match.data(), count, count, a.data(), many, b);
		MultiplyRows(sides.data(), hidden, count, b.data(), many, a);
	};
	for (uint32_t turn = 0; turn < INJECT_TURNS; turn++)
	{
		pass();
		axes = SwapSides(a.data(), hidden, many);
		SetPerpendicular(axes, many, hidden);
	}
	pass();
	std::vector<double> small, turns, sorted;
	MultiplyRows(axes.data(), many, hidden, a.data(), many, small);
	for (uint32_t i = 0; i < many; i++)
		for (uint32_t j = 0; j < i; j++)
			small[(size_t)i * many + j] = small[(size_t)j * many + i] = (small[(size_t)i * many + j] + small[(size_t)j * many + i]) / 2;
	SplitMatrix(small, many, turns);
	MultiplyRows(turns.data(), many, many, axes.data(), hidden, sorted);
	axes = std::move(sorted);
	axes.resize((size_t)std::min(rank, many) * hidden);
}

// Each row as a scale and 16-bit floats, and back: what the file holds.
inline void PackRow(const float* row, uint32_t count, float& scale, uint16_t* halves)
{
	scale = 0;
	for (uint32_t i = 0; i < count; i++)
		scale = std::max(scale, std::fabs(row[i]));
	for (uint32_t i = 0; i < count; i++)
		halves[i] = scale > 0 ? (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(row[i] / scale), _MM_FROUND_TO_NEAREST_INT)) : 0;
}

inline void UnpackRow(float scale, const uint16_t* halves, uint32_t count, float* row)
{
	for (uint32_t i = 0; i < count; i++)
		row[i] = scale * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(halves[i])));
}

inline void RoundRows(std::vector<float>& rows, uint32_t wide)
{
	std::vector<uint16_t> halves(wide);
	float scale;
	for (size_t at = 0; at + wide <= rows.size(); at += wide)
	{
		PackRow(rows.data() + at, wide, scale, halves.data());
		UnpackRow(scale, halves.data(), wide, rows.data() + at);
	}
}

// What the change of `place` gives to one row.
inline void GiveChange(const InjectPlace& place, const float* x, float* give)
{
	std::fill_n(give, place.hidden, 0.0f);
	for (uint32_t r = 0; r < place.rank; r++)
	{
		float times = (float)DotRows(place.read.data() + (size_t)r * place.width, x, place.width);
		const float* up = place.up.data() + (size_t)r * place.hidden;
		#pragma omp simd
		for (uint32_t i = 0; i < place.hidden; i++)
			give[i] += times * up[i];
	}
}

// `folded` gets, for each row, what the change made without its fold gives: [count][hidden], still times the root of the weight.
inline bool SolvePlace(const InjectRows& rows, const InjectOptions& options, InjectPlace& place, InjectSolve& solve, std::vector<float>* folded, std::string& error)
{
	uint32_t count = rows.count, hidden = rows.hidden, width = rows.width;
	std::vector<double> match((size_t)count * count), alpha, axes;
	#pragma omp parallel for schedule(dynamic, 8)
	for (int64_t i = 0; i < (int64_t)count; i++)
		for (uint32_t j = 0; j <= i; j++)
			match[i * count + j] = match[(size_t)j * count + i] = DotRows(rows.x.data() + i * width, rows.x.data() + (size_t)j * width, width);
	double mean = 0;
	for (uint32_t i = 0; i < count; i++)
		mean += match[(size_t)i * count + i] / count;
	solve.rows = count;
	solve.ridge = options.ridge > 0 ? options.ridge : ChooseRidge(rows, match, mean, solve.left);
	std::vector<uint32_t> all(count);
	std::iota(all.begin(), all.end(), 0u);
	if (!(mean > 0) || !SolvePart(match, count, all, solve.ridge * mean, rows.wishes, hidden, alpha))
	{
		error = "no solution at layer " + std::to_string(place.layer);
		return false;
	}
	FindDirections(rows, match, alpha, options.rank, axes);
	place.rank = (uint32_t)(axes.size() / hidden);
	place.width = width;
	place.hidden = hidden;
	std::vector<double> turned = SwapSides(axes.data(), place.rank, hidden), along, read;
	MultiplyRows(alpha.data(), count, hidden, turned.data(), place.rank, along); // [count][rank]
	std::vector<double> sides = SwapSides(along.data(), count, place.rank);
	MultiplyRows(sides.data(), place.rank, count, rows.x.data(), width, read);
	place.up.assign(axes.begin(), axes.end());
	place.read.assign(read.begin(), read.end());
	RoundRows(place.up, hidden);
	RoundRows(place.read, width);
	// The factors in 16 bits against the math, on the rows that teach.
	std::vector<double> near, exact;
	MultiplyRows(match.data(), count, count, along.data(), place.rank, near);
	MultiplyRows(near.data(), count, place.rank, axes.data(), hidden, exact);
	double gap = 0, whole = 0;
	#pragma omp parallel for schedule(static) reduction(+ : gap, whole)
	for (int64_t i = 0; i < (int64_t)count; i++)
	{
		std::vector<float> give(hidden);
		GiveChange(place, rows.x.data() + i * width, give.data());
		for (uint32_t j = 0; j < hidden; j++)
		{
			double value = exact[i * hidden + j], away = give[j] - value;
			gap += away * away;
			whole += value * value;
		}
	}
	solve.cut = whole > 0 ? std::sqrt(gap / whole) : 0;
	if (!folded)
		return true;
	folded->assign((size_t)count * hidden, 0.0f);
	for (uint32_t fold = 0; fold < INJECT_FOLDS; fold++)
	{
		std::vector<uint32_t> in, out;
		std::vector<double> solved, give, seen, cut;
		SplitFolds(rows.folds, fold, in, out);
		if (in.empty() || out.empty())
			continue;
		if (!SolvePart(match, count, in, solve.ridge * mean, rows.wishes, hidden, solved))
		{
			error = "no solution at layer " + std::to_string(place.layer);
			return false;
		}
		MultiplyRows(solved.data(), (uint32_t)in.size(), hidden, turned.data(), place.rank, seen);
		GivePart(match, count, in, out, seen, place.rank, give);
		MultiplyRows(give.data(), (uint32_t)out.size(), place.rank, axes.data(), hidden, cut);
		for (size_t a = 0; a < out.size(); a++)
			std::copy_n(cut.begin() + a * hidden, hidden, folded->begin() + (size_t)out[a] * hidden);
	}
	return true;
}

inline InjectPlace* FindPlace(Inject* inject, uint32_t layer, bool shared)
{
	for (size_t i = 0; inject && i < inject->places.size(); i++)
		if (inject->places[i].layer == layer && (inject->places[i].kind == INJECT_SHARED) == shared)
			return &inject->places[i];
	return nullptr;
}

// block += change x. shares: null, or the switch of the shared expert before its sigmoid, one a token.
inline void AddInject(InjectPlace& place, BlockWork& work, const std::vector<float>& x, const float* shares)
{
	const ModelConfig& c = *work.config;
	double pushed = 0, size = 0;
	#pragma omp parallel for schedule(static) reduction(+ : pushed, size)
	for (int64_t t = 0; t < (int64_t)work.count; t++)
	{
		std::vector<float> give(place.hidden);
		GiveChange(place, x.data() + t * place.width, give.data());
		float share = shares ? GetSigmoid(shares[t]) : 1.0f;
		float* block = work.block.data() + t * place.hidden;
		for (uint32_t i = 0; i < place.hidden; i++)
			block[i] += give[i] *= share;
		double mine = DotRows(give.data(), give.data(), place.hidden);
		for (uint32_t s = 0; s < c.streams; s++)
		{
			double way = 2.0f * GetSigmoid(work.inject[t * c.streams + s] / (float)c.streams);
			pushed += way * way * mine;
		}
		const float* residual = work.residual.data() + t * GetWideDim(c);
		size += DotRows(residual, residual, GetWideDim(c));
	}
	place.pushed += pushed;
	place.size += size;
}

// For BlockWork::blockDone and expertsDone.
inline void InjectBlock(Inject& inject, BlockWork& work, uint32_t layer)
{
	if (InjectPlace* place = FindPlace(&inject, layer, false))
		AddInject(*place, work, work.read.x, nullptr);
}

inline void InjectShared(Inject& inject, BlockWork& work, uint32_t layer, const std::vector<float>& shared)
{
	if (InjectPlace* place = FindPlace(&inject, layer, true))
		AddInject(*place, work, work.sharedGated.x, shared.data());
}

struct InjectClimb // One probe going up the layers.
{
	uint32_t probe = 0;
	bool teacher = false, plain = false; // Neither: the student with the change.
	uint32_t twin = 0; // Its teacher, in the list. The climbs of one probe come together.
	std::vector<float> residual;
	std::vector<float> x, gives, wish, away; // At the place being solved: [count][width], [count][streams] with the share in, [count][hidden], [count] |streams|^2.
};

inline double GetScoresKl(const float* truth, const float* mine, uint32_t vocab)
{
	float bestT = *std::max_element(truth, truth + vocab), bestM = *std::max_element(mine, mine + vocab);
	double sumT = 0, sumM = 0, kl = 0;
	for (uint32_t v = 0; v < vocab; v++)
	{
		sumT += std::exp((double)truth[v] - bestT);
		sumM += std::exp((double)mine[v] - bestM);
	}
	double logT = std::log(sumT), logM = std::log(sumM);
	for (uint32_t v = 0; v < vocab; v++)
	{
		double a = (double)truth[v] - bestT - logT, b = (double)mine[v] - bestM - logM;
		kl += std::exp(a) * (a - b);
	}
	return std::max(0.0, kl);
}

// All the climbs through all the layers. `solving` null: no change is made. `scored` gets each probe with its scores, which leave after it.
inline bool ClimbLayers(RunState& lived, Inject* old, std::vector<InjectProbe>& probes, const InjectOptions& options, std::vector<InjectClimb>& climbs, Inject* solving, InjectReport* report, const std::function<void(InjectProbe&)>& scored, std::string& error)
{
	const Model& model = *lived.model;
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c), hidden = c.hidden, held = lived.position;
	RunState blank, run;
	StartRun(blank, model, lived.storage, lived.maxContext);
	run = blank;
	BlockWork work, joint, again;
	for (InjectClimb& climb : climbs)
	{
		const std::vector<int32_t>& tokens = probes[climb.probe].tokens;
		climb.residual.resize(tokens.size() * wide);
		for (size_t t = 0; t < tokens.size(); t++)
			for (uint32_t s = 0; s < c.streams; s++)
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), hidden, climb.residual.data() + t * wide + (size_t)s * hidden);
	}
	FetchCommon(model, -1);
	auto isStudent = [](const InjectClimb& climb) { return !climb.teacher && !climb.plain; };
	auto measureSize = [&](InjectClimb& climb, const std::vector<float>& residual)
	{
		climb.away.resize(residual.size() / wide);
		for (size_t t = 0; t < climb.away.size(); t++)
			climb.away[t] = (float)DotRows(residual.data() + t * wide, residual.data() + t * wide, wide);
	};
	// The wish of a block, from the streams of the two after it: sum of way * gap / sum of way^2.
	auto wishState = [&](InjectClimb& climb)
	{
		const InjectClimb& teacher = climbs[climb.twin];
		size_t count = climb.residual.size() / wide;
		climb.wish.assign(count * hidden, 0.0f);
		#pragma omp parallel for schedule(static)
		for (int64_t t = 0; t < (int64_t)count; t++)
		{
			double ways = 0;
			for (uint32_t s = 0; s < c.streams; s++)
				ways += (double)climb.gives[t * c.streams + s] * climb.gives[t * c.streams + s];
			for (uint32_t s = 0; s < c.streams && ways > 0; s++)
			{
				float way = (float)(climb.gives[t * c.streams + s] / ways);
				size_t at = t * wide + (size_t)s * hidden;
				for (uint32_t i = 0; i < hidden; i++)
					climb.wish[t * hidden + i] += way * (teacher.residual[at + i] - climb.residual[at + i]);
			}
		}
	};
	auto sumWays = [&](const InjectClimb& climb, size_t t)
	{
		double ways = 0;
		for (uint32_t s = 0; s < c.streams; s++)
			ways += (double)climb.gives[t * c.streams + s] * climb.gives[t * c.streams + s];
		return ways;
	};

	// Solves a place from what the students have there and adds the change to them.
	auto solvePlace = [&](uint32_t layer, InjectKind kind)
	{
		InjectRows rows;
		rows.hidden = hidden;
		std::vector<std::pair<uint32_t, uint32_t>> from; // Climb and token of each row.
		std::vector<double> weights;
		std::vector<size_t> firstRow(climbs.size(), SIZE_MAX);
		double taught = 0, guarded = 0;
		for (uint32_t k = 0; k < climbs.size(); k++)
		{
			const InjectProbe& probe = probes[climbs[k].probe];
			if (!isStudent(climbs[k]) || (probe.kind != PROBE_FIT && probe.kind != PROBE_GUARD))
				continue;
			rows.width = (uint32_t)(climbs[k].x.size() / probe.tokens.size());
			firstRow[k] = from.size();
			for (uint32_t t = 0; t < probe.tokens.size(); t++)
			{
				double weight = climbs[k].away[t] > 0 ? probe.weights[t] * sumWays(climbs[k], t) / climbs[k].away[t] : 0;
				(probe.kind == PROBE_FIT && t >= probe.start ? taught : guarded) += weight;
				from.push_back({ k, t });
				weights.push_back(weight);
			}
		}
		rows.count = (uint32_t)from.size();
		rows.x.resize((size_t)rows.count * rows.width);
		rows.wishes.assign((size_t)rows.count * hidden, 0.0);
		rows.folds.resize(rows.count);
		if (!(taught > 0))
		{
			error = "nothing to learn from";
			return false;
		}
		std::vector<double> roots(rows.count);
		#pragma omp parallel for schedule(static)
		for (int64_t i = 0; i < (int64_t)rows.count; i++)
		{
			const InjectClimb& climb = climbs[from[i].first];
			const InjectProbe& probe = probes[climb.probe];
			uint32_t t = from[i].second;
			bool teaches = probe.kind == PROBE_FIT && t >= probe.start;
			roots[i] = std::sqrt(weights[i] / taught * rows.count * (teaches ? 1 : options.guard * taught / guarded));
			rows.folds[i] = probe.fold % INJECT_FOLDS;
			for (uint32_t j = 0; j < rows.width; j++)
				rows.x[i * rows.width + j] = (float)(roots[i] * climb.x[(size_t)t * rows.width + j]);
			for (uint32_t j = 0; teaches && j < hidden; j++)
				rows.wishes[i * hidden + j] = roots[i] * climb.wish[(size_t)t * hidden + j];
		}
		InjectPlace place;
		InjectSolve solve;
		std::vector<float> folded;
		place.layer = solve.layer = layer;
		place.kind = solve.kind = kind;
		if (!SolvePlace(rows, options, place, solve, options.cross ? &folded : nullptr, error))
			return false;
		double askedFit = 0, missedFit = 0, askedCheck = 0, missedCheck = 0, pushed = 0, size = 0;
		for (uint32_t k = 0; k < climbs.size(); k++)
		{
			InjectClimb& climb = climbs[k];
			const InjectProbe& probe = probes[climb.probe];
			if (!isStudent(climb))
				continue;
			#pragma omp parallel for schedule(static) reduction(+ : pushed, size, askedFit, missedFit, askedCheck, missedCheck)
			for (int64_t t = 0; t < (int64_t)probe.tokens.size(); t++)
			{
				std::vector<float> give(hidden);
				size_t row = firstRow[k] == SIZE_MAX ? SIZE_MAX : firstRow[k] + t;
				if (options.cross && row != SIZE_MAX && roots[row] > 0)
				{
					for (uint32_t j = 0; j < hidden; j++)
						give[j] = (float)(folded[row * hidden + j] / roots[row]);
				}
				else
					GiveChange(place, climb.x.data() + t * place.width, give.data());
				for (uint32_t s = 0; s < c.streams; s++)
				{
					float way = climb.gives[t * c.streams + s];
					float* residual = climb.residual.data() + t * wide + (size_t)s * hidden;
					for (uint32_t j = 0; j < hidden; j++)
						residual[j] += way * give[j];
				}
				bool checks = probe.kind == PROBE_CHECK;
				if ((probe.kind != PROBE_FIT && !checks) || t < probe.from || t + 1 >= (int64_t)probe.tokens.size() || !(climb.away[t] > 0))
					continue;
				double wish = 0, gap = 0, scale = sumWays(climb, t) / climb.away[t];
				for (uint32_t j = 0; j < hidden; j++)
				{
					double d = climb.wish[t * hidden + j], away = d - give[j];
					wish += d * d;
					gap += away * away;
				}
				(checks ? askedCheck : askedFit) += wish * scale;
				(checks ? missedCheck : missedFit) += gap * scale;
				pushed += DotRows(give.data(), give.data(), hidden) * scale;
				size += 1;
			}
		}
		solve.fit = askedFit > 0 ? 1 - missedFit / askedFit : 0;
		solve.check = askedCheck > 0 ? 1 - missedCheck / askedCheck : 0;
		solve.push = size > 0 ? std::sqrt(pushed / size) : 0;
		report->solves.push_back(solve);
		solving->places.push_back(std::move(place));
		return true;
	};

	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		const WeightView* views[3] = { &layer.expertGate, &layer.expertUp, &layer.expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		bool open = solving && i >= options.first;
		bool block = open && (layer.linear ? options.kinds[INJECT_LINEAR] && i > 0 && !model.layers[i - 1].linear : options.kinds[INJECT_ATTENTION]);
		bool shared = open && !layer.linear && options.kinds[INJECT_SHARED];
		bool heads = !options.state && !layer.linear;
		for (int turn = 0; turn < 2; turn++) // The teachers first.
			for (InjectClimb& climb : climbs)
			{
				if (climb.teacher != (turn == 0))
					continue;
				const InjectProbe& probe = probes[climb.probe];
				const RunState& start = climb.teacher ? lived : blank;
				run.position = climb.teacher ? held : 0;
				run.linear[i] = start.linear[i];
				if (climb.teacher)
					std::swap(run.attention[i], lived.attention[i]);
				else
					run.attention[i] = AttentionState{};
				if ((int32_t)i == c.pleLayer)
				{
					run.ngram = start.ngram;
					run.pleHistory = start.pleHistory;
					run.pleNext = start.pleNext;
				}
				StartBlockWork(work, run, (uint32_t)probe.tokens.size());
				std::swap(work.residual, climb.residual);
				bool taken = block && isStudent(climb);
				work.blockDone = [&](uint32_t)
				{
					InjectPlace* place = climb.teacher ? FindPlace(old, i, false) : nullptr;
					if (place)
						AddInject(*place, work, work.read.x, nullptr);
					if (!taken)
						return;
					climb.x = work.read.x;
					climb.gives.resize(work.inject.size());
					for (size_t v = 0; v < climb.gives.size(); v++)
						climb.gives[v] = 2.0f * GetSigmoid(work.inject[v] / (float)c.streams);
					measureSize(climb, work.residual);
					if (!heads)
						return;
					StartBlockWork(again, run, work.count);
					again.mixed = work.mixed;
					RunAttentionBlock(run, again, layer, lived.attention[i], held);
					CutAttention(c, lived.attention[i], held);
					climb.wish.resize(work.block.size());
					for (size_t v = 0; v < climb.wish.size(); v++)
						climb.wish[v] = again.block[v] - work.block[v];
				};
				bool good = RunFirstHalf(run, work, i, probe.tokens.data(), error);
				std::swap(work.residual, climb.residual);
				if (climb.teacher)
				{
					if (!layer.linear)
						CutAttention(c, run.attention[i], held);
					std::swap(run.attention[i], lived.attention[i]);
				}
				if (!good)
					return false;
				if (taken && !heads)
					wishState(climb);
			}
		if (block && !solvePlace(i, layer.linear ? INJECT_LINEAR : INJECT_ATTENTION))
			return false;
		for (int turn = 0; turn < 2; turn++)
		{
			std::vector<std::vector<float>*> residuals;
			std::vector<uint32_t> which;
			for (uint32_t k = 0; k < climbs.size(); k++)
				if (climbs[k].teacher == (turn == 0))
				{
					residuals.push_back(&climbs[k].residual);
					which.push_back(k);
				}
			if (residuals.empty())
				continue;
			InjectPlace* place = turn == 0 ? FindPlace(old, i, true) : nullptr;
			std::function<void(size_t, ExpertsPart&)> seen;
			if (place || (turn == 1 && shared))
				seen = [&](size_t k, ExpertsPart& part)
				{
					InjectClimb& climb = climbs[which[k]];
					if (place)
						AddInject(*place, part.work, part.sharedGated, part.shared.data());
					if (!isStudent(climb))
						return;
					climb.x = part.sharedGated;
					climb.gives.resize(part.work.inject.size());
					for (size_t v = 0; v < climb.gives.size(); v++)
						climb.gives[v] = 2.0f * GetSigmoid(part.work.inject[v] / (float)c.streams) * GetSigmoid(part.shared[v / c.streams]);
					measureSize(climb, part.work.residual);
				};
			RunSecondHalf(blank, joint, i, residuals, seen, nullptr);
		}
		if (shared)
		{
			for (InjectClimb& climb : climbs)
				if (isStudent(climb))
					wishState(climb);
			if (!solvePlace(i, INJECT_SHARED))
				return false;
		}
	}
	for (size_t k = 0; k < climbs.size(); k++)
	{
		InjectClimb& climb = climbs[k];
		InjectProbe& probe = probes[climb.probe];
		std::vector<std::vector<float>> scores;
		StartBlockWork(work, blank, (uint32_t)probe.tokens.size());
		std::swap(work.residual, climb.residual);
		ScoreBlock(work, model.headMix, { model.output }, probe.from, scores);
		(climb.teacher ? probe.truth : climb.plain ? probe.plain : probe.now) = std::move(scores[0]);
		uint32_t mine = climb.probe;
		climb = InjectClimb{};
		if (k + 1 < climbs.size() && climbs[k + 1].probe == mine)
			continue;
		scored(probe);
		for (std::vector<float>* list : { &probe.truth, &probe.plain, &probe.now })
			std::vector<float>().swap(*list);
	}
	return true;
}

// The circuit of what `lived` holds. `lived` comes back as it was. old: the circuit it was read with, or null.
inline bool MakeInject(RunState& lived, Inject* old, std::vector<InjectProbe>& probes, const InjectOptions& options, Inject& inject, InjectReport& report, std::string& error)
{
	uint32_t vocab = lived.model->config.vocab;
	inject = Inject{};
	report = InjectReport{};
	for (InjectProbe& probe : probes)
	{
		if (probe.from + 1 >= probe.tokens.size() || lived.position + probe.tokens.size() > lived.maxContext)
		{
			error = "a probe has no answer or does not fit in the context";
			return false;
		}
		probe.weights.assign(probe.tokens.size(), 1.0);
		if (probe.kind == PROBE_FIT)
			std::fill_n(probe.weights.begin(), probe.from, INJECT_ASKED);
	}
	std::vector<InjectClimb> climbs;
	auto addClimbs = [&](uint32_t p, bool student, bool plain)
	{
		InjectClimb climb;
		climb.probe = p;
		climb.twin = (uint32_t)climbs.size();
		climb.teacher = true;
		climbs.push_back(climb);
		climb.teacher = false;
		if (student)
			climbs.push_back(climb);
		climb.plain = true;
		if (plain)
			climbs.push_back(climb);
	};
	if (options.byKl)
	{
		for (uint32_t p = 0; p < probes.size(); p++)
			if (probes[p].kind == PROBE_FIT)
				addClimbs(p, false, true);
		auto weigh = [&](InjectProbe& probe)
		{
			#pragma omp parallel for schedule(static)
			for (int64_t t = probe.from; t < (int64_t)probe.tokens.size() - 1; t++)
			{
				size_t at = (size_t)(t - probe.from) * vocab;
				probe.weights[t] = INJECT_LEAST + std::min(INJECT_MOST, GetScoresKl(probe.truth.data() + at, probe.plain.data() + at, vocab));
			}
		};
		if (!ClimbLayers(lived, old, probes, options, climbs, nullptr, nullptr, weigh, error))
			return false;
		climbs.clear();
	}
	for (uint32_t p = 0; p < probes.size(); p++)
		addClimbs(p, true, probes[p].kind == PROBE_CHECK || probes[p].kind == PROBE_LEAK);
	auto judge = [&](InjectProbe& probe)
	{
		if (probe.kind != PROBE_CHECK && probe.kind != PROBE_LEAK)
			return;
		for (uint32_t t = probe.from; t + 1 < probe.tokens.size(); t++)
		{
			size_t at = (size_t)(t - probe.from) * vocab;
			const float *truth = probe.truth.data() + at, *plain = probe.plain.data() + at, *now = probe.now.data() + at;
			if (probe.kind == PROBE_LEAK)
			{
				report.moved += GetScoresKl(plain, now, vocab);
				report.leaks++;
				continue;
			}
			int32_t next = probe.tokens[t + 1];
			report.checks++;
			report.klPlain += GetScoresKl(truth, plain, vocab);
			report.klNow += GetScoresKl(truth, now, vocab);
			report.rightTruth += FindBest(truth, vocab) == next;
			report.rightPlain += FindBest(plain, vocab) == next;
			report.rightNow += FindBest(now, vocab) == next;
		}
	};
	if (!ClimbLayers(lived, old, probes, options, climbs, &inject, &report, judge, error))
		return false;
	for (double* value : { &report.klPlain, &report.klNow, &report.rightTruth, &report.rightPlain, &report.rightNow })
		*value /= std::max(1u, report.checks);
	report.moved /= std::max(1u, report.leaks);
	return true;
}

// A place of the conversation to come back to. The keys and values after it are cut then.
struct InjectMark
{
	bool set = false, touched = false;
	uint32_t position = 0, pleNext = 0;
	std::vector<LinearState> linear;
	NgramWindow ngram;
	std::vector<float> pleHistory;
};

inline void SetMark(const RunState& run, InjectMark& mark)
{
	mark = { true, run.touched, run.position, run.pleNext, run.linear, run.ngram, run.pleHistory };
}

inline void ReturnToMark(RunState& run, const InjectMark& mark)
{
	run.position = mark.position;
	run.touched = mark.touched;
	run.pleNext = mark.pleNext;
	run.linear = mark.linear;
	run.ngram = mark.ngram;
	run.pleHistory = mark.pleHistory;
	for (uint32_t i = 0; i < run.model->config.layers; i++)
		if (!run.model->layers[i].linear)
			CutAttention(run.model->config, run.attention[i], mark.position);
}

// ---- What was solved goes in and out as a circuit of the Pulse, by its own injector (Live, PulseDemiurge.h).

inline Pulse::Circuit GetCircuit(const Inject& inject, const std::string& name)
{
	const Pulse::Matrix MATRICES[INJECT_KINDS] = { Pulse::MATRIX_ATTENTION, Pulse::MATRIX_MEMORY, Pulse::MATRIX_SHARED };
	Pulse::Circuit circuit = Pulse::MakeCircuit(name);
	for (const InjectPlace& place : inject.places)
		Pulse::Add(circuit, place.layer, MATRICES[place.kind], place.rank, place.up, place.read);
	return circuit;
}

// Control: the same push at every word, along drawn directions.
inline void DrawDirections(Pulse::Circuit& circuit, uint32_t seed)
{
	std::mt19937 random(seed);
	std::normal_distribution<double> draw;
	for (Pulse::Distortion& d : circuit.distortions)
	{
		std::vector<double> up(d.up.size());
		for (double& value : up)
			value = draw(random);
		SetPerpendicular(up, d.rank, (uint32_t)(d.up.size() / d.rank));
		d.up.assign(up.begin(), up.end());
	}
}

inline uint64_t HashText(const std::string& text)
{
	std::vector<uint32_t> words(text.size() / 4 + 1, 0);
	memcpy(words.data(), text.data(), text.size());
	return HashBytes(HASH_START + text.size(), (const uint8_t*)words.data(), words.size());
}

// A compiled Pulse file, with a check, `note` and the mark of the model in lines that the Pulse skips.
inline bool WriteMemory(const std::string& path, const Pulse::Circuit& circuit, const std::string& note, const ModelMark& mark, uint64_t& bytes, std::string& error)
{
	std::string text = "# " + note + "\n" + WriteMark(mark) + Pulse::WriteCircuit(circuit);
	text = "pulse 1\n# check " + std::to_string(HashText(text)) + "\n" + text;
	std::string part = path + ".part";
	FILE* file = fopen(part.c_str(), "wb");
	bool good = file && fwrite(text.data(), 1, text.size(), file) == text.size();
	good = file && fclose(file) == 0 && good && rename(part.c_str(), path.c_str()) == 0;
	bytes = text.size();
	if (!good)
		error = "cannot write " + path;
	return good;
}

// mine, told: of CheckMark. note: what WriteMemory got.
inline bool ReadMemory(const std::string& path, const ModelMark* mine, Pulse::Circuit& circuit, std::string& note, std::string& told, std::string& error)
{
	std::ifstream in(path, std::ios::binary);
	std::stringstream all;
	all << in.rdbuf();
	std::string text = all.str();
	error = path + (in ? " is not a memory, or it is damaged" : " cannot be read");
	size_t first = text.find("\n# check "), second = first == std::string::npos ? first : text.find('\n', first + 1);
	if (second == std::string::npos || strtoull(text.c_str() + first + 9, nullptr, 10) != HashText(text.substr(second + 1)))
		return false;
	std::vector<Pulse::Circuit> circuits;
	std::istringstream lines(text);
	std::string why;
	if (!Pulse::ReadCircuits(lines, circuits, why) || circuits.size() != 1 || !circuits[0].always.empty() || !circuits[0].proofs.empty())
		return false;
	lines.clear();
	lines.seekg(0);
	if (!CheckMark(lines, path, mine, told, error))
		return false;
	circuit = std::move(circuits[0]);
	note = text.substr(second + 1, text.find('\n', second + 1) - second - 1);
	note = note.substr(std::min<size_t>(2, note.size()));
	error.clear();
	return true;
}

// In 16 bits a number and a scale a row, instead of the text of the file.
inline uint64_t CountHalfBytes(const Pulse::Circuit& circuit)
{
	uint64_t bytes = 0;
	for (const Pulse::Distortion& d : circuit.distortions)
		bytes += (d.up.size() + d.read.size()) * 2 + 8 * d.rank;
	return bytes;
}

// The matrices a circuit can change: where they are, how, and every bit.
inline uint64_t HashWeights(Model& model)
{
	uint64_t hash = HASH_START;
	for (LayerWeights& layer : model.layers)
		for (Pulse::Matrix matrix : { Pulse::MATRIX_ATTENTION, Pulse::MATRIX_MEMORY, Pulse::MATRIX_SHARED })
			if (const WeightView* view = Pulse::GetMatrix(layer, matrix))
			{
				uint64_t where[4] = { (uint64_t)view->data, (uint64_t)view->type, view->rowBytes, view->rows };
				hash = HashBytes(HashBytes(hash, (const uint8_t*)where, 8), view->data, view->rows * view->rowBytes / 4);
			}
	return hash;
}

// The text from an empty state, read without and with what is in: how far the scores move. `plugged`: the pieces with another strength, for
// the second reading. The rules of a circuit act only while an answer is written, so they are not here. nudge: instead of all that, one number that
// the first block gives goes to the next one a float has (the propagation floor).
inline bool MeasureLive(Pulse::Live& live, const Sockets& plugged, bool nudge, const std::vector<int32_t>& tokens, double& kl, double& same, std::string& error)
{
	std::vector<float> scores[2];
	uint32_t count = (uint32_t)tokens.size(), vocab = live.model->config.vocab;
	std::vector<Pulse::Circuit> circuits;
	circuits.swap(live.circuits);
	bool good = true;
	for (int way = 0; way < 2; way++)
	{
		if (way && !nudge)
			circuits.swap(live.circuits);
		Pulse::RefreshLive(live);
		RunState run;
		StartRun(run, *live.model, STORAGE_DECODE, count + 1);
		if (way && !nudge)
			run.sockets = &plugged;
		BlockWork work;
		if (way && nudge)
			work.blockDone = [&](uint32_t layer)
			{
				if (layer == 0)
					work.block[0] = std::nextafter(work.block[0], INFINITY);
			};
		good = good && RunBlock(run, work, tokens.data(), count, 0, &scores[way], nullptr, nullptr, error);
	}
	if (nudge)
	{
		circuits.swap(live.circuits);
		Pulse::RefreshLive(live);
	}
	if (!good)
		return false;
	kl = same = 0;
	#pragma omp parallel for schedule(static) reduction(+ : kl, same)
	for (int64_t t = 0; t < (int64_t)count; t++)
	{
		const float *a = scores[0].data() + t * vocab, *b = scores[1].data() + t * vocab;
		kl += GetScoresKl(a, b, vocab) / count;
		same += (FindBest(a, vocab) == FindBest(b, vocab)) / (double)count;
	}
	return true;
}
