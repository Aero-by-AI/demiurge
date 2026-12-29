#pragma once
// A context route: from the first token of a conversation, the model says the rest of it to itself, and wakes with the state of who lived it.
//
// While the true weights read and answer, RouteRows keeps, for every token, the row x that enters the output matrix of the block of the
// last layer (attn_output or ssm_out) and what that layer had there. BuildRoute finds, for every step t -> t + 1, the smallest push d_t of
// the block that makes the token that really came win, on the real rest of the model (experts of the last layer, last mixer, scores).
//     change = D^T (X X^T + ridge)^-1 X,   kept as two lists of rows: change x = sum over t of solved_t * (x_t . x)
// The steps are cut in segments, each with its own change. No weight is written: WakeRoute adds change x to what the block gives, from
// inside the last layer. No state of the model comes from there (keys, values, linear memories, n-gram window), so what stays when the
// change leaves is, bit by bit, the state of who lived the conversation. (tools/dq_wake.cpp is the same with the matrix written.)
//
// A step that no push can win is carried: the file keeps its number and the token that came, and the wake takes that token there.
// Only a few steps may be: a route that carries a large part of the words is not a route.
//
// The inner fire is faster. An inner file also keeps what the last layer had at every step, so FireRoute finds all the tokens at
// once from inside that layer alone: the body does not run and no state is touched. Then the body reads them in one block.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "Predict.h"
#include "Together.h"

constexpr uint32_t ROUTE_SEGMENT = 128; // Steps, and never more than half of what the matrix is wide.
constexpr float ROUTE_MARGIN = 2;       // Points of score of the wanted token over the best of the others.
constexpr double ROUTE_RIDGE = 1e-3;    // Over the mean of the diagonal.
constexpr int ROUTE_TURNS = 40;         // To find a push.
constexpr uint32_t ROUTE_RIVALS = 8;    // The best other tokens a push leans against.
constexpr uint32_t ROUTE_ROUNDS = 12;   // To reinforce a segment before it is cut in two.
constexpr uint32_t ROUTE_CARRY_MOST = 64; // Of so many steps one may be carried,
constexpr uint32_t ROUTE_CARRY_LEAST = 4; // and always this many.
constexpr char ROUTE_MAGIC[8] = { 'D', 'Q', 'R', 'O', 'U', 'T', 'E', '3' };
constexpr char ROUTE_MAGIC_INNER[8] = { 'D', 'Q', 'R', 'O', 'U', 'T', 'E', '4' };
constexpr char ROUTE_MAGIC_OLD[8] = { 'D', 'Q', 'R', 'O', 'U', 'T', 'E', '1' }; // The same two without the table of carried steps: still read.
constexpr char ROUTE_MAGIC_OLD_INNER[8] = { 'D', 'Q', 'R', 'O', 'U', 'T', 'E', '2' };

struct RouteRows // What the pass with the true weights leaves at the last layer, one row a token.
{
	uint32_t count = 0;
	std::vector<int32_t> tokens; // Set by the caller.
	std::vector<float> x, residual, block, gives; // [count][width], [count][wide] before the block is added, [count][hidden], [count][streams].
};

struct RouteSegment
{
	uint32_t first = 0, count = 0; // Steps. Step t runs token t and says token t + 1.
};

struct RouteCarry // A step the change does not win, and the token that came next.
{
	uint32_t step = 0;
	int32_t token = 0;
};

struct Route
{
	int32_t first = 0;  // The only token of the conversation that is kept.
	uint32_t count = 0; // Tokens, the first one included.
	uint64_t hash = 0;  // Of all of them, only to check.
	uint32_t width = 0, hidden = 0;
	std::vector<RouteSegment> segments;
	std::vector<float> x, solved; // [count - 1][width], [count - 1][hidden]
	std::vector<RouteCarry> carried; // By step.
	uint32_t streams = 0;         // 0: a file without the inner rows.
	RouteRows inner;              // Of the count - 1 steps: residual, block and gives. No tokens and no x.
};

struct RouteMiss // A step still wrong at the end, as it was last looked at.
{
	uint32_t step = 0;
	int32_t token = 0, wanted = 0, rival = 0; // The token that is run, the one that came next, the best of the others.
	float gap = 0;
};

struct RouteReport
{
	uint32_t alone = 0;  // Steps the model already says right.
	uint32_t pushed = 0;
	uint32_t missed = 0; // Steps still wrong at the end: a token whose output row is zero, say, never comes first whatever the push.
	float least = 0;     // The smallest gap.
	std::vector<RouteMiss> misses;
};

struct RouteLook
{
	float gap = 0; // Score of the wanted token over the best of the others.
	int32_t rival = 0;
};

enum WakeWay { WAKE_ROUTE, WAKE_NO_WIRE, WAKE_SHUFFLED };

constexpr uint64_t HASH_START = 14695981039346656037ull;

inline uint64_t HashBytes(uint64_t hash, const void* data, size_t words)
{
	const uint8_t* bytes = (const uint8_t*)data;
	for (size_t i = 0; i < words; i++)
	{
		uint32_t bits;
		memcpy(&bits, bytes + i * 4, 4);
		hash = (hash ^ bits) * 1099511628211ull;
	}
	return hash;
}

inline uint32_t GetCarryMost(uint64_t steps)
{
	return (uint32_t)std::max<uint64_t>(ROUTE_CARRY_LEAST, steps / ROUTE_CARRY_MOST);
}

inline uint64_t HashTokens(const std::vector<int32_t>& tokens)
{
	return HashBytes(HASH_START, tokens.data(), tokens.size());
}

// Everything the next token depends on.
inline uint64_t HashState(const RunState& run)
{
	uint64_t hash = HASH_START;
	auto add = [&](const std::vector<float>& values)
	{
		uint64_t size = values.size();
		hash = HashBytes(HashBytes(hash, &size, 2), values.data(), values.size());
	};
	uint32_t numbers[2] = { run.position, run.pleNext };
	hash = HashBytes(hash, numbers, 2);
	hash = HashBytes(hash, run.ngram.previous, sizeof(run.ngram.previous) / 4);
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

inline void AppendRows(std::vector<float>& rows, const std::vector<float>& more)
{
	size_t need = rows.size() + more.size();
	if (need > rows.capacity())
		rows.reserve(need + need / 4);
	rows.insert(rows.end(), more.begin(), more.end());
}

inline size_t CountRouteBytes(const RouteRows& rows)
{
	return 4 * (rows.x.size() + rows.residual.size() + rows.block.size() + rows.gives.size());
}

// For BlockWork::blockDone, before anything changes work.block.
inline void CollectRows(RouteRows& rows, const BlockWork& work, uint32_t layer)
{
	const ModelConfig& c = *work.config;
	if (layer + 1 != c.layers)
		return;
	AppendRows(rows.x, work.read.x);
	AppendRows(rows.residual, work.residual);
	AppendRows(rows.block, work.block);
	std::vector<float> gives(work.inject.size());
	for (size_t i = 0; i < gives.size(); i++)
		gives[i] = 2.0f * GetSigmoid(work.inject[i] / (float)c.streams);
	AppendRows(rows.gives, gives);
	rows.count += work.count;
}

// Always in eight sums, whatever the processor: the same bits when the route is built and when it runs.
inline double DotRows(const float* a, const float* b, size_t count)
{
	double sums[8] = {};
	size_t i = 0;
	for (; i + 8 <= count; i += 8)
		#pragma omp simd
		for (size_t j = 0; j < 8; j++)
			sums[j] += (double)a[i + j] * b[i + j];
	for (; i < count; i++)
		sums[i % 8] += (double)a[i] * b[i];
	double sum = 0;
	for (double part : sums)
		sum += part;
	return sum;
}

// block += change x, with the change of one segment.
inline void AddRoute(const Route& route, const RouteSegment& segment, const float* x, float* block)
{
	std::vector<double> change(route.hidden, 0.0);
	for (uint32_t t = segment.first; t < segment.first + segment.count; t++)
	{
		double times = DotRows(route.x.data() + (size_t)t * route.width, x, route.width);
		const float* solved = route.solved.data() + (size_t)t * route.hidden;
		#pragma omp simd
		for (uint32_t i = 0; i < route.hidden; i++)
			change[i] += times * solved[i];
	}
	for (uint32_t i = 0; i < route.hidden; i++)
		block[i] += (float)change[i];
}

// Of the matrix [count][count], in place, its lower Cholesky factor.
inline bool FactorRoute(std::vector<double>& matrix, uint32_t count)
{
	for (uint32_t j = 0; j < count; j++)
	{
		double* mine = matrix.data() + (size_t)j * count;
		double left = mine[j];
		for (uint32_t k = 0; k < j; k++)
			left -= mine[k] * mine[k];
		if (!(left > 0))
			return false;
		double root = mine[j] = std::sqrt(left);
		#pragma omp parallel for schedule(static) if (count - j > 128)
		for (int64_t i = j + 1; i < (int64_t)count; i++)
		{
			double* row = matrix.data() + i * count;
			double sum = row[j];
			#pragma omp simd reduction(+ : sum)
			for (uint32_t k = 0; k < j; k++)
				sum -= row[k] * mine[k];
			row[j] = sum / root;
		}
	}
	return true;
}

// Solves for the columns of `rows` [count][wide], in place.
inline void SolveRoute(const std::vector<double>& factor, uint32_t count, std::vector<double>& rows, uint32_t wide)
{
	const uint32_t PART = 64;
	#pragma omp parallel for schedule(static)
	for (int64_t first = 0; first < (int64_t)wide; first += PART)
	{
		uint32_t size = std::min<uint32_t>(PART, wide - (uint32_t)first);
		auto take = [&](uint32_t to, uint32_t from, double k)
		{
			double* a = rows.data() + (size_t)to * wide + first;
			const double* b = rows.data() + (size_t)from * wide + first;
			#pragma omp simd
			for (uint32_t j = 0; j < size; j++)
				a[j] -= k * b[j];
		};
		auto divide = [&](uint32_t i)
		{
			for (uint32_t j = 0; j < size; j++)
				rows[(size_t)i * wide + first + j] /= factor[(size_t)i * count + i];
		};
		for (uint32_t i = 0; i < count; i++)
		{
			for (uint32_t k = 0; k < i; k++)
				take(i, k, factor[(size_t)i * count + k]);
			divide(i);
		}
		for (uint32_t i = count; i-- > 0;)
		{
			divide(i);
			for (uint32_t k = 0; k < i; k++)
				take(k, i, factor[(size_t)i * count + k]);
		}
	}
}

// The rest of the model after the last block, for the steps `at`, each with its row of `block` [at.size()][hidden] in the place of what
// that block gave. `seen` gets the scores of each one: the head, the row in the head, the row in `at`, the scores. Many threads call it.
inline void ScoreRoute(const RunState& any, const RouteRows& rows, const std::vector<uint32_t>& at, const std::vector<float>& block, const std::function<void(const BlockWork&, size_t, size_t, const float*)>& seen)
{
	const Model& model = *any.model;
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c), hidden = c.hidden, last = c.layers - 1;
	const uint32_t MOST = 2048, HEAD = 128;
	BlockWork joint, head;
	for (size_t first = 0; first < at.size(); first += MOST)
	{
		uint32_t count = (uint32_t)std::min<size_t>(MOST, at.size() - first);
		std::vector<float> residual((size_t)count * wide);
		#pragma omp parallel for schedule(static)
		for (int64_t k = 0; k < (int64_t)count * c.streams; k++)
		{
			size_t row = k / c.streams, s = k % c.streams, t = at[first + row];
			for (uint32_t i = 0; i < hidden; i++)
				residual[k * hidden + i] = rows.residual[t * wide + s * hidden + i] + block[(first + row) * hidden + i] * rows.gives[t * c.streams + s];
		}
		RunSecondHalf(any, joint, last, { &residual }, nullptr, nullptr);
		for (uint32_t from = 0; from < count; from += HEAD)
		{
			uint32_t size = std::min(HEAD, count - from);
			StartBlockWork(head, any, size);
			std::copy_n(residual.data() + (size_t)from * wide, (size_t)size * wide, head.residual.data());
			MixBlock(head, model.headMix, false);
			SetBlockInput(head, UsesDigits(head, model.output));
			std::vector<float> scores((size_t)size * c.vocab);
			head.products.clear();
			AddProduct(head.products, model.output, 0, head.input, scores.data());
			RunProducts(head.storage, head.products);
			#pragma omp parallel for schedule(static)
			for (int64_t k = 0; k < (int64_t)size; k++)
				seen(head, k, first + from + k, scores.data() + k * c.vocab);
		}
	}
}

// How far the token that came is from winning, at each step of `at`.
// `leans` gets how the gap grows with a push there: [at.size()][hidden].
inline void LookAtRoute(const RunState& any, const RouteRows& rows, const std::vector<uint32_t>& at, const std::vector<float>& block, std::vector<RouteLook>& looks, std::vector<float>& leans)
{
	const Model& model = *any.model;
	const ModelConfig& c = model.config;
	uint32_t wide = GetWideDim(c), hidden = c.hidden;
	looks.resize(at.size());
	leans.resize(at.size() * hidden);
	ScoreRoute(any, rows, at, block, [&](const BlockWork& head, size_t k, size_t row, const float* mine)
	{
		size_t t = at[row];
		// The best rivals, best first. A push against the best one alone lets the next one pass,
		// so the lean is against all of them, each by how close it is to the best.
		int32_t want = rows.tokens[t + 1], near[ROUTE_RIVALS];
		uint32_t found = 0;
		for (int32_t v = 0; v < (int32_t)c.vocab; v++)
		{
			if (v == want || (found == ROUTE_RIVALS && !(mine[v] > mine[near[found - 1]])))
				continue;
			uint32_t place = found < ROUTE_RIVALS ? found++ : found - 1;
			for (; place > 0 && mine[v] > mine[near[place - 1]]; place--)
				near[place] = near[place - 1];
			near[place] = v;
		}
		int32_t rival = near[0];
		looks[row] = { mine[want] - mine[rival], rival };
		std::vector<float> a(hidden), b(hidden, 0.0f), one(hidden);
		DecodeRow(model.output.type, GetWeightRow(model.output, 0, want), hidden, a.data());
		double total = 0;
		for (uint32_t j = 0; j < found; j++)
		{
			float weight = std::exp(mine[near[j]] - mine[rival]);
			DecodeRow(model.output.type, GetWeightRow(model.output, 0, near[j]), hidden, one.data());
			for (uint32_t i = 0; i < hidden; i++)
				b[i] += weight * one[i];
			total += weight;
		}
		for (uint32_t i = 0; i < hidden; i++)
			b[i] = (float)(b[i] / total);
		float* lean = leans.data() + row * hidden;
		std::fill_n(lean, hidden, 0.0f);
		for (uint32_t s = 0; s < c.streams; s++)
		{
			const float* there = head.residual.data() + k * wide + s * hidden;
			const float* gamma = GetReals(model.headMix.norm) + s * hidden;
			const float* gate = head.gate.data() + k * wide + s * hidden;
			double size2 = DotRows(there, there, hidden) / hidden + c.normEps;
			float times = rows.gives[t * c.streams + s] / (float)std::sqrt(size2) / (float)c.streams;
			for (uint32_t i = 0; i < hidden; i++)
				lean[i] += times * gamma[i] * GetSigmoid(gate[i]) * (a[i] - b[i]);
		}
	});
}

// Moves a push along its lean, as far as a straight line would need to reach the margin.
inline void PushRoute(const RouteLook& look, const float* lean, float margin, uint32_t hidden, float* push)
{
	double size = DotRows(lean, lean, hidden);
	float step = size > 0 ? (float)((margin - look.gap) * 1.05 / size) : 0;
	for (uint32_t i = 0; i < hidden; i++)
		push[i] += step * lean[i];
}

// `any` gives the model and the way it is read; its state is not used. `segment`: steps at most. A segment that cannot hold its steps is cut in two.
inline bool BuildRoute(const RunState& any, const RouteRows& rows, uint32_t segment, Route& route, RouteReport& report, std::string& error)
{
	struct Open
	{
		RouteSegment segment;
		std::vector<double> factor;
		uint32_t rounds = 0;
	};
	const ModelConfig& c = any.model->config;
	uint32_t hidden = c.hidden, count = rows.count;
	if (count == 0 || rows.tokens.size() != count)
	{
		error = "no rows to build a route from";
		return false;
	}
	uint32_t steps = count - 1, width = (uint32_t)(rows.x.size() / count);
	segment = std::clamp(segment ? segment : std::min(ROUTE_SEGMENT, width / 2), 1u, width);
	route = Route{};
	report = RouteReport{};
	route.first = rows.tokens[0];
	route.count = count;
	route.hash = HashTokens(rows.tokens);
	route.width = width;
	route.hidden = hidden;
	route.x.assign(rows.x.begin(), rows.x.begin() + (size_t)steps * width);
	route.solved.assign((size_t)steps * hidden, 0.0f);

	// The smallest pushes, step by step.
	std::vector<uint32_t> at(steps);
	std::iota(at.begin(), at.end(), 0u);
	std::vector<float> pushes((size_t)steps * hidden, 0.0f), leans, block;
	std::vector<RouteLook> looks;
	for (int turn = 0; turn < ROUTE_TURNS && !at.empty(); turn++)
	{
		block.resize(at.size() * hidden);
		for (size_t k = 0; k < at.size(); k++)
			for (uint32_t i = 0; i < hidden; i++)
				block[k * hidden + i] = rows.block[(size_t)at[k] * hidden + i] + pushes[(size_t)at[k] * hidden + i];
		LookAtRoute(any, rows, at, block, looks, leans);
		std::vector<uint32_t> left;
		for (size_t k = 0; k < at.size(); k++)
		{
			report.alone += !turn && looks[k].gap > 0;
			if (looks[k].gap >= ROUTE_MARGIN)
				continue;
			left.push_back(at[k]);
			PushRoute(looks[k], leans.data() + k * hidden, ROUTE_MARGIN, hidden, pushes.data() + (size_t)at[k] * hidden);
		}
		at = std::move(left);
	}
	const std::vector<float> smallest = pushes;

	// One change for each segment, looked at again as it will run; the steps that came short get more.
	std::vector<Open> open;
	for (uint32_t first = 0; first < steps; first += segment)
		open.push_back({ { first, std::min(segment, steps - first) }, {}, 0 });
	report.least = INFINITY;
	while (!open.empty())
	{
		at.clear();
		for (Open& one : open)
		{
			uint32_t first = one.segment.first, size = one.segment.count;
			if (one.factor.empty())
			{
				one.factor.resize((size_t)size * size);
				#pragma omp parallel for schedule(dynamic, 8)
				for (int64_t i = 0; i < (int64_t)size; i++)
					for (uint32_t j = 0; j <= i; j++)
						one.factor[i * size + j] = one.factor[(size_t)j * size + i] = DotRows(route.x.data() + (first + i) * width, route.x.data() + (size_t)(first + j) * width, width);
				double add = 0;
				for (uint32_t i = 0; i < size; i++)
					add += ROUTE_RIDGE * one.factor[(size_t)i * size + i] / size;
				for (uint32_t i = 0; i < size; i++)
					one.factor[(size_t)i * size + i] += add;
				if (!FactorRoute(one.factor, size))
				{
					error = "no solution for the steps from " + std::to_string(first);
					return false;
				}
			}
			std::vector<double> solved(pushes.begin() + (size_t)first * hidden, pushes.begin() + (size_t)(first + size) * hidden);
			SolveRoute(one.factor, size, solved, hidden);
			std::copy(solved.begin(), solved.end(), route.solved.begin() + (size_t)first * hidden);
			for (uint32_t t = first; t < first + size; t++)
				at.push_back(t);
		}
		std::vector<const RouteSegment*> owner;
		for (const Open& one : open)
			owner.insert(owner.end(), one.segment.count, &one.segment);
		block.resize(at.size() * hidden);
		#pragma omp parallel for schedule(static)
		for (int64_t k = 0; k < (int64_t)at.size(); k++)
		{
			std::copy_n(rows.block.data() + (size_t)at[k] * hidden, hidden, block.data() + k * hidden);
			AddRoute(route, *owner[k], rows.x.data() + (size_t)at[k] * width, block.data() + k * hidden);
		}
		LookAtRoute(any, rows, at, block, looks, leans);
		std::vector<Open> next;
		size_t from = 0;
		for (Open& one : open)
		{
			uint32_t first = one.segment.first, size = one.segment.count, missed = 0;
			float least = INFINITY;
			for (uint32_t k = 0; k < size; k++)
			{
				missed += !(looks[from + k].gap > 0);
				least = std::min(least, looks[from + k].gap);
			}
			bool spent = one.rounds >= ROUTE_ROUNDS;
			if (least >= ROUTE_MARGIN / 2 || (spent && (!missed || size == 1)))
			{
				report.missed += missed;
				for (uint32_t k = 0; k < size; k++)
					if (!(looks[from + k].gap > 0))
						report.misses.push_back({ first + k, rows.tokens[first + k], rows.tokens[first + k + 1], looks[from + k].rival, looks[from + k].gap });
				report.least = std::min(report.least, least);
				route.segments.push_back(one.segment);
			}
			else if (spent)
			{
				std::copy_n(smallest.begin() + (size_t)first * hidden, (size_t)size * hidden, pushes.begin() + (size_t)first * hidden);
				next.push_back({ { first, size / 2 }, {}, 0 });
				next.push_back({ { first + size / 2, size - size / 2 }, {}, 0 });
			}
			else
			{
				for (uint32_t k = 0; k < size; k++)
					if (looks[from + k].gap < ROUTE_MARGIN / 2)
						PushRoute(looks[from + k], leans.data() + (from + k) * hidden, ROUTE_MARGIN, hidden, pushes.data() + (size_t)(first + k) * hidden);
				one.rounds++;
				next.push_back(std::move(one));
			}
			from += size;
		}
		open = std::move(next);
	}
	std::sort(route.segments.begin(), route.segments.end(), [](const RouteSegment& a, const RouteSegment& b) { return a.first < b.first; });
	std::sort(report.misses.begin(), report.misses.end(), [](const RouteMiss& a, const RouteMiss& b) { return a.step < b.step; });
	if (report.missed > GetCarryMost(steps))
	{
		error = "the route does not say " + std::to_string(report.missed) + " of " + std::to_string(steps) + " steps, and may carry " + std::to_string(GetCarryMost(steps)) + " at most";
		return false;
	}
	for (const RouteMiss& miss : report.misses)
		route.carried.push_back({ miss.step, miss.wanted });
	for (uint32_t t = 0; t < steps; t++)
		report.pushed += DotRows(pushes.data() + (size_t)t * hidden, pushes.data() + (size_t)t * hidden, hidden) > 0;
	return true;
}

// The tokens are not in the file: only the first one, the few carried ones, how many they are and their hash.
// With `inner`, the rows the route was built from, the file can fire from inside the last layer.
inline bool WriteRoute(const std::string& path, const Route& route, const RouteRows* inner, uint64_t& bytes, std::string& error)
{
	std::string part = path + ".part";
	FILE* file = fopen(part.c_str(), "wb");
	bool good = file != nullptr;
	bytes = 0;
	uint64_t check = HASH_START; // Of the whole file, its last 8 bytes.
	auto put = [&](const void* data, size_t size)
	{
		good = good && (size == 0 || fwrite(data, 1, size, file) == size);
		bytes += size;
		check = HashBytes(check, data, size / 4);
	};
	uint32_t wires = (uint32_t)route.segments.size();
	put(inner ? ROUTE_MAGIC_INNER : ROUTE_MAGIC, sizeof(ROUTE_MAGIC));
	put(&route.first, 4);
	put(&route.count, 4);
	put(&route.hash, 8);
	put(&route.width, 4);
	put(&route.hidden, 4);
	put(&wires, 4);
	if (inner)
	{
		uint32_t streams = (uint32_t)(inner->gives.size() / inner->count);
		put(&streams, 4);
	}
	for (const RouteSegment& segment : route.segments)
	{
		put(&segment.first, 4);
		put(&segment.count, 4);
	}
	for (const RouteSegment& segment : route.segments)
	{
		put(route.x.data() + (size_t)segment.first * route.width, (size_t)segment.count * route.width * 4);
		put(route.solved.data() + (size_t)segment.first * route.hidden, (size_t)segment.count * route.hidden * 4);
	}
	if (inner) // All but the row of the last token, which says nothing.
		for (const std::vector<float>* values : { &inner->residual, &inner->block, &inner->gives })
			put(values->data(), values->size() / inner->count * (route.count - 1) * 4);
	uint32_t carried = (uint32_t)route.carried.size();
	put(&carried, 4);
	for (const RouteCarry& one : route.carried)
	{
		put(&one.step, 4);
		put(&one.token, 4);
	}
	uint64_t whole = check;
	put(&whole, 8);
	if (file)
		good = fclose(file) == 0 && good;
	std::error_code failed;
	if (good)
		std::filesystem::rename(part, path, failed);
	if (!good || failed)
	{
		std::error_code ignored;
		if (file)
			std::filesystem::remove(part, ignored);
		error = "cannot write " + path;
		return false;
	}
	return true;
}

inline bool ReadRoute(const std::string& path, Route& route, std::string& error)
{
	route = Route{};
	std::error_code failed;
	uint64_t size = std::filesystem::file_size(path, failed), at = 0;
	FILE* file = failed ? nullptr : fopen(path.c_str(), "rb");
	if (!file)
	{
		error = "cannot read " + path;
		return false;
	}
	uint64_t check = HASH_START;
	auto take = [&](void* data, uint64_t bytes)
	{
		if (bytes > size - at || (bytes && fread(data, 1, bytes, file) != bytes))
			return false;
		at += bytes;
		check = HashBytes(check, data, bytes / 4);
		return true;
	};
	char magic[sizeof(ROUTE_MAGIC)];
	uint32_t wires = 0;
	bool good = take(magic, sizeof(magic));
	auto isMagic = [&](const char* wanted) { return good && !memcmp(magic, wanted, sizeof(magic)); };
	bool inner = isMagic(ROUTE_MAGIC_INNER) || isMagic(ROUTE_MAGIC_OLD_INNER), table = isMagic(ROUTE_MAGIC_INNER) || isMagic(ROUTE_MAGIC);
	good = good && (inner || table || isMagic(ROUTE_MAGIC_OLD)) && take(&route.first, 4) && take(&route.count, 4) && take(&route.hash, 8) && take(&route.width, 4) && take(&route.hidden, 4) && take(&wires, 4);
	uint64_t steps = route.count ? route.count - 1 : 0;
	if (inner)
		good = good && take(&route.streams, 4) && route.streams && route.streams <= 1024;
	uint64_t row = ((uint64_t)route.width + route.hidden) * 4;
	if (inner)
		row += ((uint64_t)route.streams * route.hidden + route.hidden + route.streams) * 4;
	good = good && route.count && row && wires <= steps && steps <= size / row;
	uint64_t bare = at + wires * 8ull + steps * row + (table ? 4 : 0) + 8, over = size - bare; // What is over is the table.
	good = good && size >= bare && over % 8 == 0 && over / 8 <= (table ? GetCarryMost(steps) : 0);
	uint32_t next = 0;
	for (uint32_t i = 0; good && i < wires; i++)
	{
		RouteSegment segment;
		good = take(&segment.first, 4) && take(&segment.count, 4) && segment.first == next && segment.count && segment.count <= steps - next;
		next += segment.count;
		route.segments.push_back(segment);
	}
	good = good && next == steps;
	if (good)
	{
		route.x.resize(steps * route.width);
		route.solved.resize(steps * route.hidden);
	}
	for (size_t i = 0; good && i < route.segments.size(); i++)
	{
		const RouteSegment& segment = route.segments[i];
		good = take(route.x.data() + (size_t)segment.first * route.width, (uint64_t)segment.count * route.width * 4) && take(route.solved.data() + (size_t)segment.first * route.hidden, (uint64_t)segment.count * route.hidden * 4);
	}
	if (good && inner)
	{
		route.inner.count = (uint32_t)steps;
		route.inner.residual.resize(steps * route.streams * route.hidden);
		route.inner.block.resize(steps * route.hidden);
		route.inner.gives.resize(steps * route.streams);
		for (std::vector<float>* values : { &route.inner.residual, &route.inner.block, &route.inner.gives })
			good = good && take(values->data(), values->size() * 4);
	}
	uint32_t carried = 0;
	good = good && (!table || take(&carried, 4)) && carried == over / 8;
	for (uint32_t i = 0; good && i < carried; i++)
	{
		RouteCarry one;
		good = take(&one.step, 4) && take(&one.token, 4) && one.step < steps && (!i || one.step > route.carried.back().step);
		route.carried.push_back(one);
	}
	uint64_t whole = check, written = 0;
	good = good && take(&written, 8) && written == whole;
	fclose(file);
	if (!good)
		error = "not a route file, or a damaged one: " + path;
	return good;
}

// Each change given to another step of its segment.
inline void ShuffleRoute(Route& route)
{
	std::mt19937 random(3);
	std::vector<float> mixed(route.solved.size());
	for (const RouteSegment& segment : route.segments)
	{
		std::vector<uint32_t> order(segment.count);
		std::iota(order.begin(), order.end(), 0u);
		// One circle through all of them: no step keeps its own.
		for (uint32_t i = segment.count; i-- > 1;)
			std::swap(order[i], order[random() % i]);
		for (uint32_t t = 0; t < segment.count; t++)
			std::copy_n(route.solved.data() + (size_t)(segment.first + order[t]) * route.hidden, route.hidden, mixed.data() + (size_t)(segment.first + t) * route.hidden);
	}
	route.solved = std::move(mixed);
}

// Whether `run`, which must have read nothing, can wake by this route.
inline bool CheckRoute(const RunState& run, const Route& route, std::string& error)
{
	const ModelConfig& c = run.model->config;
	const LayerWeights& layer = run.model->layers.back();
	bool known = std::all_of(route.carried.begin(), route.carried.end(), [&](const RouteCarry& one) { return one.token >= 0 && (uint32_t)one.token < c.vocab; });
	if (route.hidden != c.hidden || route.width != (layer.linear ? layer.ssmOut : layer.attnOut).cols || (route.streams && route.streams != c.streams) || route.first < 0 || (uint32_t)route.first >= c.vocab || !known)
		error = "the route is of another model";
	else if (route.count > run.maxContext)
		error = "the route is longer than the context";
	else if (run.position)
		error = "the state has already read something";
	else
		error.clear();
	return error.empty();
}

// The inner fire: all the tokens at once, from the rows of the file. `any` gives the model and the way it is read; its state is not used.
inline bool FireRoute(const RunState& any, Route& route, WakeWay way, std::vector<int32_t>& said, std::string& error)
{
	said.clear();
	if (!CheckRoute(any, route, error))
		return false;
	if (!route.streams)
	{
		error = "the route has no inner rows: sleep with inner";
		return false;
	}
	if (way == WAKE_SHUFFLED)
		ShuffleRoute(route);
	uint32_t hidden = route.hidden, vocab = any.model->config.vocab;
	std::vector<float> block = route.inner.block;
	if (way != WAKE_NO_WIRE)
		for (const RouteSegment& wire : route.segments)
			#pragma omp parallel for schedule(static)
			for (int64_t t = wire.first; t < (int64_t)wire.first + wire.count; t++)
				AddRoute(route, wire, route.x.data() + t * route.width, block.data() + t * hidden);
	std::vector<uint32_t> at(route.inner.count);
	std::iota(at.begin(), at.end(), 0u);
	said.resize(route.count);
	said[0] = route.first;
	ScoreRoute(any, route.inner, at, block, [&](const BlockWork&, size_t, size_t row, const float* scores) { said[row + 1] = FindBest(scores, vocab); });
	for (const RouteCarry& one : route.carried)
		said[one.step + 1] = one.token;
	return true;
}

// On a state that has read nothing: runs the first token, then always the best one, or the carried one, until it holds route.count.
// `collect` (may be empty) sees each block before the change is added.
inline bool WakeRoute(RunState& run, Route& route, WakeWay way, const std::function<void(BlockWork&, uint32_t)>& collect, std::vector<int32_t>& said, std::string& error)
{
	const ModelConfig& c = run.model->config;
	said.clear();
	if (!CheckRoute(run, route, error))
		return false;
	if (way == WAKE_SHUFFLED)
		ShuffleRoute(route);
	std::vector<uint32_t> asked((size_t)c.layers * c.experts, 0);
	BlockWork work;
	work.asked = &asked;
	const RouteSegment* segment = nullptr;
	work.blockDone = [&](uint32_t i)
	{
		if (collect)
			collect(work, i);
		if (i + 1 == c.layers && segment)
			AddRoute(route, *segment, work.read.x.data(), work.block.data());
	};
	std::vector<float> scores;
	int32_t token = route.first;
	size_t at = 0, carry = 0;
	for (uint32_t t = 0; t < route.count; t++)
	{
		bool last = t + 1 == route.count;
		if (!last && t >= route.segments[at].first + route.segments[at].count)
			at++;
		segment = last || way == WAKE_NO_WIRE ? nullptr : &route.segments[at];
		if (!RunBlock(run, work, &token, 1, last ? 1 : 0, last ? nullptr : &scores, nullptr, nullptr, error))
			return false;
		said.push_back(token);
		if (last)
			break;
		token = FindBest(scores.data(), c.vocab);
		if (carry < route.carried.size() && route.carried[carry].step == t)
			token = route.carried[carry++].token;
	}
	return true;
}
