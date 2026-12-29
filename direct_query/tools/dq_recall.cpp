// Does a new question find in the weights what other questions about the same talk wrote there? (PLANO-GRAVAR-MEMORIA.md, step 1.)
//
// dq_recall MODEL.gguf OUT.jsonl [--memory right|empty] [--first LAYER] [--rank R] [--dose D] [--any-shape] [--dump FILE] -- TALK.txt TALK.txt...
//   TALK: "old TOKENS", then one probe a line: "KIND FACT PHRASE FROM TOKENS". FROM: the position whose scores give the first word of the answer.
//     fit    writes the memory; near    writes too: a question like it, with another answer
//     check  the same facts asked in ways that nothing here learns from
//     guard  other subjects, where the change should add nothing; leak    the same, not learned from
//
// Every probe starts where the old part ended, with the attention not seeing it. In each attention layer from --first on, the layer
// reads twice, with and without the old part: the difference is what the change of attn_output has to give back (D), from what
// enters attn_output without it (X). Rows of a guard ask for zero.
//     change = the matrix of rank R nearest to D on X, small, and nearly zero on the guards:
//     A = the rows of X and of the guards, T = D and zeros, all times the root of their weight; K = A A^T
//     alpha = (K + ridge)^-1 T;   whole change = T^T (K + ridge)^-1 A = alpha^T A
//     rank R: the whole change seen only along the R first eigenvectors of T^T K (K + ridge)^-1 T
// The ridge is chosen by leaving one phrase of each fact out; no check probe takes part. The layers below already have their change.
//
// Ways, all from the same start: window (no change), late (the heads of those layers really see the old part), recall (the test),
// swapped (each question with what another fact asked for), words (learned on the guards as they are read: what was tried before),
// other (the change of the next talk), random (the same amount along drawn directions). swapped, words and other push as much as recall.
// The file of the model is not touched.

#define main RunFirstLean
#include "dq_lean.cpp"
#undef main
#include "../src/Together.h"
#include <cstring>

enum Kind { KIND_FIT, KIND_NEAR, KIND_CHECK, KIND_GUARD, KIND_LEAK, KINDS };
enum Way { WAY_WINDOW, WAY_TEACHER, WAY_LATE, WAY_RECALL, WAY_SWAPPED, WAY_WORDS, WAY_OTHER, WAY_RANDOM, WAYS };

static const char* const KIND_NAMES[KINDS] = { "fit", "near", "check", "guard", "leak" };
static const char* const WAY_NAMES[WAYS] = { "window", "teacher", "late", "recall", "swapped", "words", "other", "random" };
static const uint32_t SPARE = 16, FOLDS = 4;

struct Probe
{
	Kind kind = KIND_FIT;
	int fact = 0, phrase = 0;
	uint32_t from = 0;
	std::vector<int32_t> tokens;
	std::vector<float> truth; // Scores of the teacher from `from` on.
	std::vector<float> plain; // The same of the window.
};

struct RecallTalk
{
	std::string name;
	std::vector<int32_t> old;
	std::vector<Probe> probes;
	RunState run;
	std::vector<float> residual;
};

struct Climb // One probe going up the layers in one way.
{
	uint32_t talk = 0, probe = 0;
	Way way = WAY_WINDOW;
	std::vector<float> residual;
	std::vector<float> x, wish, gives, size; // Of the layer being run: [count][width], [count][hidden], [count][streams], [count] |residual|^2.
};

struct Sample
{
	const float *x = nullptr, *wish = nullptr; // wish: null asks for zero.
	double weight = 1;
	int fold = -1; // -1: in every fit.
};

struct Change
{
	uint32_t count = 0, width = 0, directions = 0;
	double ridge = 0;
	std::vector<float> rows, alpha;    // [count][width], [count][hidden]
	std::vector<double> axes;          // [directions][hidden]
};

struct Sums
{
	double asked = 0, given = 0, dot = 0; // Of what was missing, of what the change gave, and one along the other; over |residual|^2.
};

static double g_farFromMatrix = 0;
static FILE* g_dump = nullptr;

static bool ReadTalkProbes(const std::string& path, RecallTalk& talk)
{
	std::ifstream in(path);
	talk.name = path.substr(path.find_last_of("/\\") + 1);
	for (std::string line; std::getline(in, line);)
	{
		std::istringstream row(line);
		std::string word;
		if (!(row >> word))
			continue;
		std::vector<int32_t>* tokens = &talk.old;
		if (word != "old")
		{
			size_t kind = std::find(KIND_NAMES, KIND_NAMES + KINDS, word) - KIND_NAMES;
			Probe probe;
			if (kind == KINDS || !(row >> probe.fact >> probe.phrase >> probe.from))
				return false;
			probe.kind = (Kind)kind;
			talk.probes.push_back(probe);
			tokens = &talk.probes.back().tokens;
		}
		for (int32_t value; row >> value;)
			tokens->push_back(value);
		if (word != "old" && talk.probes.back().from + 2 > tokens->size())
			return false;
	}
	return !talk.old.empty() && !talk.probes.empty();
}

static bool IsUsed(Way way, Kind kind)
{
	switch (way)
	{
	case WAY_WINDOW:
	case WAY_TEACHER: return kind == KIND_CHECK || kind == KIND_LEAK;
	case WAY_RECALL: return true;
	case WAY_SWAPPED: return kind != KIND_LEAK;
	case WAY_WORDS: return kind == KIND_CHECK || kind == KIND_GUARD;
	default: return kind == KIND_CHECK;
	}
}

// Of the matrix [count][count], in place, its lower Cholesky factor.
static bool FactorMatrix(std::vector<double>& matrix, uint32_t count, bool parallel)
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
		#pragma omp parallel for schedule(static) if (parallel && count - j > 128)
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
static void SolveRows(const std::vector<double>& factor, uint32_t count, std::vector<double>& rows, uint32_t wide, bool parallel)
{
	const uint32_t PART = 64;
	#pragma omp parallel for schedule(static) if (parallel)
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

static double GetDiagonal(const std::vector<double>& matrix, uint32_t count)
{
	double sum = 0;
	for (uint32_t i = 0; i < count; i++)
		sum += matrix[(size_t)i * count + i];
	return sum / count;
}

// The ridge, over the mean of the diagonal, that best gives back the phrase left out.
static double ChooseRidge(const std::vector<Sample>& samples, const std::vector<double>& match, const std::vector<float>& wishes, uint32_t hidden, double& left)
{
	const double RIDGES[] = { 0.01, 0.1, 1, 10 };
	const uint32_t RIDGE_COUNT = 4, SHORT = 48; // The wishes seen from 48 drawn directions.
	uint32_t count = (uint32_t)samples.size();
	std::mt19937 random(5);
	std::normal_distribution<float> draw;
	std::vector<float> seen((size_t)SHORT * hidden);
	for (float& value : seen)
		value = draw(random);
	std::vector<double> small((size_t)count * SHORT);
	#pragma omp parallel for schedule(static)
	for (int64_t i = 0; i < (int64_t)count; i++)
		for (uint32_t j = 0; j < SHORT; j++)
			small[i * SHORT + j] = SumPairs(wishes.data() + i * hidden, seen.data() + (size_t)j * hidden, hidden);
	double mean = GetDiagonal(match, count);
	std::vector<double> missed(FOLDS * RIDGE_COUNT, 0.0), whole(FOLDS * RIDGE_COUNT, 0.0);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t job = 0; job < (int64_t)FOLDS * RIDGE_COUNT; job++)
	{
		int fold = (int)(job % FOLDS);
		std::vector<uint32_t> in, out;
		for (uint32_t i = 0; i < count; i++)
			(samples[i].fold == fold ? out : in).push_back(i);
		uint32_t size = (uint32_t)in.size();
		if (in.empty() || out.empty())
			continue;
		std::vector<double> part((size_t)size * size), solved((size_t)size * SHORT);
		for (uint32_t a = 0; a < size; a++)
		{
			for (uint32_t b = 0; b < size; b++)
				part[(size_t)a * size + b] = match[(size_t)in[a] * count + in[b]];
			part[(size_t)a * size + a] += RIDGES[job / FOLDS] * mean;
			std::copy_n(small.data() + (size_t)in[a] * SHORT, SHORT, solved.data() + (size_t)a * SHORT);
		}
		if (!FactorMatrix(part, size, false))
		{
			missed[job] = whole[job] = 1e30;
			continue;
		}
		SolveRows(part, size, solved, SHORT, false);
		for (uint32_t i : out)
			for (uint32_t j = 0; j < SHORT; j++)
			{
				double sum = small[(size_t)i * SHORT + j];
				whole[job] += sum * sum;
				for (uint32_t a = 0; a < size; a++)
					sum -= match[(size_t)i * count + in[a]] * solved[(size_t)a * SHORT + j];
				missed[job] += sum * sum;
			}
	}
	double best = 0;
	left = INFINITY;
	for (uint32_t r = 0; r < RIDGE_COUNT; r++)
	{
		double a = 0, b = 0;
		for (uint32_t f = 0; f < FOLDS; f++)
		{
			a += missed[r * FOLDS + f];
			b += whole[r * FOLDS + f];
		}
		if (b > 0 && a / b < left)
		{
			left = a / b;
			best = RIDGES[r];
		}
	}
	return best > 0 ? best : 1;
}

// Rows of `rows` [count][wide] made perpendicular and of size one.
static void SetPerpendicular(std::vector<double>& rows, uint32_t count, uint32_t wide)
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
static void SplitMatrix(std::vector<double> matrix, uint32_t count, std::vector<double>& turns)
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
static void MultiplyRows(const Left* left, uint32_t a, uint32_t b, const Right* right, uint32_t wide, std::vector<double>& out)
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
static std::vector<double> SwapSides(const Value* rows, uint32_t count, uint32_t wide)
{
	std::vector<double> out((size_t)count * wide);
	#pragma omp parallel for schedule(static)
	for (int64_t j = 0; j < (int64_t)wide; j++)
		for (uint32_t i = 0; i < count; i++)
			out[j * count + i] = rows[(size_t)i * wide + j];
	return out;
}

static bool MakeRecall(const std::vector<Sample>& samples, uint32_t width, uint32_t hidden, uint32_t directions, Change& change, double& left)
{
	uint32_t count = change.count = (uint32_t)samples.size();
	change.width = width;
	change.rows.resize((size_t)count * width);
	std::vector<float> wishes((size_t)count * hidden, 0.0f);
	#pragma omp parallel for schedule(static)
	for (int64_t i = 0; i < (int64_t)count; i++)
	{
		float root = (float)std::sqrt(samples[i].weight);
		for (uint32_t j = 0; j < width; j++)
			change.rows[i * width + j] = root * samples[i].x[j];
		for (uint32_t j = 0; samples[i].wish && j < hidden; j++)
			wishes[i * hidden + j] = root * samples[i].wish[j];
	}
	std::vector<double> match((size_t)count * count);
	#pragma omp parallel for schedule(dynamic, 8)
	for (int64_t i = 0; i < (int64_t)count; i++)
		for (uint32_t j = 0; j <= i; j++)
			match[i * count + j] = match[(size_t)j * count + i] = SumPairs(change.rows.data() + i * width, change.rows.data() + (size_t)j * width, width);
	double share = ChooseRidge(samples, match, wishes, hidden, left);
	change.ridge = share * GetDiagonal(match, count);
	std::vector<double> factor = match, solved(wishes.begin(), wishes.end());
	for (uint32_t i = 0; i < count; i++)
		factor[(size_t)i * count + i] += change.ridge;
	if (!FactorMatrix(factor, count, true))
		return false;
	SolveRows(factor, count, solved, hidden, true);
	change.alpha.assign(solved.begin(), solved.end());

	// The first eigenvectors of G = T^T K alpha, by turning a few directions through it again and again.
	uint32_t many = std::min({ directions + SPARE, count, hidden });
	change.directions = std::min(directions, many);
	std::mt19937 random(9);
	std::normal_distribution<double> draw;
	std::vector<double> turned((size_t)hidden * many), a, b, sides = SwapSides(wishes.data(), count, hidden);
	std::vector<double> rows((size_t)many * hidden);
	for (double& value : rows)
		value = draw(random);
	SetPerpendicular(rows, many, hidden);
	auto pass = [&](const std::vector<double>& from) // [many][hidden] -> G times each, [hidden][many]
	{
		turned = SwapSides(from.data(), many, hidden);
		MultiplyRows(change.alpha.data(), count, hidden, turned.data(), many, a);
		MultiplyRows(match.data(), count, count, a.data(), many, b);
		MultiplyRows(sides.data(), hidden, count, b.data(), many, a);
		return a;
	};
	for (int turn = 0; turn < 30; turn++)
	{
		std::vector<double> next = pass(rows);
		rows = SwapSides(next.data(), hidden, many);
		SetPerpendicular(rows, many, hidden);
	}
	std::vector<double> next = pass(rows), small, turns;
	MultiplyRows(rows.data(), many, hidden, next.data(), many, small);
	for (uint32_t i = 0; i < many; i++)
		for (uint32_t j = 0; j < i; j++)
			small[(size_t)i * many + j] = small[(size_t)j * many + i] = (small[(size_t)i * many + j] + small[(size_t)j * many + i]) / 2;
	SplitMatrix(small, many, turns);
	MultiplyRows(turns.data(), many, many, rows.data(), hidden, change.axes);
	change.axes.resize((size_t)change.directions * hidden);
	if (g_dump)
	{
		double head[5] = { (double)count, (double)width, (double)hidden, (double)change.directions, change.ridge };
		fwrite(head, 8, 5, g_dump);
		fwrite(change.rows.data(), 4, change.rows.size(), g_dump);
		fwrite(wishes.data(), 4, wishes.size(), g_dump);
		fwrite(change.alpha.data(), 4, change.alpha.size(), g_dump);
		fwrite(change.axes.data(), 8, change.axes.size(), g_dump);
	}
	return true;
}

// What the whole change gives to the rows of x: [count][hidden].
static std::vector<double> GiveWhole(const Change& change, const std::vector<float>& x, uint32_t hidden)
{
	uint32_t count = (uint32_t)(x.size() / change.width);
	std::vector<double> match((size_t)count * change.count), out;
	#pragma omp parallel for schedule(static)
	for (int64_t t = 0; t < (int64_t)count; t++)
		for (uint32_t s = 0; s < change.count; s++)
			match[t * change.count + s] = SumPairs(x.data() + t * change.width, change.rows.data() + (size_t)s * change.width, change.width);
	MultiplyRows(match.data(), count, change.count, change.alpha.data(), hidden, out);
	return out;
}

// The part of `whole` along the first `rank` rows of `from`, laid along the same rows of `to`.
static std::vector<double> CutRank(const std::vector<double>& whole, uint32_t hidden, const std::vector<double>& from, const std::vector<double>& to, uint32_t rank)
{
	uint32_t count = (uint32_t)(whole.size() / hidden);
	std::vector<double> out(whole.size(), 0.0);
	#pragma omp parallel for schedule(static)
	for (int64_t t = 0; t < (int64_t)count; t++)
		for (uint32_t r = 0; r < rank; r++)
		{
			double along = 0;
			for (uint32_t j = 0; j < hidden; j++)
				along += whole[t * hidden + j] * from[(size_t)r * hidden + j];
			for (uint32_t j = 0; j < hidden; j++)
				out[t * hidden + j] += along * to[(size_t)r * hidden + j];
		}
	return out;
}

static double GetGive(const Climb& climb, uint32_t streams, size_t t)
{
	double sum = 0;
	for (uint32_t s = 0; s < streams; s++)
		sum += (double)climb.gives[t * streams + s] * climb.gives[t * streams + s];
	return climb.size[t] > 0 ? sum / climb.size[t] : 0;
}

static void AddSums(Sums& sums, const Climb& climb, const std::vector<double>& give, uint32_t streams, uint32_t hidden, size_t first, size_t last)
{
	for (size_t t = first; t < last; t++)
	{
		double asked = 0, given = 0, dot = 0, times = GetGive(climb, streams, t);
		for (uint32_t j = 0; j < hidden; j++)
		{
			double d = climb.wish[t * hidden + j], y = give[t * hidden + j];
			asked += d * d;
			given += y * y;
			dot += d * y;
		}
		sums.asked += times * asked;
		sums.given += times * given;
		sums.dot += times * dot;
	}
}

static void AddGiven(Climb& climb, const std::vector<double>& give, double scale, uint32_t streams, uint32_t hidden)
{
	size_t wide = (size_t)streams * hidden;
	#pragma omp parallel for schedule(static)
	for (int64_t at = 0; at < (int64_t)climb.residual.size(); at++)
	{
		size_t t = at / wide, s = at % wide / hidden, j = at % hidden;
		climb.residual[at] += (float)(climb.gives[t * streams + s] * scale * give[t * hidden + j]);
	}
}

static std::vector<double> GetChances(const float* scores, uint32_t vocab)
{
	float best = *std::max_element(scores, scores + vocab);
	std::vector<double> out(vocab);
	double total = 0;
	for (uint32_t i = 0; i < vocab; i++)
		total += out[i] = std::exp((double)scores[i] - best);
	for (double& value : out)
		value /= total;
	return out;
}

#ifndef RECALL_MAIN
#define RECALL_MAIN main
#endif
int RECALL_MAIN(int argc, char** argv)
{
	bool anyShape = false, empty = false, bad = argc < 5;
	uint32_t firstLayer = 19, rank = 16;
	double dose = 1;
	std::vector<RecallTalk> talks;
	int at = 3;
	for (; at < argc && std::string(argv[at]) != "--"; at++)
	{
		std::string text = argv[at];
		if (text == "--any-shape")
			anyShape = true;
		else if (at + 1 >= argc)
			bad = true;
		else if (text == "--memory")
			empty = !strcmp(argv[++at], "empty");
		else if (text == "--first")
			firstLayer = (uint32_t)atoi(argv[++at]);
		else if (text == "--rank")
			rank = (uint32_t)std::max(1, atoi(argv[++at]));
		else if (text == "--dose")
			dose = atof(argv[++at]);
		else if (text == "--dump")
			g_dump = fopen(argv[++at], "wb");
		else
			bad = true;
	}
	for (at++; at < argc; at++)
	{
		talks.emplace_back();
		if (!ReadTalkProbes(argv[at], talks.back()))
			return printf("talk: %s\n", argv[at]), 2;
	}
	if (bad || talks.size() < 2)
		return printf("usage: dq_recall MODEL.gguf OUT.jsonl [--memory right|empty] [--first LAYER] [--rank R] [--dose D] [--any-shape] [--dump FILE] -- TALK.txt TALK.txt...\n"), 2;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], anyShape, model, error))
		return printf("open: %s\n", error.c_str()), 2;
	const ModelConfig& c = model.config;
	FILE* out = fopen(argv[2], "w");
	if (!out)
		return printf("cannot write %s\n", argv[2]), 2;
	double begin = GetSeconds();
	const char* memory = empty ? "empty" : "right";
	uint32_t wide = GetWideDim(c), talkCount = (uint32_t)talks.size(), most = std::max(rank, 64u);
	std::vector<uint32_t> ranks = { 4, 16, 64, rank };
	std::sort(ranks.begin(), ranks.end());
	ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());

	RunState blank;
	StartRun(blank, model, STORAGE_DECODE, 1 << 16);
	auto embed = [&](const std::vector<int32_t>& tokens, std::vector<float>& residual)
	{
		residual.resize(tokens.size() * wide);
		for (size_t t = 0; t < tokens.size(); t++)
			for (uint32_t s = 0; s < c.streams; s++)
			{
				if (tokens[t] < 0 || (uint32_t)tokens[t] >= c.vocab)
					return false;
				DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[t]), c.hidden, residual.data() + t * wide + (size_t)s * c.hidden);
			}
		return true;
	};
	// Until the first layer that changes, the window of every probe stands for all the ways but the teacher.
	std::vector<Climb> climbs;
	auto addClimb = [&](uint32_t talk, uint32_t probe, Way way)
	{
		climbs.emplace_back();
		climbs.back().talk = talk;
		climbs.back().probe = probe;
		climbs.back().way = way;
	};
	for (uint32_t i = 0; i < talkCount; i++)
	{
		talks[i].run = blank;
		if (!embed(talks[i].old, talks[i].residual))
			return printf("token out of range\n"), 2;
		for (uint32_t p = 0; p < talks[i].probes.size(); p++)
			for (Way way : { WAY_WINDOW, WAY_TEACHER })
				if (way == WAY_WINDOW || IsUsed(way, talks[i].probes[p].kind))
				{
					addClimb(i, p, way);
					if (!embed(talks[i].probes[p].tokens, climbs.back().residual))
						return printf("token out of range\n"), 2;
				}
	}
	FetchCommon(model, -1);
	BlockWork work, joint;
	RunState run = blank;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		if (i == firstLayer)
		{
			std::vector<Climb> before = std::move(climbs);
			climbs.clear();
			for (Climb& one : before)
				if (one.way == WAY_TEACHER)
					climbs.push_back(std::move(one));
				else
					for (int way = 0; way < WAYS; way++)
						if (way != WAY_TEACHER && IsUsed((Way)way, talks[one.talk].probes[one.probe].kind))
						{
							addClimb(one.talk, one.probe, (Way)way);
							climbs.back().residual = one.residual;
						}
			size_t tokens = 0;
			for (const Climb& climb : climbs)
				tokens += climb.residual.size() / wide;
			printf("layer %u: %zu texts, %zu tokens\n", i, climbs.size(), tokens);
		}
		const WeightView* views[3] = { &model.layers[i].expertGate, &model.layers[i].expertUp, &model.layers[i].expertDown };
		#pragma omp parallel for schedule(dynamic, 1)
		for (int64_t e = 0; e < (int64_t)c.experts * 3; e++)
			FetchWeight(*views[e % 3], (uint32_t)(e / 3));
		for (RecallTalk& talk : talks)
		{
			work.blockDone = nullptr;
			StartBlockWork(work, talk.run, (uint32_t)talk.old.size());
			std::swap(work.residual, talk.residual);
			if (!RunFirstHalf(talk.run, work, i, talk.old.data(), error))
				return printf("run: %s\n", error.c_str()), 1;
			std::swap(work.residual, talk.residual);
		}
		bool changes = i >= firstLayer && !model.layers[i].linear;
		for (Climb& climb : climbs)
		{
			const RecallTalk& talk = talks[climb.talk];
			const Probe& probe = talk.probes[climb.probe];
			bool cold = empty && climb.way != WAY_TEACHER;
			run.position = (uint32_t)talk.old.size();
			run.linear[i] = cold ? blank.linear[i] : talk.run.linear[i];
			run.attention[i] = talk.run.attention[i];
			run.attention[i].seenFrom = climb.way == WAY_TEACHER || (climb.way == WAY_LATE && i >= firstLayer) ? 0 : run.position;
			if ((int32_t)i == c.pleLayer)
			{
				const RunState& from = cold ? blank : talk.run;
				run.ngram = from.ngram;
				run.pleHistory = from.pleHistory;
				run.pleNext = from.pleNext;
			}
			StartBlockWork(work, run, (uint32_t)probe.tokens.size());
			std::swap(work.residual, climb.residual);
			work.blockDone = nullptr;
			if (changes && climb.way >= WAY_RECALL)
				work.blockDone = [&](uint32_t)
				{
					climb.x = work.read.x;
					climb.gives.resize(work.inject.size());
					for (size_t v = 0; v < climb.gives.size(); v++)
						climb.gives[v] = 2.0f * GetSigmoid(work.inject[v] / (float)c.streams);
					climb.size.resize(work.count);
					for (uint32_t t = 0; t < work.count; t++)
						climb.size[t] = (float)SumPairs(work.residual.data() + (size_t)t * wide, work.residual.data() + (size_t)t * wide, wide);
					std::vector<float> plain = work.block;
					AttentionState all = talk.run.attention[i];
					all.seenFrom = 0;
					RunAttentionBlock(run, work, model.layers[i], all, run.position);
					climb.wish.resize(plain.size());
					for (size_t v = 0; v < plain.size(); v++)
						climb.wish[v] = work.block[v] - plain[v];
					work.block = plain;
				};
			if (!RunFirstHalf(run, work, i, probe.tokens.data(), error))
				return printf("run: %s\n", error.c_str()), 1;
			std::swap(work.residual, climb.residual);
			run.linear[i] = LinearState{};
			run.attention[i] = AttentionState{};
		}
		work.blockDone = nullptr;
		if (changes)
		{
			std::vector<std::vector<Change>> made(talkCount, std::vector<Change>(WAYS));
			std::vector<std::vector<Climb*>> of(talkCount * WAYS);
			for (Climb& climb : climbs)
				of[climb.talk * WAYS + climb.way].push_back(&climb);
			for (uint32_t n = 0; n < talkCount; n++)
				for (Way way : { WAY_RECALL, WAY_SWAPPED, WAY_WORDS })
				{
					const std::vector<Climb*>& mine = of[n * WAYS + way];
					auto get = [&](const Climb* climb) -> const Probe& { return talks[n].probes[climb->probe]; };
					int facts = 0;
					for (const Climb* climb : mine)
						if (get(climb).kind == KIND_FIT)
							facts = std::max(facts, get(climb).fact + 1);
					std::vector<Sample> samples;
					double learned = 0, guarded = 0;
					for (const Climb* climb : mine)
					{
						const Probe& probe = get(climb);
						bool guard = probe.kind == KIND_GUARD;
						if (probe.kind == KIND_CHECK || probe.kind == KIND_LEAK || (way == WAY_WORDS && !guard))
							continue;
						const Climb* asks = climb; // Whose wish it takes.
						if (way == WAY_SWAPPED && !guard)
							for (const Climb* other : mine)
								if (get(other).kind == probe.kind && get(other).phrase == probe.phrase && get(other).fact == (probe.fact + 1) % facts)
									asks = other;
						int64_t last = (int64_t)get(asks).tokens.size() - 1;
						for (size_t t = 0; t < probe.tokens.size(); t++)
						{
							Sample sample;
							sample.x = climb->x.data() + t * (climb->x.size() / probe.tokens.size());
							int64_t there = asks == climb ? (int64_t)t : std::clamp<int64_t>((int64_t)t - probe.from + get(asks).from, 0, last);
							sample.wish = guard && way != WAY_WORDS ? nullptr : asks->wish.data() + there * c.hidden;
							sample.weight = way == WAY_WORDS || guard || t >= probe.from ? 1 : 0.25;
							sample.fold = way == WAY_WORDS || probe.kind == KIND_FIT ? (guard ? probe.fact : probe.phrase) % (int)FOLDS : -1;
							(guard && way != WAY_WORDS ? guarded : learned) += sample.weight;
							samples.push_back(sample);
						}
					}
					for (Sample& sample : samples) // The guards together count as much as the questions together.
						if (!sample.wish)
							sample.weight *= learned / guarded;
					if (samples.empty())
						return printf("%s: nothing to learn from\n", talks[n].name.c_str()), 2;
					double left = 0;
					if (!MakeRecall(samples, c.heads * c.headDim, c.hidden, most, made[n][way], left))
						return printf("%s, layer %u, %s: no solution\n", talks[n].name.c_str(), i, WAY_NAMES[way]), 1;
					fprintf(out, "{\"event\":\"solve\",\"memory\":\"%s\",\"talk\":\"%s\",\"layer\":%u,\"way\":\"%s\",\"samples\":%zu,\"ridge\":%.4g,\"left_out\":%.4f}\n", memory, talks[n].name.c_str(), i, WAY_NAMES[way], samples.size(), made[n][way].ridge, left);
				}
			std::mt19937 random(31 + i);
			std::normal_distribution<double> draw;
			for (uint32_t n = 0; n < talkCount; n++)
			{
				double wanted = 0; // What the recall gave to the answers of the checks.
				for (int w = WAY_RECALL; w < WAYS; w++)
				{
					const Change& change = w == WAY_OTHER ? made[(n + 1) % talkCount][WAY_RECALL] : w == WAY_RANDOM ? made[n][WAY_RECALL] : made[n][w];
					std::vector<double> to = change.axes;
					if (w == WAY_RANDOM)
					{
						for (double& value : to)
							value = draw(random);
						SetPerpendicular(to, change.directions, c.hidden);
					}
					std::vector<uint32_t> tried = w == WAY_RECALL ? ranks : std::vector<uint32_t>{ rank };
					if (w == WAY_RECALL)
						tried.push_back(0); // The whole change.
					std::vector<Sums> checks(tried.size()), checksAll(tried.size()), leaks(tried.size());
					std::vector<std::vector<double>> gives;
					for (Climb* climb : of[n * WAYS + w])
					{
						const Probe& probe = talks[n].probes[climb->probe];
						size_t count = probe.tokens.size();
						std::vector<double> whole = GiveWhole(change, climb->x, c.hidden);
						for (size_t k = 0; k < tried.size(); k++)
						{
							uint32_t use = std::min(tried[k], change.directions);
							std::vector<double> give = use ? CutRank(whole, c.hidden, change.axes, to, use) : whole;
							if (probe.kind == KIND_CHECK)
							{
								AddSums(checks[k], *climb, give, c.streams, c.hidden, probe.from, count - 1);
								AddSums(checksAll[k], *climb, give, c.streams, c.hidden, 0, count);
							}
							if (probe.kind == KIND_LEAK)
								AddSums(leaks[k], *climb, give, c.streams, c.hidden, 0, count);
							if (tried[k] == rank)
								gives.push_back(std::move(give));
						}
						if (anyShape && w == WAY_RECALL) // As a real matrix, on what enters attn_output.
						{
							std::vector<double> matrix, sides = SwapSides(change.alpha.data(), change.count, c.hidden), byHand;
							MultiplyRows(sides.data(), c.hidden, change.count, change.rows.data(), change.width, matrix);
							std::vector<double> turned = SwapSides(matrix.data(), c.hidden, change.width);
							MultiplyRows(climb->x.data(), (uint32_t)count, change.width, turned.data(), c.hidden, byHand);
							double gap = 0, all = 0;
							for (size_t v = 0; v < whole.size(); v++)
							{
								gap += (byHand[v] - whole[v]) * (byHand[v] - whole[v]);
								all += whole[v] * whole[v];
							}
							if (all > 0)
								g_farFromMatrix = std::max(g_farFromMatrix, std::sqrt(gap / all));
						}
					}
					double scale = dose;
					for (size_t k = 0; k < tried.size(); k++)
					{
						if (tried[k] == rank && w == WAY_RECALL)
							wanted = checks[k].given;
						if (w == WAY_SWAPPED || w == WAY_WORDS || w == WAY_OTHER)
							scale = checks[k].given > 0 ? dose * std::sqrt(wanted / checks[k].given) : 0;
						auto print = [&](const char* set, const Sums& sums)
						{
							fprintf(out, "{\"event\":\"local\",\"memory\":\"%s\",\"talk\":\"%s\",\"layer\":%u,\"way\":\"%s\",\"rank\":%u,\"set\":\"%s\",\"asked\":%.8g,\"given\":%.8g,\"dot\":%.8g,\"scale\":%.6g}\n", memory, talks[n].name.c_str(), i, WAY_NAMES[w], tried[k], set, sums.asked, sums.given, sums.dot, scale / (dose != 0 ? dose : 1));
						};
						print("check", checks[k]);
						print("check_all", checksAll[k]);
						if (w == WAY_RECALL)
							print("leak", leaks[k]);
					}
					size_t next = 0;
					for (Climb* climb : of[n * WAYS + w])
						AddGiven(*climb, gives[next++], scale, c.streams, c.hidden);
				}
			}
			for (Climb& climb : climbs)
				for (std::vector<float>* list : { &climb.x, &climb.wish, &climb.gives, &climb.size })
					std::vector<float>().swap(*list);
		}
		std::vector<std::vector<float>*> residuals;
		for (RecallTalk& talk : talks)
		{
			talk.run.linear[i] = LinearState{};
			talk.run.attention[i] = AttentionState{};
			residuals.push_back(&talk.residual);
		}
		for (Climb& climb : climbs)
			residuals.push_back(&climb.residual);
		RunSecondHalf(blank, joint, i, residuals, nullptr, nullptr);
		fflush(out);
		printf("layer %u, %.1f s\n", i, GetSeconds() - begin);
		fflush(stdout);
	}

	std::stable_sort(climbs.begin(), climbs.end(), [](const Climb& a, const Climb& b) { return (a.way != WAY_TEACHER) * 2 + (a.way != WAY_WINDOW) < (b.way != WAY_TEACHER) * 2 + (b.way != WAY_WINDOW); });
	for (Climb& climb : climbs)
	{
		Probe& probe = talks[climb.talk].probes[climb.probe];
		if (probe.kind != KIND_CHECK && probe.kind != KIND_LEAK)
			continue;
		StartBlockWork(work, blank, (uint32_t)probe.tokens.size());
		std::swap(work.residual, climb.residual);
		std::vector<std::vector<float>> scores;
		ScoreBlock(work, model.headMix, { model.output }, probe.from, scores);
		if (climb.way == WAY_TEACHER)
			probe.truth = scores[0];
		if (climb.way == WAY_WINDOW)
			probe.plain = scores[0];
		uint32_t rows = (uint32_t)probe.tokens.size() - probe.from - 1; // The last row says what comes after the answer.
		std::vector<double> kl(rows), moved(rows), chance(rows), same(rows);
		#pragma omp parallel for schedule(static)
		for (int64_t t = 0; t < (int64_t)rows; t++)
		{
			std::vector<double> mine = GetChances(scores[0].data() + t * c.vocab, c.vocab), truth = GetChances(probe.truth.data() + t * c.vocab, c.vocab);
			std::vector<double> plain = climb.way == WAY_TEACHER ? truth : GetChances(probe.plain.data() + t * c.vocab, c.vocab);
			for (uint32_t v = 0; v < c.vocab; v++)
			{
				kl[t] += truth[v] > 0 ? truth[v] * std::log(truth[v] / std::max(mine[v], 1e-300)) : 0;
				moved[t] += plain[v] > 0 ? plain[v] * std::log(plain[v] / std::max(mine[v], 1e-300)) : 0;
			}
			chance[t] = mine[probe.tokens[probe.from + 1 + t]];
			same[t] = std::max_element(mine.begin(), mine.end()) - mine.begin() == std::max_element(truth.begin(), truth.end()) - truth.begin();
		}
		fprintf(out, "{\"event\":\"end\",\"memory\":\"%s\",\"talk\":\"%s\",\"way\":\"%s\",\"kind\":\"%s\",\"fact\":%d,\"phrase\":%d", memory, talks[climb.talk].name.c_str(), WAY_NAMES[climb.way], KIND_NAMES[probe.kind], probe.fact, probe.phrase);
		auto list = [&](const char* name, const std::vector<double>& values)
		{
			fprintf(out, ",\"%s\":[", name);
			for (size_t t = 0; t < values.size(); t++)
				fprintf(out, t ? ",%.6g" : "%.6g", values[t]);
			fprintf(out, "]");
		};
		list("kl", kl);
		list("moved", moved); // From the window.
		list("chance", chance);
		list("same", same);
		fprintf(out, "}\n");
		std::vector<float>().swap(work.residual);
	}
	fclose(out);
	if (g_dump)
		fclose(g_dump);
	printf("done %.1f s, change x real matrix %.2g\n", GetSeconds() - begin, g_farFromMatrix);
	return g_farFromMatrix < 1e-3 ? 0 : 1;
}
