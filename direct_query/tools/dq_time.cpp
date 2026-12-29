// Where the time of a token goes: every matrix product grouped by its shape, and the rest.
//
// dq_time MODEL.gguf TOKEN [TOKEN...]     (fast mode; the first token warms up and is left out)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>

#include "../src/Ops.h"

struct ShapeTime
{
	double seconds = 0;
	uint64_t calls = 0;
	uint64_t recomputed = 0;
	uint64_t bytes = 0;
};

inline std::map<std::string, ShapeTime> g_times;

inline double GetNow()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void TimeMatVec(Storage storage, const WeightView& w, uint64_t expert, const float* x, float* y, bool halfWeights = false)
{
	uint64_t before = g_fastRecomputed;
	double t = GetNow();
	RunMatVec(storage, w, expert, x, y, halfWeights);
	t = GetNow() - t;
	ShapeTime& s = g_times[(w.experts > 1 ? "expert " : "layer ") + std::to_string(w.rows) + "x" + std::to_string(w.cols) + " type " + std::to_string((int)w.type)];
	s.seconds += t;
	s.calls++;
	s.recomputed += g_fastRecomputed - before;
	s.bytes += w.rowBytes * w.rows;
}

#define RunMatVec TimeMatVec
#include "../src/Step.h"
#undef RunMatVec

int main(int argc, char** argv)
{
	std::string error;
	Model model;
	if (argc < 4 || !OpenModel(argv[1], false, model, error))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	g_fastMatVec = true;
	RunState run;
	StartRun(run, model, STORAGE_DECODE, (uint32_t)(argc - 2));
	std::vector<float> logits, wide;
	double total = 0;
	for (int i = 2; i < argc; i++)
	{
		if (i == 3)
		{
			g_times.clear();
			total = 0;
		}
		double t = GetNow();
		if (!StepToken(run, atoi(argv[i]), &logits, &wide, error))
		{
			printf("step: %s\n", error.c_str());
			return 1;
		}
		total += GetNow() - t;
	}
	double n = argc - 3, products = 0;
	printf("TOTAL\t%.1f ms per token\t%.0f tokens\n", 1000 * total / n, n);
	for (auto& [name, s] : g_times)
	{
		products += s.seconds;
		printf("%-28s\t%7.1f ms\t%6.1f calls\t%9.0f recomputed\t%7.1f MB\n", name.c_str(), 1000 * s.seconds / n, s.calls / n, s.recomputed / n, s.bytes / n / 1e6);
	}
	printf("rest (not products)\t%.1f ms\n", 1000 * (total - products) / n);
	return 0;
}
