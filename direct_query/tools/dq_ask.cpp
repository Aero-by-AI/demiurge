// Runs a token list through our executor alone and prints the next-token
// ranking, the time per token and the memory of the process.
//
// dq_ask MODEL.gguf float32|decode|fast TOKEN [TOKEN...]     (fast = decode with the fast products)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>

#include "../src/Step.h"

static void PrintMemory()
{
	std::ifstream status("/proc/self/status");
	for (std::string line; std::getline(status, line);)
	{
		if (line.rfind("VmHWM", 0) == 0 || line.rfind("VmRSS", 0) == 0 || line.rfind("RssAnon", 0) == 0 || line.rfind("RssFile", 0) == 0)
			printf("MEM\t%s\n", line.c_str());
	}
}

int main(int argc, char** argv)
{
	if (argc < 4)
		return 2;
	std::string error;
	Model model;
	auto t0 = std::chrono::steady_clock::now();
	if (!OpenModel(argv[1], false, model, error))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	g_fastMatVec = std::string(argv[2]) == "fast";
	bool decode = std::string(argv[2]) == "decode" || g_fastMatVec;
	std::vector<int32_t> tokens;
	for (int i = 3; i < argc; i++)
		tokens.push_back(atoi(argv[i]));
	RunState run;
	StartRun(run, model, decode ? STORAGE_DECODE : STORAGE_FLOAT32, (uint32_t)tokens.size());
	auto t1 = std::chrono::steady_clock::now();
	printf("OPEN\t%.3f s\n", std::chrono::duration<double>(t1 - t0).count());

	std::vector<float> logits, wide;
	for (size_t t = 0; t < tokens.size(); t++)
	{
		auto a = std::chrono::steady_clock::now();
		bool last = t + 1 == tokens.size();
		if (!StepToken(run, tokens[t], last ? &logits : nullptr, last ? &wide : nullptr, error))
		{
			printf("step %zu: %s\n", t, error.c_str());
			return 1;
		}
		auto b = std::chrono::steady_clock::now();
		printf("TOKEN\t%zu\t%d\t%.3f s\n", t, tokens[t], std::chrono::duration<double>(b - a).count());
		fflush(stdout);
	}
	std::vector<uint32_t> order(logits.size());
	std::iota(order.begin(), order.end(), 0u);
	std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](uint32_t x, uint32_t y) { return logits[x] > logits[y]; });
	for (int i = 0; i < 5; i++)
		printf("TOP\t%d\t%u\t%.6f\n", i + 1, order[i], logits[order[i]]);
	if (g_fastMatVec)
		printf("FAST\t%llu products\t%llu outputs recomputed\n", (unsigned long long)g_fastCalls, (unsigned long long)g_fastRecomputed);
	PrintMemory();
	return 0;
}
