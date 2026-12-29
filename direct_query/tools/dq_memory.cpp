// Reads a text from the disk, on the CPU, and says how long each head of the
// memory layers holds each word. One JSON object per line on stdout. The model
// file is only read.
//
// dq_memory MODEL.gguf TOKENS.txt [--mode decode|fast|float32] [--any-shape]
//   TOKENS.txt   token ids separated by spaces
//   Threads of the fast mode: OMP_NUM_THREADS.
//
// Lines: {"event":"token"} after each word, {"event":"layer"} per layer at the end,
//        {"event":"memory"} last, with the two checks of the arithmetic,
//        {"event":"error"} and exit code 1 when anything fails

#include <chrono>

#include "../src/MemoryTrace.h"

int main(int argc, char** argv)
{
	std::vector<std::string> plain;
	std::string mode = "decode", error;
	bool anyShape = false;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--any-shape")
			anyShape = true;
		else if (name == "--mode" && i + 1 < argc)
			mode = argv[++i];
		else
			plain.push_back(name);
	}
	if (plain.size() != 2 || (mode != "decode" && mode != "fast" && mode != "float32"))
		return PrintError("usage: dq_memory MODEL.gguf TOKENS.txt [--mode decode|fast|float32]");
#ifndef DQ_FAST_MATVEC
	if (mode == "fast")
		return PrintError("this program was built without the fast mode");
#endif
	g_fastMatVec = mode == "fast";

	std::vector<int32_t> tokens;
	Model model;
	if (!ReadTokens(plain[1], tokens, error) || !OpenModel(plain[0], anyShape, model, error))
		return PrintError(error);
	if (tokens.size() < 2)
		return PrintError("the text needs at least two words");

	RunState run;
	MemoryTrace trace;
	StartRun(run, model, mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE, (uint32_t)tokens.size());
	StartTrace(trace, run, (uint32_t)tokens.size());
	double seconds = 0;
	for (size_t t = 0; t < tokens.size(); t++)
	{
		auto start = std::chrono::steady_clock::now();
		StepTrace step;
		run.trace = &step;
		if (!StepToken(run, tokens[t], nullptr, nullptr, error))
			return PrintError(error);
		TraceWord(trace, run, tokens[t]);
		run.trace = nullptr;
		double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		seconds += spent;
		PrintLine("{\"event\":\"token\",\"index\":" + std::to_string(t + 1) + ",\"of\":" + std::to_string(tokens.size()) + ",\"seconds\":" + WriteReal(spent, 4) + "}");
	}
	CheckMemory(trace, run);
	for (uint32_t i = 0; i < model.config.layers; i++)
		PrintLine(WriteLayerTrace(trace.layers[i], i, trace.words));
	std::vector<double> ages(TRACE_AGES.begin(), TRACE_AGES.end()), bins(TRACE_BINS.begin(), TRACE_BINS.end());
	PrintLine("{\"event\":\"memory\",\"words\":" + std::to_string(trace.words) + ",\"mode\":\"" + mode + "\",\"ages\":" + WriteReals(ages.data(), ages.size(), 4)
		+ ",\"bins\":" + WriteReals(bins.data(), bins.size(), 4) + ",\"settled\":" + std::to_string(std::min(TRACE_SETTLED, trace.total - 1))
		+ ",\"memory_gap\":" + WriteReal(trace.memoryGap, 4) + ",\"share_gap\":" + WriteReal(trace.shareGap, 4)
		+ ",\"seconds_per_token\":" + WriteReal(seconds / (double)trace.words, 4) + "}");
	CloseModel(model);
	return 0;
}
