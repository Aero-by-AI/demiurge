// A2: every token through both executors; logits, wide residual, the residual
// after every layer, all block inputs/outputs and the final state, bit by bit.
//
// test_step MODEL.gguf TOKENS.txt float32|decode [yarnFactor yarnOriginal] [--control]
// --control runs ours in the OTHER storage mode: the test must then see differences.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>

#include "Compare.h"
#include "../src/Step.h"
#include "oracle_api.h"

static std::string firstDifference; // In the order of the calculation.

static void NoteFirst(const CompareCount& count)
{
	if (firstDifference.empty())
		firstDifference = count.first;
}

static void CompareTraces(CompareCount& layers, CompareCount& inner, const std::string& where, const OracleTrace& expected, const StepTrace& got)
{
	if (expected.marks.size() != got.marks.size())
	{
		inner.different++;
		if (inner.first.empty())
			inner.first = where + ": number of dumps differs";
		return;
	}
	for (size_t i = 0; i < expected.marks.size(); i++)
	{
		const OracleTrace::Mark& a = expected.marks[i];
		const StepTrace::Mark& b = got.marks[i];
		std::string name = where + " layer " + std::to_string(a.layer) + " " + a.name;
		if (std::string(a.name) != b.name || a.layer != b.layer)
		{
			inner.different++;
			if (inner.first.empty())
				inner.first = name + ": ours dumped " + b.name;
			return;
		}
		bool isLayer = std::string(a.name) == "res_layer";
		CompareFloats(isLayer ? layers : inner, name, expected.values.data() + a.start, a.count, got.values.data() + b.start, b.count);
		NoteFirst(isLayer ? layers : inner);
	}
}

static void TraceFinalState(RunState& run, StepTrace& trace)
{
	run.trace = &trace;
	for (uint32_t i = 0; i < run.model->config.layers; i++)
	{
		if (run.model->layers[i].linear)
		{
			TraceReals(run, "ssm_conv", i, run.linear[i].conv);
			TraceReals(run, "ssm_state", i, run.linear[i].memory);
			continue;
		}
		TraceReals(run, "kv_k", i, run.attention[i].keys);
		TraceReals(run, "kv_v", i, run.attention[i].values);
		TraceReals(run, "index_k", i, run.attention[i].indexKeys);
		TraceReals(run, "block_k", i, run.attention[i].blockKeys);
	}
	if (run.model->config.pleLayer >= 0)
	{
		// The reference keeps the oldest first; ours is a ring.
		size_t split = (size_t)run.pleNext * GetWideDim(run.model->config);
		std::vector<float> history(run.pleHistory.begin() + split, run.pleHistory.end());
		history.insert(history.end(), run.pleHistory.begin(), run.pleHistory.begin() + split);
		TraceReals(run, "ple_history", -1, history);
		std::vector<float> window = { (float)run.ngram.previous[0], (float)run.ngram.previous[1] };
		TraceReals(run, "ngram_history", -1, window);
	}
	run.trace = nullptr;
}

int main(int argc, char** argv)
{
	if (argc < 4)
		return 2;
	std::string path = argv[1];
	std::vector<int32_t> tokens;
	std::ifstream list(argv[2]);
	for (int32_t token; list >> token;)
		tokens.push_back(token);
	bool decode = std::string(argv[3]) == "decode";
	bool control = std::string(argv[argc - 1]) == "--control";
	bool yarn = argc - control >= 6;
	float yarnFactor = yarn ? (float)atof(argv[4]) : 1.0f;
	uint32_t yarnOriginal = yarn ? (uint32_t)atoi(argv[5]) : 0;
	uint32_t maxContext = (uint32_t)tokens.size();
	// DQ_FAST=1: our side takes the fast matrix products; the original stays as it is.
	g_fastMatVec = getenv("DQ_FAST") != nullptr;

	std::string error;
	OracleOptions options;
	options.any_geometry = true;
	options.yarn_factor = yarnFactor;
	options.yarn_original = yarnOriginal;
	options.max_context = maxContext;
	options.decode_storage = decode;
	OracleModel* oracle = OracleOpen(path, options, error);
	if (!oracle)
	{
		printf("oracle: %s\n", error.c_str());
		return 2;
	}
	Model model;
	if (!OpenModel(path, true, model, error))
	{
		printf("ours: %s\n", error.c_str());
		return 2;
	}
	model.config.ropeScale.factor = yarnFactor;
	model.config.ropeScale.originalContext = yarnOriginal;
	RunState run;
	StartRun(run, model, decode != control ? STORAGE_DECODE : STORAGE_FLOAT32, maxContext);
	MemoryProbe probe; // On in every run: watching the memory must not change one bit.
	probe.layers.resize(model.config.layers);
	run.probe = &probe;

	CompareCount logitCount, wideCount, layerCount, innerCount, stateCount;
	uint32_t sparseCalls = 0, attentionCalls = 0;
	std::set<int> expertsSeen;
	uint64_t notFinite = 0;
	float lowest = INFINITY, highest = -INFINITY;
	// The second pass is short and checks Reset.
	for (int pass = 0; pass < 2; pass++)
	{
		size_t count = pass ? 12 : tokens.size();
		for (size_t t = 0; t < count; t++)
		{
			std::string where = "pass " + std::to_string(pass) + " token " + std::to_string(t);
			std::vector<float> theirLogits, theirWide, ourLogits, ourWide;
			OracleTrace theirTrace;
			StepTrace ourTrace;
			run.trace = &ourTrace;
			bool theirOk = OracleStep(oracle, tokens[t], theirLogits, theirWide, &theirTrace, error);
			bool ourOk = StepToken(run, tokens[t], &ourLogits, &ourWide, error);
			run.trace = nullptr;
			if (!theirOk || !ourOk)
			{
				printf("%s failed: %s\n", where.c_str(), error.c_str());
				return 2;
			}
			CompareTraces(layerCount, innerCount, where, theirTrace, ourTrace);
			CompareFloats(wideCount, where + " wide", theirWide.data(), theirWide.size(), ourWide.data(), ourWide.size());
			CompareFloats(logitCount, where + " logits", theirLogits.data(), theirLogits.size(), ourLogits.data(), ourLogits.size());
			// What the run went through, read from the oracle's side.
			for (const OracleTrace::Mark& mark : theirTrace.marks)
			{
				if (std::string(mark.name) == "visible")
				{
					attentionCalls++;
					sparseCalls += mark.count < t + 1;
				}
				if (std::string(mark.name) == "experts")
					for (size_t i = 0; i < mark.count; i++)
						expertsSeen.insert((int)theirTrace.values[mark.start + i]);
			}
			for (float value : theirLogits)
			{
				notFinite += !std::isfinite(value);
				lowest = std::min(lowest, value);
				highest = std::max(highest, value);
			}
		}
		if (pass == 0)
		{
			// One past the context: both must refuse.
			std::vector<float> a, b;
			if (OracleStep(oracle, tokens[0], a, b, nullptr, error) || StepToken(run, tokens[0], &a, &b, error))
				stateCount.different++;
			if (OracleStep(oracle, -1, a, b, nullptr, error) || StepToken(run, -1, &a, &b, error))
				stateCount.different++;
		}
		OracleTrace theirState;
		StepTrace ourState;
		OracleDumpState(oracle, theirState);
		if (model.config.pleLayer < 0)
			theirState.marks.resize(theirState.marks.size() - 2); // Unused history of the reference.
		TraceFinalState(run, ourState);
		CompareTraces(stateCount, stateCount, "state after pass " + std::to_string(pass), theirState, ourState);
		OracleReset(oracle);
		ResetState(run);
	}
	OracleClose(oracle);
	CloseModel(model);

	const CompareCount* parts[5] = { &layerCount, &innerCount, &wideCount, &logitCount, &stateCount };
	uint64_t compared = 0, different = 0;
	for (const CompareCount* part : parts)
	{
		compared += part->compared;
		different += part->different;
		NoteFirst(*part);
	}
	std::string name = path.substr(path.find_last_of("/\\") + 1);
	name = name.substr(0, name.find_first_of("-."));
	printf("A2%s\t%s\t%s\tyarn %s\ttokens %zu+12\tcompared %llu (logits %llu, wide %llu, layers %llu, inner %llu, state %llu)\tDIFFERENT %llu\n",
		control ? " control" : "", name.c_str(), decode ? "decode" : "float32", yarn ? argv[4] : "off", tokens.size(),
		(unsigned long long)compared, (unsigned long long)logitCount.compared, (unsigned long long)wideCount.compared,
		(unsigned long long)layerCount.compared, (unsigned long long)innerCount.compared, (unsigned long long)stateCount.compared,
		(unsigned long long)different);
	printf("\tran: indexer pruned in %u of %u attention calls, %zu experts used, logits %.3f..%.3f, not finite %llu\n",
		sparseCalls, attentionCalls, expertsSeen.size(), lowest, highest, (unsigned long long)notFinite);
	if (different)
		printf("\tfirst: %s\n", firstDifference.c_str());
	if (g_fastMatVec)
	{
		printf("\tfast: %llu products took the fast path, %llu outputs recomputed in the exact order\n",
			(unsigned long long)g_fastCalls, (unsigned long long)g_fastRecomputed);
		if (decode != control && g_fastCalls == 0)
		{
			printf("\tDQ_FAST asked, but no product took the fast path (built without DQ_FAST_MATVEC?)\n");
			return 2;
		}
	}
	if (control)
		return different ? 0 : 1; // Blind test: seeing nothing is the failure.
	bool useful = sparseCalls > 0 && notFinite == 0 && highest > lowest;
	if (!useful)
		printf("\tthe run did not exercise what it must\n");
	return different || !useful ? 1 : 0;
}
