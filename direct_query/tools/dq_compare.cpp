// Answers the same tokens twice from the disk, the file as it is and the file
// plus an edit, and says how far apart the two answers are. One JSON object per
// line on stdout. The model file is only read; the edit lives in this process.
// Each side reads in blocks with guess and check (Predict.h): the scores and the words
// are those of one token at a time, bit for bit.
//
// dq_compare MODEL.gguf TOKENS.txt [--overlay FILE] [--top K] [--generate N --eos ID]
//            [--mode decode|fast|float32] [--guesser MTP.gguf] [--any-shape]
//   TOKENS.txt   token ids separated by spaces
//   --overlay    edit in the format of src/Overlay.h; without it, original side only
//   --mode       fast and decode are the same here; float32 keeps the values unrounded
//   --guesser    the model's own guesser; without it, one token at a time after the question
//   --any-shape  accept models that are not the real one (tests)
//   Threads of the fast mode: OMP_NUM_THREADS.
//
// Lines: {"event":"token"} after each block, with the tokens done so far
//        {"event":"overlay"} once the edit is in place
//        {"event":"side"} at the end of each side
//        {"event":"compare"} at the end, when there is an edit
//        {"event":"error"} and exit code 1 when anything fails

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "../src/Draft.h"
#include "../src/Lines.h"
#include "../src/Overlay.h"
#include "../src/Predict.h"

struct Options
{
	std::string model;
	std::string tokens;
	std::string overlay;
	std::string guesser;
	std::string mode = "decode";
	uint32_t top = 10;
	uint32_t generate = 0;
	int64_t eos = -1;
	bool anyShape = false;
};

struct SideAnswer
{
	std::vector<float> logits; // After the prompt.
	std::vector<double> logProbs;
	std::vector<std::vector<float>> layers; // Residual after each layer, last prompt position.
};

static bool ReadNumber(const char* text, int64_t most, int64_t& value)
{
	char* end = nullptr;
	value = strtoll(text, &end, 10);
	return end != text && *end == 0 && value >= 0 && value <= most;
}

static bool ReadOptions(int argc, char** argv, Options& options, std::string& error)
{
	std::vector<std::string> plain;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i];
		if (name.rfind("--", 0) != 0)
		{
			plain.push_back(name);
			continue;
		}
		if (name == "--any-shape")
		{
			options.anyShape = true;
			continue;
		}
		const char* text = i + 1 < argc ? argv[++i] : "";
		int64_t value = 0;
		bool ok = true;
		if (name == "--overlay")
		{
			options.overlay = text;
			ok = !options.overlay.empty();
		}
		else if (name == "--guesser")
		{
			options.guesser = text;
			ok = !options.guesser.empty();
		}
		else if (name == "--mode")
		{
			options.mode = text;
			ok = options.mode == "decode" || options.mode == "fast" || options.mode == "float32";
		}
		else if (name == "--top")
		{
			ok = ReadNumber(text, 1000, value) && value > 0;
			options.top = (uint32_t)value;
		}
		else if (name == "--generate")
		{
			ok = ReadNumber(text, 100000, value);
			options.generate = (uint32_t)value;
		}
		else if (name == "--stream-from")
		{
			ok = ReadNumber(text, UINT32_MAX, value);
			g_streamFrom = (uint32_t)value;
		}
		else if (name == "--eos")
			ok = ReadNumber(text, INT32_MAX, options.eos);
		else
			ok = false;
		if (!ok)
		{
			error = "bad option: " + name + " " + text;
			return false;
		}
	}
	if (plain.size() != 2)
	{
		error = "usage: dq_compare MODEL.gguf TOKENS.txt [--overlay FILE] [--top K] [--generate N --eos ID] [--mode decode|fast|float32]";
		return false;
	}
	options.model = plain[0];
	options.tokens = plain[1];
	return true;
}

// kB as the system gives them; null where /proc does not exist.
static std::string WriteMemory()
{
	const char* names[3] = { "VmHWM", "RssAnon", "RssFile" };
	std::string values[3] = { "null", "null", "null" };
	std::ifstream status("/proc/self/status");
	for (std::string line; std::getline(status, line);)
	{
		for (int i = 0; i < 3; i++)
		{
			std::string head = std::string(names[i]) + ":";
			if (line.rfind(head, 0) == 0)
				values[i] = std::to_string(strtoull(line.c_str() + head.size(), nullptr, 10));
		}
	}
	return "{\"VmHWM_kB\":" + values[0] + ",\"RssAnon_kB\":" + values[1] + ",\"RssFile_kB\":" + values[2] + "}";
}

static std::vector<double> GetLogProbs(const std::vector<float>& logits)
{
	double peak = *std::max_element(logits.begin(), logits.end());
	double total = 0;
	for (float value : logits)
		total += std::exp((double)value - peak);
	double shift = peak + std::log(total);
	std::vector<double> out(logits.size());
	for (size_t i = 0; i < logits.size(); i++)
		out[i] = (double)logits[i] - shift;
	return out;
}

// The first of the highest: the same choice on both sides when values tie.
static int32_t GetBest(const std::vector<float>& logits)
{
	return (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static std::string WriteTop(const SideAnswer& answer, uint32_t top)
{
	const std::vector<float>& logits = answer.logits;
	std::vector<uint32_t> order(logits.size());
	std::iota(order.begin(), order.end(), 0u);
	size_t count = std::min<size_t>(top, order.size());
	std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](uint32_t a, uint32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
	std::string out = "[";
	for (size_t i = 0; i < count; i++)
	{
		if (i)
			out += ",";
		out += "{\"id\":" + std::to_string(order[i]) + ",\"logit\":" + WriteReal(logits[order[i]]) + ",\"prob\":" + WriteReal(std::exp(answer.logProbs[order[i]])) + "}";
	}
	return out + "]";
}

// Runs the prompt and the continuation on an open model and prints the side.
static bool RunSide(const Options& options, const Model& model, const char* side, const std::vector<int32_t>& tokens, SideAnswer& answer, std::string& error)
{
	const ModelConfig& c = model.config;
	for (int32_t token : tokens)
	{
		if (token < 0 || (uint32_t)token >= c.vocab)
		{
			error = "token " + std::to_string(token) + " is not in the vocabulary";
			return false;
		}
	}
	Storage storage = options.mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	PredictOptions predict;
	predict.generate = std::max(options.generate, 1u); // The first word comes with the prompt.
	if (options.eos >= 0)
		predict.stops.push_back((int32_t)options.eos);
	RunState run;
	StartRun(run, model, storage, (uint32_t)tokens.size() + predict.generate + predict.most + 1);

	DraftModel draft;
	DraftRun drafter;
	Guesser guesser;
	uint32_t known = 0; // Positions the guesser saw with the main model's own state.
	bool guessing = !options.guesser.empty() && options.generate > 1;
	if (guessing)
	{
		if (!OpenDraft(options.guesser, model, draft, error))
			return false;
		StartDraft(drafter, model, draft, storage);
		guesser.start = [&](const int32_t* last, const float* hidden, uint32_t count, int32_t& guess, float& chance)
		{
			CutDraft(drafter, known);
			RunDraft(drafter, last, hidden, count, guess, chance);
			known = drafter.position;
		};
		guesser.follow = [&](int32_t token, int32_t& guess, float& chance)
		{
			std::vector<float> hidden = drafter.hidden;
			RunDraft(drafter, &token, hidden.data(), 1, guess, chance);
		};
	}

	size_t total = tokens.size() + predict.generate - 1; // The last word is never fed back.
	size_t done = 0;
	double begin = GetSeconds(), last = begin;
	auto report = [&](size_t count)
	{
		double now = GetSeconds();
		done += count;
		PrintLine("{\"event\":\"token\",\"side\":\"" + std::string(side) + "\",\"index\":" + std::to_string(done) + ",\"of\":" + std::to_string(total) + ",\"seconds\":" + WriteReal(now - last) + "}");
		last = now;
	};
	PredictResult result;
	if (!RunPredict(run, tokens, predict, guessing ? &guesser : nullptr, result, error, [&](const PredictRound& round) { report(round.accepted + 1); }, [&](uint32_t count) { report(count - done); }))
		return false;
	double seconds = GetSeconds() - begin;
	if (!result.finite)
	{
		error = "the " + std::string(side) + " side gave scores that are not numbers";
		return false;
	}
	answer.logits = std::move(result.promptScores);
	answer.logProbs = GetLogProbs(answer.logits);
	answer.layers = std::move(result.promptLayers);
	std::vector<int32_t> words = std::move(result.tokens);
	bool ended = result.stopped && options.generate > 0;
	if (result.stopped || options.generate == 0)
		words.pop_back();
	uint64_t guesses = 0, accepted = 0;
	for (const PredictRound& round : result.rounds)
	{
		guesses += round.guesses;
		accepted += round.accepted;
	}

	std::string list = "[";
	for (size_t i = 0; i < words.size(); i++)
		list += (i ? "," : "") + std::to_string(words[i]);
	PrintLine("{\"event\":\"side\",\"side\":\"" + std::string(side) + "\",\"mode\":\"" + options.mode + "\",\"top\":" + WriteTop(answer, options.top)
		+ ",\"continuation\":" + list + "],\"ended\":" + (ended ? "true" : "false") + ",\"tokens\":" + std::to_string(done)
		+ ",\"seconds_per_token\":" + WriteReal(seconds / (double)done) + ",\"prompt_seconds\":" + WriteReal(result.promptSeconds) + ",\"guesses\":" + std::to_string(guesses) + ",\"accepted\":" + std::to_string(accepted) + ",\"memory\":" + WriteMemory() + "}");
	return true;
}

// KL(a || b), in nats.
static double GetDivergence(const std::vector<double>& a, const std::vector<double>& b)
{
	double sum = 0;
	for (size_t i = 0; i < a.size(); i++)
		sum += std::exp(a[i]) * (a[i] - b[i]);
	return sum;
}

// |b - a| / |a| and the cosine between a and b.
static std::string WriteLayer(size_t layer, const std::vector<float>& a, const std::vector<float>& b)
{
	double sizeA = 0, sizeB = 0, product = 0, gap = 0;
	for (size_t i = 0; i < a.size() && i < b.size(); i++)
	{
		double x = a[i], y = b[i];
		sizeA += x * x;
		sizeB += y * y;
		product += x * y;
		gap += (y - x) * (y - x);
	}
	double none = std::numeric_limits<double>::quiet_NaN(); // Written as null.
	double distance = sizeA > 0 ? std::sqrt(gap / sizeA) : none;
	double cosine = sizeA > 0 && sizeB > 0 ? product / (std::sqrt(sizeA) * std::sqrt(sizeB)) : none;
	return "{\"layer\":" + std::to_string(layer) + ",\"distance\":" + WriteReal(distance) + ",\"cosine\":" + WriteReal(cosine) + "}";
}

static void PrintComparison(const SideAnswer& original, const SideAnswer& edited)
{
	double gap = 0;
	for (size_t i = 0; i < original.logits.size(); i++)
		gap = std::max(gap, std::fabs((double)edited.logits[i] - (double)original.logits[i]));
	std::string layers = "[";
	for (size_t i = 0; i < original.layers.size(); i++)
		layers += (i ? "," : "") + WriteLayer(i, original.layers[i], edited.layers[i]);
	int32_t first = GetBest(original.logits);
	int32_t second = GetBest(edited.logits);
	PrintLine("{\"event\":\"compare\",\"first_changed\":" + std::string(first != second ? "true" : "false")
		+ ",\"first_original\":" + std::to_string(first) + ",\"first_edited\":" + std::to_string(second)
		+ ",\"kl_original_edited\":" + WriteReal(GetDivergence(original.logProbs, edited.logProbs))
		+ ",\"kl_edited_original\":" + WriteReal(GetDivergence(edited.logProbs, original.logProbs))
		+ ",\"max_logit_difference\":" + WriteReal(gap) + ",\"layers\":" + layers + "]}");
}

int main(int argc, char** argv)
{
	Options options;
	std::vector<int32_t> tokens;
	std::string error;
	if (!ReadOptions(argc, argv, options, error) || !ReadTokens(options.tokens, tokens, error))
		return PrintError(error);

	Model model;
	SideAnswer original, edited;
	// The edited side opens first only to refuse a bad overlay before the long run.
	OverlayReport report;
	bool twice = !options.overlay.empty();
	if (twice)
	{
		bool ok = OpenModel(options.model, options.anyShape, model, error, true) && ApplyOverlay(model.file, options.overlay, report, error);
		CloseModel(model);
		if (!ok)
			return PrintError(error);
	}
	if (!OpenModel(options.model, options.anyShape, model, error))
		return PrintError(error);
	bool ok = RunSide(options, model, "original", tokens, original, error);
	CloseModel(model);
	if (!ok)
		return PrintError(error);
	if (!twice)
		return 0;

	if (!OpenModel(options.model, options.anyShape, model, error, true) || !ApplyOverlay(model.file, options.overlay, report, error))
		return PrintError(error);
	PrintLine("{\"event\":\"overlay\",\"tensors\":" + std::to_string(report.tensors) + ",\"pieces\":" + std::to_string(report.pieces)
		+ ",\"bytes\":" + std::to_string(report.bytes) + ",\"changed\":" + std::to_string(report.changed) + "}");
	ok = RunSide(options, model, "edited", tokens, edited, error);
	CloseModel(model);
	if (!ok)
		return PrintError(error);
	PrintComparison(original, edited);
	return 0;
}
