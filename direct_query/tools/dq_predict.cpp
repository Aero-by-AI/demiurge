// Answers from the disk with guess and check (Predict.h). One JSON object per line.
//
// dq_predict MODEL.gguf TOKENS.txt [--guesser MTP.gguf] [--most N] [--generate N] [--stop ID]...
//            [--probe [--states FILE] | --random]
//   --states: per token, 3 floats (chance of the first word, of the second, entropy) and the
//             state after each layer, sum of its streams, as 16-bit floats: [layers][hidden]; then the last one whole.
//            [--mode fast|float32] [--prompt-block N] [--limit P] [--whole-output] [--check] [--any-shape]
//   without --guesser: one token per round, no guessing.
//   --whole-output: the guesser reads the whole output matrix, to check the small one.
//   --readings FOLDER: keeps the prompt already read there, and goes on from the longest one that starts like this prompt.
//   --check: runs the same text again one token at a time through StepToken; every token must come from the same scores.

#include "../src/Draft.h"
#include "../src/Lines.h"
#include "../src/Predict.h"

int main(int argc, char** argv)
{
	if (argc < 3)
		return PrintError("usage: dq_predict MODEL.gguf TOKENS.txt [options]");
#ifdef DQ_SLICES
	atexit(PrintSlices);
#endif
	PredictOptions options;
	ReadingStore readings;
	std::string guesserPath, mode = "fast", error;
	bool wholeOutput = false, check = false, anyShape = false;
	FILE* states = nullptr;
	uint64_t cacheBytes = 0, splitBytes = 0;
	std::string split;
	uint32_t cacheReaders = 16;
	for (int i = 3; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--check")
			check = true;
		else if (name == "--probe")
			options.probe = true;
		else if (name == "--random")
			options.randomGuesses = true;
		else if (name == "--steady")
			options.learn = false;
		else if (name == "--whole-output")
			wholeOutput = true;
		else if (name == "--any-shape")
			anyShape = true;
		else if (i + 1 >= argc)
			return PrintError("option without a value: " + name);
		else if (name == "--guesser")
			guesserPath = argv[++i];
		else if (name == "--readings")
			readings.folder = argv[++i];
		else if (name == "--most")
			options.most = (uint32_t)atoi(argv[++i]);
		else if (name == "--generate")
			options.generate = (uint32_t)atoi(argv[++i]);
		else if (name == "--stop")
			options.stops.push_back(atoi(argv[++i]));
		else if (name == "--mode")
			mode = argv[++i];
		else if (name == "--prompt-block")
			options.promptBlock = std::max(1, atoi(argv[++i]));
		else if (name == "--readers")
			g_streamReaders = std::max(1, atoi(argv[++i]));
		else if (name == "--slots")
			g_streamSlots = std::max(8, atoi(argv[++i]));
		else if (name == "--fetch-again")
			g_fetchAgain = (uint32_t)atoi(argv[++i]);
		else if (name == "--cache-gb")
			cacheBytes = (uint64_t)(atof(argv[++i]) * 1e9);
		else if (name == "--split")
			split = argv[++i];
		else if (name == "--split-gb")
			splitBytes = (uint64_t)(atof(argv[++i]) * 1e9);
		else if (name == "--cache-readers")
			cacheReaders = (uint32_t)std::max(1, atoi(argv[++i]));
		else if (name == "--cache-life")
			GetExpertCache().life = std::max(1.0, atof(argv[++i]));
		else if (name == "--cache-guesses")
			GetExpertCache().guesses = (uint32_t)atoi(argv[++i]);
		else if (name == "--cache-ahead")
			GetExpertCache().ahead = (uint32_t)std::max(1, atoi(argv[++i]));
		else if (name == "--cache-learn")
			GetExpertCache().learn = (float)atof(argv[++i]);
		else if (name == "--stream-from")
			g_streamFrom = (uint32_t)atoi(argv[++i]);
		else if (name == "--limit")
			options.check = options.ask = atof(argv[++i]);
		else if (name == "--routes")
		{
			if (!(g_routeLog = fopen(argv[++i], "wb")))
				return PrintError("cannot write the routes");
		}
		else if (name == "--states")
		{
			if (!(states = fopen(argv[++i], "wb")))
				return PrintError("cannot write the states");
		}
		else
			return PrintError("unknown option " + name);
	}
	if (options.generate == 0 || (mode != "fast" && mode != "float32"))
		return PrintError("bad option value");
	Storage storage = mode == "fast" ? STORAGE_DECODE : STORAGE_FLOAT32;
	std::vector<int32_t> tokens;
	Model model;
	DraftModel draft;
	if (!ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], anyShape, model, error))
		return PrintError(error);
	if (!split.empty() && !cacheBytes)
		return PrintError("--split needs --cache-gb: without it the answer reads the whole experts");
	if (!split.empty() && !OpenSplit(model, split, splitBytes, error))
		return PrintError(error);
	if (!split.empty())
		g_streamFrom = 1;
	if (cacheBytes && !OpenExpertCache(model, cacheBytes, cacheReaders))
		return PrintError("the experts cannot be kept in memory");
	if (!guesserPath.empty() && !OpenDraft(guesserPath, model, draft, error))
		return PrintError(error);

	if (!readings.folder.empty())
	{
		readings.key = MakeReadingKey(model, storage, guesserPath, "");
		options.readings = &readings;
	}
	RunState run;
	StartRun(run, model, storage, (uint32_t)tokens.size() + options.generate + options.most + 1);
	DraftRun drafter;
	Guesser guesser;
	uint32_t known = 0; // Positions the guesser saw with the main model's own state.
	if (!guesserPath.empty())
	{
		double begin = GetSeconds();
		StartDraft(drafter, model, draft, storage);
		drafter.whole = wholeOutput;
		PrintLine("{\"event\":\"guesser\",\"seconds\":" + WriteReal(GetSeconds() - begin, 4) + "}");
		guesser.runnerUp = &drafter.runnerUp;
		guesser.attention = &drafter.attention;
		guesser.resume = [&](uint32_t position) { drafter.position = known = position; };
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
	if (states)
		options.keep = [&](const std::vector<std::vector<float>>& layers, const float* scores)
		{
			const ModelConfig& c = model.config;
			float top[2] = { -INFINITY, -INFINITY };
			for (uint32_t i = 0; i < c.vocab; i++)
				if (scores[i] > top[1])
				{
					top[1] = std::min(top[0], scores[i]);
					top[0] = std::max(top[0], scores[i]);
				}
			double total = 0, mean = 0;
			for (uint32_t i = 0; i < c.vocab; i++)
			{
				double e = std::exp((double)scores[i] - top[0]);
				total += e;
				mean += e * ((double)scores[i] - top[0]);
			}
			float head[3] = { (float)(1 / total), (float)(std::exp((double)top[1] - top[0]) / total), (float)(std::log(total) - mean / total) };
			fwrite(head, 4, 3, states);
			std::vector<_Float16> row;
			for (const std::vector<float>& wide : layers)
				for (uint32_t i = 0; i < c.hidden; i++)
				{
					float sum = 0;
					for (uint32_t s = 0; s < c.streams; s++)
						sum += wide[(size_t)s * c.hidden + i];
					row.push_back((_Float16)sum);
				}
			for (float value : layers.back())
				row.push_back((_Float16)value);
			fwrite(row.data(), 2, row.size(), states);
		};
	PredictResult result;
	auto progress = [&](const PredictRound& round)
	{
		std::string line, second;
		for (float chance : round.runnersUp)
			second += (second.empty() ? "" : ",") + WriteReal(chance, 5);
		for (auto& [guess, chance] : round.line)
			line += (line.empty() ? "[" : ",[") + std::to_string(guess) + "," + WriteReal(chance, 5) + "]";
		PrintLine("{\"event\":\"round\",\"guesses\":" + std::to_string(round.guesses) + ",\"accepted\":" + std::to_string(round.accepted) + ",\"seconds\":" + WriteReal(round.seconds, 4) + ",\"guess_seconds\":" + WriteReal(round.guessSeconds, 4) + ",\"calls\":" + std::to_string(round.calls) + ",\"experts\":" + std::to_string(round.experts) + ",\"disk\":" + std::to_string(round.diskBytes) + ",\"guess_disk\":" + std::to_string(round.guessDiskBytes) + ",\"line\":[" + line + "],\"runner_up\":[" + second + "]}");
	};
	if (g_routeLog)
	{
		const ModelConfig& c = model.config;
		uint32_t head[5] = { c.layers, c.experts, c.expertsUsed, ROUTE_AHEAD, ROUTE_TOP };
		fwrite("DQROUTE1", 1, 8, g_routeLog);
		fwrite(head, 4, 5, g_routeLog);
	}
	if (!RunPredict(run, tokens, options, guesserPath.empty() ? nullptr : &guesser, result, error, progress))
		return PrintError(error);
	if (g_routeLog)
		fclose(g_routeLog);
	if (states)
		fclose(states);

	std::string parts;
	for (int i = 0; i < PART_COUNT; i++)
		parts += std::string(",\"") + PART_NAMES[i] + "\":" + WriteReal(result.promptParts[i], 4);
	PrintLine("{\"event\":\"prompt\",\"tokens\":" + std::to_string(tokens.size()) + ",\"block\":" + std::to_string(options.promptBlock) + ",\"seconds\":" + WriteReal(result.promptSeconds, 5) + ",\"disk\":" + std::to_string(result.promptDisk) + ",\"experts_read\":" + std::to_string(result.promptExperts) + ",\"guessed\":" + std::to_string(result.promptGuessed) + ",\"right\":" + std::to_string(result.promptRight) + parts + "}");
	double seconds = 0, guessSeconds = 0;
	uint64_t guesses = 0, accepted = 0;
	for (const PredictRound& round : result.rounds)
	{
		seconds += round.seconds;
		guessSeconds += round.guessSeconds;
		guesses += round.guesses;
		accepted += round.accepted;
	}
	std::string ids, chances;
	for (int32_t token : result.tokens)
		ids += (ids.empty() ? "" : ",") + std::to_string(token);
	for (auto& [chance, right] : result.chances)
		chances += (chances.empty() ? "[" : ",[") + WriteReal(chance, 3) + "," + (right ? "1]" : "0]");
	std::string made;
	for (int i = 0; i < PART_COUNT; i++)
		made += std::string(i ? ",\"" : "\"") + PART_NAMES[i] + "\":" + WriteReal(1000 * result.answerParts[i] / std::max<size_t>(1, result.rounds.size()), 4);
	PrintLine("{\"event\":\"parts_ms\"," + made + "}");
	const ExpertCache& cache = GetExpertCache();
	if (cacheBytes)
		PrintLine("{\"event\":\"cache\",\"experts\":" + std::to_string(cache.entries.size()) + ",\"hits\":" + std::to_string(cache.hits) + ",\"early\":" + std::to_string(cache.early) + ",\"misses\":" + std::to_string(cache.misses) + "}");
	if (!split.empty())
		PrintLine("{\"event\":\"split\",\"base_bytes\":" + std::to_string(GetSplit().held) + ",\"pieces\":" + std::to_string(GetSplit().pieces) + ",\"rest_bytes\":" + std::to_string(GetSplit().bytes) + ",\"failed\":" + std::to_string(GetSplit().failed) + "}");
	size_t after = result.tokens.size() - 1;
	std::string line = "{\"event\":\"answer\",\"mode\":\"" + mode + "\",\"prompt_tokens\":" + std::to_string(tokens.size()) + ",\"prompt_seconds\":" + WriteReal(result.promptSeconds, 5);
	line += ",\"tokens\":[" + ids + "],\"seconds\":" + WriteReal(seconds, 5) + ",\"guess_seconds\":" + WriteReal(guessSeconds, 5) + ",\"seconds_per_token\":" + WriteReal(after ? seconds / after : 0, 5);
	line += ",\"rounds\":" + std::to_string(result.rounds.size()) + ",\"guesses\":" + std::to_string(guesses) + ",\"accepted\":" + std::to_string(accepted) + ",\"redone\":" + WriteReal((double)g_fewRecomputed / std::max<uint64_t>(1, g_fewOutputs), 4) + ",\"shift\":" + WriteReal(result.shift, 4);
	if (options.readings)
		PrintLine("{\"event\":\"reading\",\"reused\":" + std::to_string(readings.reused) + ",\"load_seconds\":" + WriteReal(readings.loadSeconds, 4) + ",\"save_seconds\":" + WriteReal(readings.saveSeconds, 4) + ",\"saved_bytes\":" + std::to_string(readings.savedBytes) + ",\"problem\":" + (readings.problem.empty() ? "false" : "true") + "}");
	PrintLine(line + ",\"stopped\":" + (result.stopped ? "true" : "false") + ",\"chances\":[" + chances + "]}");

	if (check)
	{
		g_fastMatVec = mode == "fast";
		RunState plain;
		StartRun(plain, model, storage, (uint32_t)(tokens.size() + result.tokens.size()));
		std::vector<float> scores;
		double begin = GetSeconds();
		for (size_t t = 0; t < tokens.size(); t++)
			if (!StepToken(plain, tokens[t], t + 1 == tokens.size() ? &scores : nullptr, nullptr, error))
				return PrintError(error);
		uint64_t wrong = 0;
		double middle = GetSeconds();
		for (size_t i = 0; i < result.tokens.size(); i++)
		{
			wrong += FindBest(scores.data(), scores.size()) != result.tokens[i] || HashScores(scores.data(), scores.size()) != result.marks[i];
			if (i + 1 < result.tokens.size() && !StepToken(plain, result.tokens[i], &scores, nullptr, error))
				return PrintError(error);
		}
		double end = GetSeconds();
		PrintLine("{\"event\":\"check\",\"tokens\":" + std::to_string(result.tokens.size()) + ",\"different\":" + std::to_string(wrong) + ",\"prompt_seconds\":" + WriteReal(middle - begin, 5) + ",\"seconds_per_token\":" + WriteReal(after ? (end - middle) / after : 0, 5) + "}");
		return wrong ? 1 : 0;
	}
	return 0;
}
