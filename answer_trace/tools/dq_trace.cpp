// Splits the choice of the next word into one parcel per piece of the model.
// Disk and CPU only; the model file is only read.
//
// dq_trace MODEL.gguf TOKENS.txt [--mode decode|fast|float32] [--take N]
//          [--words | --path [--halves] [--top N]] [--check] [--a ID --b ID] [--block N] [--any-shape]
//   --take N   only the first N words of the text
//   --words    opens each head by the word it read; follows the whole text
//   --check    runs the last word once more without the trace and compares bits
//   --path     level 2 as well: every piece of every word, through what came after it
//   --halves   with --path: each factor of an expert carries half, instead of holding the gate
//   --top N    with --path: only the N largest pieces are printed (400; 0 prints all)
//   --block N  reads N words at a time, same bits; 0 (default): one after the other. Not with --words
//   --a --b    the two words; without them, the first and the second choice
//
// Lines: {"event":"path_piece"} and {"event":"path"} first, with --path;
//        {"event":"piece"} for each piece, {"event":"answer"} last with the
//        checks of the sum, {"event":"error"} and exit code 1 when anything fails

#include <chrono>
#include <cstdlib>
#include <cstring>

#include "../src/BlockRead.h"

int main(int argc, char** argv)
{
	std::vector<std::string> plain;
	std::string mode = "decode", error;
	bool anyShape = false, words = false, check = false, path = false, halves = false;
	long take = 0, top = 400, block = 0, a = -1, b = -1;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--any-shape")
			anyShape = true;
		else if (name == "--words")
			words = true;
		else if (name == "--path")
			path = true;
		else if (name == "--halves")
			halves = true;
		else if (name == "--top" && i + 1 < argc)
			top = atol(argv[++i]);
		else if (name == "--check")
			check = true;
		else if (name == "--block" && i + 1 < argc)
			block = atol(argv[++i]);
		else if (name == "--mode" && i + 1 < argc)
			mode = argv[++i];
		else if (name == "--take" && i + 1 < argc)
			take = atol(argv[++i]);
		else if (name == "--a" && i + 1 < argc)
			a = atol(argv[++i]);
		else if (name == "--b" && i + 1 < argc)
			b = atol(argv[++i]);
		else
			plain.push_back(name);
	}
	if (plain.size() != 2 || take < 0 || top < 0 || (words && path) || block < 0 || (words && block) || (halves && !path) || (a < 0) != (b < 0) || (mode != "decode" && mode != "fast" && mode != "float32"))
		return PrintError("usage: dq_trace MODEL.gguf TOKENS.txt [--mode decode|fast|float32] [--take N] [--words] [--check] [--a ID --b ID]");
#ifndef DQ_FAST_MATVEC
	if (mode == "fast")
		return PrintError("this program was built without the fast mode");
#endif
	g_fastMatVec = mode == "fast";

	std::vector<int32_t> tokens;
	Model model;
	if (!ReadTokens(plain[1], tokens, error) || !OpenModel(plain[0], anyShape, model, error))
		return PrintError(error);
	if (take > 0 && (size_t)take < tokens.size())
		tokens.resize((size_t)take);

	RecordedText text;
	RunState& run = text.run;
	MemoryTrace memory;
	std::vector<WordRecord>& records = text.words;
	records.resize(path ? tokens.size() : 1); // Without the path, the last word takes the only one.
	std::vector<float>&logits = text.logits, &residual = text.residual;
	StartRun(run, model, mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE, (uint32_t)tokens.size());
	if (words)
		StartTrace(memory, run, (uint32_t)tokens.size());
	auto start = std::chrono::steady_clock::now();
	bool same = true;
	auto isSame = [&](const std::vector<float>& bareLogits, const std::vector<float>& bareResidual)
	{
		return bareLogits.size() == logits.size() && bareResidual.size() == residual.size()
			&& !memcmp(bareLogits.data(), logits.data(), logits.size() * sizeof(float))
			&& !memcmp(bareResidual.data(), residual.data(), residual.size() * sizeof(float));
	};
	if (block > 0)
	{
		if (!ReadRecorded(text, model, run.storage, tokens, (uint32_t)block, false, error))
			return PrintError(error);
		if (check)
		{
			RunState bare;
			std::vector<float> bareLogits, bareResidual;
			StartRun(bare, model, run.storage, (uint32_t)tokens.size());
			if (!ReadBlocks(bare, tokens, 0, tokens.size(), (uint32_t)block, nullptr, &bareLogits, &bareResidual, error))
				return PrintError(error);
			same = isSame(bareLogits, bareResidual);
		}
	}
	for (size_t t = 0; t < tokens.size() && block == 0; t++)
	{
		bool last = t + 1 == tokens.size();
		if (last && check)
		{
			RunState bare = run;
			bare.probe = nullptr;
			bare.trace = nullptr;
			if (!StepToken(bare, tokens[t], &logits, &residual, error))
				return PrintError(error);
		}
		WordRecord& record = records[path ? t : 0];
		if (path || (last && !words))
		{
			record.probe.layers.resize(model.config.layers);
			run.probe = &record.probe;
		}
		record.step = StepTrace{};
		run.trace = last || words || path ? &record.step : nullptr;
		std::vector<float> bareLogits = std::move(logits), bareResidual = std::move(residual);
		logits.clear();
		residual.clear();
		if (!StepToken(run, tokens[t], last ? &logits : nullptr, last ? &residual : nullptr, error))
			return PrintError(error);
		if (last && check)
			same = isSame(bareLogits, bareResidual);
		if (path)
			IndexWord(record, model, tokens[t]);
		if (words)
			TraceWord(memory, run, tokens[t]);
	}
	double read = block > 0 ? text.seconds : std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

	if (a < 0)
	{
		a = std::max_element(logits.begin(), logits.end()) - logits.begin();
		b = a == 0 ? 1 : 0;
		for (size_t i = 0; i < logits.size(); i++)
			if ((long)i != a && logits[i] > logits[(size_t)b])
				b = (long)i;
	}
	if (path)
	{
		PathTrace way;
		PathWork work;
		work.halves = halves;
		start = std::chrono::steady_clock::now();
		if (!TracePath(way, work, run, records, residual, logits, (uint32_t)a, (uint32_t)b, error))
			return PrintError(error);
		double walked = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		std::string end = WritePath(way, halves) + ",\"path_seconds\":" + WriteReal(walked, 4) + "}";
		std::stable_sort(way.pieces.begin(), way.pieces.end(), [](const PathPiece& x, const PathPiece& y) { return std::fabs(x.credit) > std::fabs(y.credit); });
		for (size_t i = 0; i < way.pieces.size() && (top == 0 || i < (size_t)top); i++)
			PrintLine(WritePathPiece(way.pieces[i]));
		PrintLine(end);
	}
	AnswerTrace trace;
	start = std::chrono::steady_clock::now();
	if (!TraceAnswer(trace, run, tokens.back(), residual, logits, (uint32_t)a, (uint32_t)b, words ? &memory : nullptr, error))
		return PrintError(error);
	double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	for (const Piece& piece : trace.pieces)
		PrintLine(WritePiece(piece));
	PrintLine(WriteAnswer(trace) + ",\"words\":" + std::to_string(tokens.size()) + ",\"block\":" + std::to_string(block) + ",\"record_mb\":" + WriteReal((double)GetRecordBytes(records) / 1e6, 4) + ",\"mode\":\"" + mode + "\",\"checked\":" + (check ? "true" : "false")
		+ ",\"same_bits\":" + (same ? "true" : "false") + ",\"read_seconds\":" + WriteReal(read, 4) + ",\"trace_seconds\":" + WriteReal(spent, 4) + "}");
	CloseModel(model);
	return 0;
}
