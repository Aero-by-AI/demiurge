// The private mapping and the overlay, bit by bit, on a tiny model:
//   1. no overlay: read-only mapping x private mapping
//   2. overlay in memory x a second file rewritten on disk with the same bytes
//   3. refused overlays: right message, not one byte written
//
// test_overlay MODEL.gguf EDITED.gguf OVERLAY TOKENS.txt SCRATCH_FILE float32|decode
// DQ_FAST=1 takes the fast matrix products on both sides. SCRATCH_FILE is
// written for the refused overlays and removed.

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "Compare.h"
#include "../src/Overlay.h"
#include "../src/Step.h"

static int g_failures = 0;

static void Report(const char* what, bool ok, const std::string& detail)
{
	printf("%s\t%s\t%s\n", ok ? "ok" : "FAIL", what, detail.c_str());
	g_failures += !ok;
}

// Every token through both models: logits, wide residual and every traced value.
static bool CompareRuns(const Model& a, const Model& b, Storage storage, const std::vector<int32_t>& tokens, CompareCount& count, std::string& error)
{
	RunState runA, runB;
	StartRun(runA, a, storage, (uint32_t)tokens.size());
	StartRun(runB, b, storage, (uint32_t)tokens.size());
	for (size_t t = 0; t < tokens.size(); t++)
	{
		StepTrace traceA, traceB;
		std::vector<float> logitsA, logitsB, wideA, wideB;
		runA.trace = &traceA;
		runB.trace = &traceB;
		if (!StepToken(runA, tokens[t], &logitsA, &wideA, error) || !StepToken(runB, tokens[t], &logitsB, &wideB, error))
			return false;
		std::string where = "token " + std::to_string(t);
		CompareFloats(count, where + " trace", traceA.values.data(), traceA.values.size(), traceB.values.data(), traceB.values.size());
		CompareFloats(count, where + " wide", wideA.data(), wideA.size(), wideB.data(), wideB.size());
		CompareFloats(count, where + " logits", logitsA.data(), logitsA.size(), logitsB.data(), logitsB.size());
	}
	return true;
}

// Bytes that differ between two models with the same table.
static uint64_t CountDifferentBytes(const GgufFile& a, const GgufFile& b)
{
	uint64_t different = 0;
	for (const GgufTensor& tensor : a.tensors)
	{
		const GgufTensor* other = FindTensor(b, tensor.name);
		if (!other || other->bytes != tensor.bytes)
		{
			different += tensor.bytes;
			continue;
		}
		for (uint64_t i = 0; i < tensor.bytes; i++)
			different += tensor.data[i] != other->data[i];
	}
	return different;
}

template <typename T>
static void Put(std::string& out, T value)
{
	out.append((const char*)&value, sizeof(T));
}

static std::string MakeHead(uint32_t kind, uint64_t count)
{
	std::string out = "DQOVLY01";
	Put(out, kind);
	Put(out, count);
	return out;
}

static std::string MakePiece(const std::string& name, uint64_t offset, uint64_t length)
{
	std::string out;
	Put(out, (uint32_t)name.size());
	out += name;
	Put(out, offset);
	Put(out, length);
	return out + std::string(length < 4096 ? (size_t)length : 1, '\x01');
}

static void TestRefused(const char* what, const std::string& bytes, const std::string& expected, const std::string& scratch, const Model& original, Model& target)
{
	{
		std::ofstream file(scratch, std::ios::binary);
		file.write(bytes.data(), (std::streamsize)bytes.size());
	}
	OverlayReport report;
	std::string error;
	bool applied = ApplyOverlay(target.file, scratch, report, error);
	uint64_t written = CountDifferentBytes(original.file, target.file);
	bool ok = !applied && error.find(expected) != std::string::npos && written == 0 && report.changed == 0;
	Report(what, ok, (applied ? "ACCEPTED" : error) + ", " + std::to_string(written) + " bytes written");
	remove(scratch.c_str());
}

static void TestErrors(const std::string& path, const std::string& overlay, const std::string& scratch, const Model& original)
{
	std::string error;
	OverlayReport report;
	Model shared, target;
	if (!OpenModel(path, true, shared, error) || !OpenModel(path, true, target, error, true))
	{
		Report("open for the refused overlays", false, error);
		return;
	}
	bool applied = ApplyOverlay(shared.file, overlay, report, error);
	Report("model open read-only", !applied && error.find("read-only") != std::string::npos, error);
	CloseModel(shared);
	applied = ApplyOverlay(target.file, scratch + ".absent", report, error);
	Report("overlay that does not exist", !applied && error.find("cannot open") != std::string::npos, error);

	// The first piece is always good: a refusal must not leave it applied.
	const GgufTensor& tensor = target.file.tensors[0];
	std::string good = MakePiece(tensor.name, 0, 16);
	std::string two = MakeHead(1, 2) + good;
	TestRefused("unknown tensor", two + MakePiece("blk.0.nothing.weight", 0, 4), "does not have", scratch, original, target);
	TestRefused("range past the end", two + MakePiece(tensor.name, tensor.bytes - 4, 8), "past the end", scratch, original, target);
	TestRefused("offset past the end", two + MakePiece(tensor.name, tensor.bytes + 1, 1), "past the end", scratch, original, target);
	TestRefused("huge offset", two + MakePiece(tensor.name, UINT64_MAX, 8), "past the end", scratch, original, target);
	TestRefused("huge length", two + MakePiece(tensor.name, 0, UINT64_MAX), "truncated", scratch, original, target);
	TestRefused("pieces over the same bytes", two + MakePiece(tensor.name, 15, 4), "same bytes", scratch, original, target);
	TestRefused("missing piece", two, "truncated", scratch, original, target);
	TestRefused("bytes left over", MakeHead(1, 1) + good + "x", "after its last piece", scratch, original, target);
	TestRefused("unknown kind", MakeHead(2, 1) + good, "unknown kind", scratch, original, target);
	TestRefused("another file", "GGUF" + good, "not an overlay", scratch, original, target);
	CloseModel(target);
}

int main(int argc, char** argv)
{
	if (argc < 7)
	{
		printf("usage: test_overlay MODEL.gguf EDITED.gguf OVERLAY TOKENS.txt SCRATCH_FILE float32|decode\n");
		return 2;
	}
	std::string error;
	Model original, privateCopy, rewritten;
	if (!OpenModel(argv[1], true, original, error) || !OpenModel(argv[2], true, rewritten, error) || !OpenModel(argv[1], true, privateCopy, error, true))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	std::vector<int32_t> tokens;
	std::ifstream tokenFile(argv[4]);
	for (int32_t token; tokenFile >> token;)
		tokens.push_back(token);
	if (tokens.empty())
	{
		printf("no tokens in %s\n", argv[4]);
		return 2;
	}
	Storage storage = std::string(argv[6]) == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	g_fastMatVec = getenv("DQ_FAST") != nullptr;

	auto describe = [](const CompareCount& count) { return std::to_string(count.compared) + " values, " + std::to_string(count.different) + " different" + (count.first.empty() ? "" : ", first: " + count.first); };
	CompareCount same;
	bool ran = CompareRuns(original, privateCopy, storage, tokens, same, error);
	Report("no overlay: read-only x private", ran && same.compared > 0 && same.different == 0, ran ? describe(same) : error);

	OverlayReport report;
	bool applied = ApplyOverlay(privateCopy.file, argv[3], report, error);
	uint64_t onDisk = CountDifferentBytes(original.file, rewritten.file);
	uint64_t inMemory = CountDifferentBytes(original.file, privateCopy.file);
	uint64_t apart = CountDifferentBytes(rewritten.file, privateCopy.file);
	Report("overlay applied", applied && report.changed > 0 && report.changed == onDisk, applied ? std::to_string(report.changed) + " bytes changed in " + std::to_string(report.tensors) + " tensors" : error);
	// The read-only mapping shares the file: equal counts mean the file did not move.
	Report("bytes: memory x rewritten file", apart == 0 && inMemory == onDisk, std::to_string(apart) + " apart, " + std::to_string(inMemory) + " from the original");

	CompareCount equal, control;
	ran = CompareRuns(rewritten, privateCopy, storage, tokens, equal, error);
	Report("run: overlay x rewritten file", ran && equal.compared > 0 && equal.different == 0, ran ? describe(equal) : error);
	ran = CompareRuns(original, privateCopy, storage, tokens, control, error);
	Report("control: the edit is visible", ran && control.different > 0, ran ? describe(control) : error);
	if (g_fastMatVec)
		Report("fast products used", g_fastCalls > 0, std::to_string(g_fastCalls));

	TestErrors(argv[1], argv[3], argv[5], original);
	CloseModel(privateCopy);
	CloseModel(rewritten);
	CloseModel(original);
	printf("%s\n", g_failures ? "test_overlay FAILED" : "test_overlay passed");
	return g_failures ? 1 : 0;
}
