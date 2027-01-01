// A file with a tensor or a setting that the engine does not use is refused, by its name; the good ones open as before.
// The header is changed in memory only. Reads headers, no weights, so it also serves the real files.
//
// test_leftovers MODEL.gguf [--real]             the cases
// test_leftovers MODEL.gguf [--real] --dump      the configuration and what every operator reads, to compare two engines
// test_leftovers MODEL.gguf --real --draft FILE  does the guesser open?

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../src/Draft.h"

typedef std::function<void(GgufFile&)> Change;

static int g_wrong = 0;

// OpenModel, with the header changed on the way.
static bool OpenChanged(const std::string& path, bool anyShape, const Change& change, Model& model, std::string& error)
{
	model = Model{};
	if (!ReadGguf(path, model.file, error))
		return false;
	if (change)
		change(model.file);
	return ReadConfig(model.file, anyShape, model.config, error) && BindModel(model, error);
}

// expected: a piece of the message, or null when the file has to open.
static void Check(const std::string& path, bool anyShape, const char* name, const Change& change, const char* expected)
{
	Model model;
	std::string error;
	bool opened = OpenChanged(path, anyShape, change, model, error);
	bool right = expected ? !opened && error.find(expected) != std::string::npos : opened;
	g_wrong += !right;
	printf("%s\t%s\t%s\n", right ? "ok" : "WRONG", name, opened ? "opened" : error.c_str());
	CloseModel(model);
}

static Change AddTensors(std::vector<std::string> names)
{
	return [names](GgufFile& file)
	{
		for (const std::string& name : names)
		{
			GgufTensor extra = file.tensors[0];
			extra.name = name;
			file.tensorIndex[name] = file.tensors.size();
			file.tensors.push_back(extra);
		}
	};
}

static Change SetKey(const std::string& key, std::vector<uint64_t> items, bool isArray)
{
	return [=](GgufFile& file)
	{
		GgufValue value;
		value.itemType = isArray ? GGUF_BOOL : GGUF_U32;
		value.isArray = isArray;
		value.unsignedItems = items;
		file.metadata[key] = value;
	};
}

static void Dump(const Model& model)
{
	printf("%s", FormatConfig(model.config).c_str());
	for (const auto& [name, view] : ListBindings(model))
		printf("%s\t%s\t%u\t%llu\t%llu\t%llu\t%llu\t%u\t%llu\n", name.c_str(), view->tensor.c_str(), view->type, (unsigned long long)view->cols, (unsigned long long)view->rows,
			(unsigned long long)view->experts, (unsigned long long)view->rowBytes, view->shard, (unsigned long long)view->fileOffset);
}

int main(int argc, char** argv)
{
	std::string path = argc > 1 ? argv[1] : "", draftPath, error;
	bool anyShape = true, dump = false;
	for (int i = 2; i < argc; i++)
	{
		if (!strcmp(argv[i], "--real"))
			anyShape = false;
		else if (!strcmp(argv[i], "--dump"))
			dump = true;
		else if (!strcmp(argv[i], "--draft") && i + 1 < argc)
			draftPath = argv[++i];
	}
	Model model;
	if (!OpenChanged(path, anyShape, nullptr, model, error))
	{
		printf("WRONG\tthe file as it is\t%s\n", error.c_str());
		return 1;
	}
	if (!draftPath.empty())
	{
		DraftModel draft;
		bool opened = OpenDraft(draftPath, model, draft, error);
		printf("guesser\t%s\n", opened ? "opened" : error.c_str());
		CloseGguf(draft.file);
		CloseModel(model);
		return opened ? 0 : 1;
	}
	if (dump)
	{
		Dump(model);
		CloseModel(model);
		return 0;
	}
	ModelConfig c = model.config;
	CloseModel(model);

	std::string after = "blk." + std::to_string(c.layers) + ".extra.weight", last = "blk." + std::to_string(c.layers - 1) + ".ffn_norm.weight";
	std::string far = "blk." + std::to_string(c.allLayers) + ".extra.weight", longer = "blk." + std::to_string(c.layers) + "0.extra.weight";
	std::vector<uint64_t> kinds(c.allLayers), other;
	for (uint32_t i = 0; i < c.allLayers; i++)
		kinds[i] = IsLinearLayer(c, i);
	other = kinds;
	other[c.layers - 1] ^= 1;
	auto check = [&](const char* name, const Change& change, const char* expected) { Check(path, anyShape, name, change, expected); };

	check("the file as it is", nullptr, nullptr);
	check("a bias in a layer", AddTensors({ "blk.0.attn_q.bias" }), "blk.0.attn_q.bias");
	check("a tensor in the last layer", AddTensors({ last }), last.c_str());
	check("a tensor outside the layers", AddTensors({ "extra.weight" }), "extra.weight");
	check("five tensors", AddTensors({ "a.weight", "b.weight", "c.weight", "d.weight", "e.weight" }), "a.weight, b.weight, c.weight and 2 more");
	check("a tensor of the guesser", AddTensors({ after }), c.draftLayers ? nullptr : after.c_str());
	check("a layer after all", AddTensors({ far }), far.c_str());
	check("a layer whose number starts like the guesser's", AddTensors({ longer }), longer.c_str());
	check("a setting of the model", SetKey("qwen4exp.attention.scale", { 2 }, false), "qwen4exp.attention.scale");
	check("a setting known not to matter", SetKey("qwen4exp.ple.image_token_id", { 7 }, false), nullptr);
	check("a setting of nobody's arithmetic", SetKey("general.something", { 7 }, false), nullptr);
	check("the kinds of the layers, right", SetKey("qwen4exp.attention.recurrent_layers", kinds, true), nullptr);
	check("the kinds of the layers, one changed", SetKey("qwen4exp.attention.recurrent_layers", other, true), "another kind");
	check("the kinds of the layers, one missing", SetKey("qwen4exp.attention.recurrent_layers", std::vector<uint64_t>(kinds.begin() + 1, kinds.end()), true), "every layer");
	printf("LEFTOVERS\t%d wrong\n", g_wrong);
	return g_wrong ? 1 : 0;
}
