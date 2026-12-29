// Reader and binding, ours x original engine text: configuration, tensor
// table, operator -> tensor table, and sampled rows of every bound operator.
// Reads headers and a few rows only, so it also serves A3-A5 on the real file.
//
// test_bind MODEL.gguf [--any-shape] [rowsPerOperator]

#include <cstdio>
#include <cstdlib>
#include <random>

#include "Compare.h"
#include "../src/ModelBind.h"
#include "oracle_api.h"

int main(int argc, char** argv)
{
	if (argc < 2)
		return 2;
	std::string path = argv[1];
	bool anyShape = false;
	int rowsPerOperator = 8;
	for (int i = 2; i < argc; i++)
	{
		if (std::string(argv[i]) == "--any-shape")
			anyShape = true;
		else
			rowsPerOperator = atoi(argv[i]);
	}

	std::string error;
	OracleOptions options;
	options.any_geometry = anyShape;
	options.max_context = 1;
	options.open_ngram = false;
	OracleModel* oracle = OracleOpen(path, options, error);
	if (!oracle)
	{
		printf("oracle: %s\n", error.c_str());
		return 2;
	}
	Model model;
	if (!OpenModel(path, anyShape, model, error))
	{
		printf("ours: %s\n", error.c_str());
		return 2;
	}

	int different = 0;
	std::string theirConfig = OracleConfigText(oracle), ourConfig = FormatConfig(model.config);
	if (theirConfig != ourConfig)
	{
		different++;
		printf("config differs\n--- original\n%s--- ours\n%s", theirConfig.c_str(), ourConfig.c_str());
	}

	std::vector<OracleTensor> theirTensors = OracleTensors(oracle);
	different += theirTensors.size() != model.file.tensors.size();
	for (size_t i = 0; i < theirTensors.size() && i < model.file.tensors.size(); i++)
	{
		const OracleTensor& a = theirTensors[i];
		const GgufTensor& b = model.file.tensors[i];
		if (a.name != b.name || a.type != b.type || a.dims != b.dims || a.shard != b.shard || a.file_offset != b.fileOffset || a.bytes != b.bytes)
		{
			different++;
			printf("tensor %s differs\n", a.name.c_str());
		}
	}

	std::vector<OracleBinding> theirs = OracleBindings(oracle);
	BindingList ours = ListBindings(model);
	different += theirs.size() != ours.size();
	std::mt19937_64 random(7);
	CompareCount rows;
	for (size_t i = 0; i < theirs.size() && i < ours.size(); i++)
	{
		const OracleBinding& a = theirs[i];
		const WeightView& b = *ours[i].second;
		if (a.op != ours[i].first || a.tensor != b.tensor || a.type != b.type || a.cols != b.cols || a.rows != b.rows || a.experts != b.experts || a.shard != b.shard || a.file_offset != b.fileOffset)
		{
			different++;
			printf("binding %s differs\n", a.op.c_str());
			continue;
		}
		for (int n = 0; n < rowsPerOperator; n++)
		{
			// First and last row always, the others drawn.
			uint64_t expert = n == 0 ? 0 : n == 1 ? b.experts - 1 : random() % b.experts;
			uint64_t row = n == 0 ? 0 : n == 1 ? b.rows - 1 : random() % b.rows;
			std::vector<float> expected, got(b.cols);
			if (!OracleReadBoundRow(oracle, i, expert, row, expected) || !DecodeRow(b.type, GetWeightRow(b, expert, row), b.cols, got.data()))
				different++;
			CompareFloats(rows, a.op, expected.data(), expected.size(), got.data(), got.size());
		}
	}
	std::string name = path.substr(path.find_last_of("/\\") + 1);
	printf("BIND\t%s\ttensors %zu\toperators %zu\tDIFFERENT %d\trow floats %llu\tDIFFERENT %llu\n", name.c_str(), theirTensors.size(), theirs.size(), different, (unsigned long long)rows.compared, (unsigned long long)rows.different);

	// Without --any-shape both must refuse a tiny model.
	if (anyShape)
	{
		options.any_geometry = false;
		Model refused;
		OracleModel* theirRefused = OracleOpen(path, options, error);
		bool ourRefused = !OpenModel(path, false, refused, error);
		if (theirRefused || !ourRefused)
		{
			different++;
			printf("the known-model check let a tiny model through\n");
		}
		if (theirRefused)
			OracleClose(theirRefused);
		CloseModel(refused);
	}
	OracleClose(oracle);
	CloseModel(model);
	return different || rows.different ? 1 : 0;
}
