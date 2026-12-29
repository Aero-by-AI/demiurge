// Prints what our reader sees in a model, as TSV, and decodes chosen rows.
// Uses src/ only. Touches headers and the asked rows, nothing else.
//
// dq_inspect MODEL-00001-of-0000N.gguf OUTPUT_DIR [--any-shape] [--rows LIST.tsv]
//   OUTPUT_DIR/config.txt    key=value, reals as raw bits
//   OUTPUT_DIR/tensors.tsv   name type dims shard offset bytes
//   OUTPUT_DIR/bindings.tsv  operator tensor type cols rows experts shard offset
//   OUTPUT_DIR/rows.bin      float32 rows of LIST.tsv (tensor expert row), back to back

#include <cstdio>
#include <fstream>
#include <sstream>

#include "../src/ModelBind.h"

int main(int argc, char** argv)
{
	if (argc < 3)
	{
		fprintf(stderr, "usage: dq_inspect MODEL.gguf OUTPUT_DIR [--any-shape] [--rows LIST.tsv]\n");
		return 2;
	}
	std::string out = std::string(argv[2]) + "/";
	std::string rowList;
	bool anyShape = false;
	for (int i = 3; i < argc; i++)
	{
		if (std::string(argv[i]) == "--any-shape")
			anyShape = true;
		else if (std::string(argv[i]) == "--rows" && i + 1 < argc)
			rowList = argv[++i];
	}

	std::string error;
	GgufFile file;
	if (!ReadGguf(argv[1], file, error))
	{
		fprintf(stderr, "read: %s\n", error.c_str());
		return 1;
	}
	std::ofstream tensors(out + "tensors.tsv", std::ios::binary);
	for (const GgufTensor& tensor : file.tensors)
	{
		tensors << tensor.name << '\t';
		if (std::string(GetTypeName(tensor.type)) == "UNKNOWN")
			tensors << tensor.type << '\t';
		else
			tensors << GetTypeName(tensor.type) << '\t';
		for (size_t d = 0; d < tensor.dims.size(); d++)
			tensors << (d ? "x" : "") << tensor.dims[d];
		tensors << '\t' << tensor.shard << '\t' << tensor.fileOffset << '\t' << tensor.bytes << '\n';
	}
	tensors.close();
	printf("%zu shards, %zu tensors\n", file.shards.size(), file.tensors.size());

	uint64_t rowCount = 0;
	if (!rowList.empty())
	{
		std::ifstream list(rowList);
		std::ofstream rows(out + "rows.bin", std::ios::binary);
		std::string line;
		while (std::getline(list, line))
		{
			std::istringstream fields(line);
			std::string name;
			uint64_t expert = 0, row = 0;
			if (!(fields >> name >> expert >> row))
				continue;
			const GgufTensor* tensor = FindTensor(file, name);
			uint64_t cols = tensor && !tensor->dims.empty() ? tensor->dims[0] : 0;
			uint64_t rowsPerExpert = tensor && tensor->dims.size() > 1 ? tensor->dims[1] : 1;
			uint64_t experts = tensor && tensor->dims.size() > 2 ? tensor->dims[2] : 1;
			std::vector<float> values(cols);
			if (row >= rowsPerExpert || expert >= experts || cols == 0 || !DecodeRow(tensor->type, tensor->data + (expert * rowsPerExpert + row) * GetRowBytes(tensor->type, cols), cols, values.data()))
			{
				fprintf(stderr, "cannot decode: %s\n", line.c_str());
				return 1;
			}
			rows.write((const char*)values.data(), (std::streamsize)(cols * 4));
			rowCount++;
		}
		printf("%llu rows decoded\n", (unsigned long long)rowCount);
	}
	CloseGguf(file);

	Model model;
	if (!OpenModel(argv[1], anyShape, model, error))
	{
		fprintf(stderr, "bind: %s\n", error.c_str());
		return 1;
	}
	std::ofstream config(out + "config.txt", std::ios::binary);
	config << FormatConfig(model.config);
	std::ofstream bindings(out + "bindings.tsv", std::ios::binary);
	BindingList list = ListBindings(model);
	for (const auto& [name, view] : list)
		bindings << name << '\t' << view->tensor << '\t' << GetTypeName(view->type) << '\t' << view->cols << '\t' << view->rows << '\t' << view->experts << '\t' << view->shard << '\t' << view->fileOffset << '\n';
	printf("%zu operators bound\n", list.size());
	CloseModel(model);
	return 0;
}
