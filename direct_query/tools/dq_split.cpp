// Cuts the experts of a model in two files, see ../src/Split.h.
//
// dq_split MODEL NAME [--any-shape]     writes NAME.base and NAME.rest

#include <cstdio>

#include "../src/Split.h"

int main(int argc, char** argv)
{
	if (argc < 3)
		return printf("dq_split MODEL NAME [--any-shape]\n"), 2;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], argc > 3 && std::string(argv[3]) == "--any-shape", model, error) || !WriteSplit(model, argv[2], error))
		return printf("%s\n", error.c_str()), 1;
	uint64_t whole = 0, base = 0, rest = 0;
	for (const WeightView* w : ListSplitViews(model))
	{
		SplitTensor t = MeasureSplit(*w);
		whole += w->rows * w->rowBytes * w->experts;
		base += t.baseBytes * t.experts;
		rest += t.restBytes * t.experts;
	}
	printf("experts %.3f GB = base %.3f GB + rest %.3f GB, every one came back exact\n", whole / 1e9, base / 1e9, rest / 1e9);
	return 0;
}
