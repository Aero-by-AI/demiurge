// The mark that this engine gives to each file (ModelMark.h), and how long it takes. Reads headers and a few MB; runs nothing.
// test_mark [--real] MODEL.gguf ...

#include <chrono>
#include <cstring>

#include "../src/ModelMark.h"

int main(int argc, char** argv)
{
	bool anyShape = true;
	for (int i = 1; i < argc; i++)
	{
		if (!strcmp(argv[i], "--real"))
		{
			anyShape = false;
			continue;
		}
		Model model;
		ModelMark mark;
		std::string error;
		if (!OpenModel(argv[i], anyShape, model, error))
		{
			printf("%s: %s\n", argv[i], error.c_str());
			return 1;
		}
		auto begin = std::chrono::steady_clock::now();
		bool good = MakeModelMark(model, mark, error);
		double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
		CloseModel(model);
		if (!good)
		{
			printf("%s: %s\n", argv[i], error.c_str());
			return 1;
		}
		printf("%s", WriteMark(mark).c_str());
		fprintf(stderr, "%.3f s\n", seconds);
	}
	return 0;
}
