// The output layer as wide as the model, drawn weights, on the real card against RunMatVec, the strict order.
#include <chrono>
#include <cstdio>
#include <random>

#include "../src/CardOutput.h"

int main()
{
	std::string error;
	if (!OpenCardLink(WriteCardKernels(), error))
		return printf("no card: %s\n", error.c_str()), 1;
	WeightView w;
	w.type = TYPE_Q8_0;
	w.cols = 2048;
	w.rows = 124160; // Half of the model, to fit in 1.5 GB with the copy.
	w.experts = 1;
	w.rowBytes = 64 * 34;
	uint64_t bytes = w.rows * w.rowBytes;
	uint8_t* data = (uint8_t*)malloc(bytes); // Common memory, which MADV_DONTNEED would empty: kept in `copy` for the strict order.
	std::mt19937_64 draw(9);
	std::normal_distribution<float> bell(0, 1);
	for (uint64_t i = 0; i + 8 <= bytes; i += 8)
	{
		uint64_t x = draw();
		memcpy(data + i, &x, 8);
	}
	for (uint64_t b = 0; b < bytes / 34; b++)
	{
		uint16_t half = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(0.001f + 0.01f * (float)(draw() % 1000) / 1000), 0));
		memcpy(data + b * 34, &half, 2);
	}
	w.data = data;
	uint8_t* card = (uint8_t*)malloc(bytes);
	memcpy(card, data, bytes);
	WeightView there = w;
	there.data = card;
	if (!OpenCardOutput(there, false, error))
		return printf("%s\n", error.c_str()), 1;
	uint64_t wrong = 0;
	std::vector<float> strict(w.rows), scores(w.rows);
	double best = 1e9;
	for (int round = 0; round < 3; round++)
	{
		FewInputs in;
		SetInputs(in, 1, w.cols);
		for (uint64_t i = 0; i < w.cols; i++)
			in.x[i] = bell(draw) * (round == 1 ? std::exp2f(bell(draw) * 4) : 1) * (round == 2 && i / 32 % 5 == 0 ? 0 : 1);
		ReserveDigits(in);
		QuantizeColumn(in, 0);
		for (int again = 0; again < 20; again++)
		{
			auto from = std::chrono::steady_clock::now();
			if (!RunCardOutput(there, in, 0, scores.data()))
				return puts("refused"), 1;
			best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count());
		}
		RunMatVec(STORAGE_DECODE, w, 0, in.x.data(), strict.data());
		for (uint64_t r = 0; r < w.rows; r++)
			wrong += memcmp(&strict[r], &scores[r], 4) != 0;
	}
	printf("scores %llu, different %llu; added again %llu of %llu; best time %.2f ms\n", (unsigned long long)w.rows * 3, (unsigned long long)wrong, (unsigned long long)GetCardOutput().again, (unsigned long long)GetCardOutput().products * w.rows, 1000 * best);
	fflush(stdout);
	_Exit(wrong != 0);
}
