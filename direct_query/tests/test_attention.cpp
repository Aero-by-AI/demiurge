// ReadAttentionTile against one head at a time, bit by bit, in the size of the real model, and the time of both. test_attention [CONTROL]
// CONTROL 1: one value is changed on one side; the test must see it.
#include <chrono>
#include <cstdio>
#include <random>
#include "../src/Predict.h"

int main(int argc, char** argv)
{
	const uint32_t DIM = 256, STRIDE = 512, ROWS = 1910;
	bool control = argc > 1 && atoi(argv[1]) == 1;
	std::mt19937 random(9);
	std::normal_distribution<float> normal;
	std::vector<float> keys((size_t)ROWS * STRIDE), values(keys.size()), queries(TILE * DIM);
	for (std::vector<float>* list : { &keys, &values, &queries })
		for (float& v : *list)
			v = list == &queries ? normal(random) : RoundHalf(normal(random));
	uint64_t compared = 0, wrong = 0;
	double fast = 0, slow = 0;
	for (int kind = 0; kind < 6; kind++) // All seen; part of it seen; few heads; nothing much seen.
	{
		std::vector<std::vector<uint32_t>> seen(TILE);
		AttentionTile tile;
		tile.count = kind == 2 ? 3 : TILE;
		std::vector<float> got(TILE * DIM), want(TILE * DIM);
		uint32_t top = kind == 5 ? 9 : kind == 4 ? 503 : ROWS - 64;
		for (uint32_t k = 0; k < tile.count; k++)
		{
			for (uint32_t p = 0; p < top + k / 8; p++)
				if (kind % 3 != 1 || random() % 3)
					seen[k].push_back(p);
			tile.query[k] = queries.data() + k * DIM;
			tile.result[k] = got.data() + k * DIM;
			tile.seen[k] = &seen[k];
		}
		auto begin = std::chrono::steady_clock::now();
		ReadAttentionTile(tile, keys.data(), values.data(), STRIDE, DIM, 1.0f / 16);
		auto middle = std::chrono::steady_clock::now();
		for (uint32_t k = 0; k < tile.count; k++)
		{
			std::vector<float> scores(seen[k].size());
			float best = -INFINITY;
			for (size_t j = 0; j < scores.size(); j++)
				best = std::max(best, scores[j] = GetDot(tile.query[k], keys.data() + (size_t)seen[k][j] * STRIDE, DIM) * (1.0f / 16));
			double total = 0;
			for (float& s : scores)
				total += s = std::exp(s - best);
			for (size_t j = 0; j < scores.size(); j++)
				for (uint32_t i = 0; i < DIM; i++)
					want[k * DIM + i] += (float)(scores[j] / total) * values[(size_t)seen[k][j] * STRIDE + i];
		}
		slow += std::chrono::duration<double>(std::chrono::steady_clock::now() - middle).count();
		fast += std::chrono::duration<double>(middle - begin).count();
		if (control)
			got[5] = std::nextafter(got[5], 9.0f);
		compared += got.size();
		for (size_t i = 0; i < got.size(); i++)
			wrong += memcmp(&got[i], &want[i], 4) != 0;
	}
	printf("ATTENTION\t%llu results\tDIFFERENT %llu\tone at a time %.1f ms, 64 at a time %.1f ms\n", (unsigned long long)compared, (unsigned long long)wrong, slow * 1e3, fast * 1e3);
	return wrong != 0;
}
