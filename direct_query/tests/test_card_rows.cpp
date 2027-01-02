// The products of the experts on an AMD card (DemiResidentRowsV1) against the ordered sum of the processor, bit by bit, with
// drawn weights. No model. Needs libdemi_hip.so beside it (demiurge_kit/build_card.sh).
// test_card_rows [bad]   bad: one code of one input is changed for the card, that has to show. DEMI_ROWS_OLD=1: the kernel of before.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

#include "../src/CardLink.h"

struct Shape { unsigned matrices, rows, cols, fanout; };

static uint64_t g_state = 88172645463325252ull;
static uint64_t Draw() { g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17; return g_state; }

int main(int argc, char**)
{
	std::string error;
	if (!OpenCardLink("", error) || !EnterCard())
		return printf("no card: %s\n", error.c_str()), 2;
	if (!g_residentRows)
		return printf("the module of the card has no products for the experts\n"), 2;
	// The two products of a token with 8 experts, in two widths, then rows shorter than a wave, lengths that are not a power
	// of two, one row alone, and the longest row it takes.
	const Shape shapes[] = { { 16, 512, 2048, 2 }, { 8, 2048, 512, 1 }, { 16, 1024, 2048, 2 }, { 8, 2048, 1024, 1 }, { 2, 7, 32, 2 }, { 3, 130, 64, 1 }, { 2, 50, 256, 1 }, { 3, 65, 96, 1 }, { 2, 33, 1120, 1 }, { 1, 1, 2048, 1 }, { 2, 9, 4096, 1 } };
	const char* kinds[] = { "drawn", "halves that cancel", "wide range of scales", "zeros" };
	uint64_t compared = 0, wrong = 0;
	double took = 0;
	for (const Shape& shape : shapes)
		for (int kind = 0; kind < 4; kind++)
		{
			const unsigned blocks = shape.cols / 32, inputs = shape.matrices / shape.fanout;
			const size_t rowBytes = (size_t)blocks * 34, matrixBytes = rowBytes * shape.rows;
			std::vector<uint8_t> weights(matrixBytes * shape.matrices), digits((size_t)inputs * shape.cols);
			std::vector<double> scales((size_t)inputs * blocks);
			for (size_t b = 0; b < weights.size() / 34; b++)
			{
				float scale = 0.001f + 0.00001f * (float)(Draw() % 1000);
				if (kind == 2)
					scale *= std::exp2f((float)(Draw() % 24) - 14) * (Draw() % 2 ? 1 : -1);
				uint16_t half = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(kind == 3 && Draw() % 3 ? 0.0f : scale), 0));
				memcpy(&weights[b * 34], &half, 2);
				for (int j = 0; j < 32; j++)
					weights[b * 34 + 2 + j] = (uint8_t)Draw();
			}
			for (uint8_t& digit : digits)
				digit = (uint8_t)(kind == 3 ? 127 : Draw() % 255); // 127 is the zero of the codes.
			for (double& scale : scales)
				scale = (double)(0.001f + 0.00001f * (float)(Draw() % 1000)) * (kind == 2 ? std::exp2((double)(Draw() % 40) - 20) : 1);
			if (kind == 1 && blocks > 1) // The second half takes away what the first one gives: the exact sum is 0, or the last block alone.
			{
				const size_t half = blocks / 2;
				for (size_t r = 0; r < (size_t)shape.rows * shape.matrices; r++)
					memcpy(&weights[r * rowBytes + half * 34], &weights[r * rowBytes], half * 34);
				for (unsigned t = 0; t < inputs; t++)
					for (size_t b = 0; b < half; b++)
					{
						scales[t * (size_t)blocks + half + b] = scales[t * (size_t)blocks + b];
						for (int j = 0; j < 32; j++)
							digits[t * (size_t)shape.cols + (half + b) * 32 + j] = (uint8_t)(254 - digits[t * (size_t)shape.cols + b * 32 + j]);
					}
			}
			// The processor: block by block, item by item (RunStrictDigits).
			std::vector<float> truth((size_t)shape.matrices * shape.rows), got(truth.size());
			for (size_t at = 0; at < truth.size(); at++)
			{
				const size_t t = at / shape.rows / shape.fanout;
				double sum = 0;
				for (unsigned b = 0; b < blocks; b++)
				{
					const uint8_t* w = &weights[at * rowBytes + b * 34];
					uint16_t half;
					memcpy(&half, w, 2);
					const double scale = scales[t * blocks + b] * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
					for (int j = 0; j < 32; j++)
						sum += scale * (((int)digits[t * shape.cols + b * 32 + j] - 127) * (int)(int8_t)w[2 + j]);
				}
				truth[at] = (float)sum;
			}
			if (argc > 1)
				digits[3] = digits[3] == 254 ? 0 : 254;
			CardAddress room = 0;
			if (GetCardLink().allocate(&room, weights.size()) || GetCardLink().copyIn(room, weights.data(), weights.size()))
				return printf("the card gave no room\n"), 2;
			std::vector<CardAddress> places;
			for (unsigned m = 0; m < shape.matrices; m++)
				places.push_back(room + m * matrixBytes);
			auto before = std::chrono::steady_clock::now();
			int answer = g_residentRows(places.data(), shape.matrices, shape.rows, shape.cols, shape.fanout, digits.data(), scales.data(), got.data());
			took += std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
			GetCardLink().release(room);
			if (answer)
				return printf("the card answered %d\n", answer), 2; // Not the 1 of other bits, that the control waits for.
			uint64_t bad = 0;
			for (size_t at = 0; at < truth.size(); at++)
				bad += memcmp(&truth[at], &got[at], 4) != 0;
			if (bad)
				printf("FAIL %u matrices of %u x %u, %s: %llu of %zu other bits\n", shape.matrices, shape.rows, shape.cols, kinds[kind], (unsigned long long)bad, truth.size());
			compared += truth.size();
			wrong += bad;
		}
	printf("%s %llu results, %llu with other bits, %.1f ms on the card\n", wrong ? "FAIL" : "PASS", (unsigned long long)compared, (unsigned long long)wrong, took * 1e3);
	return wrong != 0;
}
