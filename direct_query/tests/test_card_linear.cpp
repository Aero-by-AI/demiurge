// The matrices of the linear layers, as large as in the model, drawn weights, on the real card.
// test_card_linear bits [bad]   four layers against the strict order, with hard inputs; bad: a changed digit, that has to show
// test_card_linear time         30 layers in turn, with 1.5 ms of work between the products, card and processor, by share of the processor
#include <chrono>
#include <cstdio>
#include <random>
#include <string>

#include "../src/CardLinear.h"

static double Now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static WeightView Draw(uint64_t cols, uint64_t rows, uint64_t seed, bool wide)
{
	WeightView w;
	w.type = TYPE_Q8_0;
	w.cols = cols;
	w.rows = rows;
	w.experts = 1;
	w.rowBytes = cols / 32 * 34;
	uint8_t* data = (uint8_t*)aligned_alloc(4096, (rows * w.rowBytes + 4095) / 4096 * 4096);
	uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
	for (uint64_t i = 0; i + 8 <= rows * w.rowBytes; i += 8)
	{
		x ^= x << 13; x ^= x >> 7; x ^= x << 17;
		memcpy(data + i, &x, 8);
	}
	for (uint64_t b = 0; b < rows * w.rowBytes / 34; b++)
	{
		x ^= x << 13; x ^= x >> 7; x ^= x << 17;
		float scale = 0.001f + 0.00001f * (float)(x % 1000);
		if (wide)
			scale = x >> 60 == 0 ? 0 : scale * std::exp2f((float)(int)(x >> 32 & 15) - 12);
		uint16_t half = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(scale), 0));
		memcpy(data + b * 34, &half, 2);
	}
	w.data = data;
	return w;
}

int main(int argc, char** argv)
{
	std::string mode = argc > 1 ? argv[1] : "bits", error;
	bool bad = argc > 2;
	if (!OpenCardLink(WriteCardKernels(), error))
		return printf("no card: %s\n", error.c_str()), 1;
	size_t count = mode == "time" ? 30 : 4;
	std::vector<LayerWeights> layers(count);
	std::vector<const LayerWeights*> list;
	#pragma omp parallel for
	for (size_t i = 0; i < count; i++)
	{
		WeightView fused = Draw(2048, 12288, 2 * i + 1, i % 2 && mode == "bits");
		layers[i].ssmQkv = CutRows(fused, 0, 8192);
		layers[i].ssmGate = CutRows(fused, 8192, 4096);
		layers[i].ssmOut = Draw(4096, 2048, 2 * i + 2, i % 2 && mode == "bits");
	}
	for (LayerWeights& layer : layers)
		list.push_back(&layer);
	double share = getenv("SHARE") ? atof(getenv("SHARE")) : 0;
	double shareOut = getenv("SHARE_OUT") ? atof(getenv("SHARE_OUT")) : share;
	if (!OpenCardLinear(list, share, shareOut, error))
		return printf("%s\n", error.c_str()), 1;
	std::mt19937_64 draw(9);
	std::normal_distribution<float> bell(0, 1);
	auto fill = [&](FewInputs& in, uint64_t cols, int kind)
	{
		SetInputs(in, 1, cols);
		for (uint64_t i = 0; i < cols; i++)
			in.x[i] = bell(draw) * (kind == 1 ? std::exp2f(bell(draw) * 4) : 1) * (kind == 2 && i / 32 % 5 == 0 ? 0 : 1);
		if (kind == 3) // The second half takes away what the first one gives, when the weights repeat it.
			for (uint64_t i = cols / 2; i < cols; i++)
				in.x[i] = -in.x[i - cols / 2];
		ReserveDigits(in);
		QuantizeColumn(in, 0);
	};
	std::vector<Product> others;
	std::vector<float> qkv(8192), gate(4096), out(2048);
	FewInputs a, b;
	if (mode == "bits")
	{
		if (!bad) // Rows whose halves are the same, for the kind that cancels.
			for (LayerWeights& layer : layers)
				for (WeightView* w : { &layer.ssmQkv, &layer.ssmOut })
					for (uint64_t r = 0; r < w->rows; r += 7)
						memcpy((uint8_t*)w->data + r * w->rowBytes + w->rowBytes / 2, w->data + r * w->rowBytes, w->rowBytes / 2);
		for (size_t i = 0; i < count && !bad; i++) // Sent again, as they changed.
			GetCardLink().copyIn(GetCardLinear().qkv[i].weights, layers[i].ssmQkv.data, GetCardLinear().qkv[i].rows * layers[i].ssmQkv.rowBytes),
			GetCardLink().copyIn(GetCardLinear().out[i].weights, layers[i].ssmOut.data, GetCardLinear().out[i].rows * layers[i].ssmOut.rowBytes);
		if (bad)
			((uint8_t*)layers[0].ssmQkv.data)[100 * layers[0].ssmQkv.rowBytes + 40] ^= 64;
		uint64_t wrong = 0, all = 0;
		for (int round = 0; round < 24; round++)
		{
			const LayerWeights& l = layers[round % count];
			fill(a, 2048, round / 4 % 4);
			fill(b, 4096, round / 4 % 4);
			if (!RunCardLinear(STORAGE_DECODE, GetCardLinear().qkv[round % count], 0, l.ssmQkv, qkv.data(), &l.ssmGate, gate.data(), a, others) ||
				!RunCardLinear(STORAGE_DECODE, GetCardLinear().out[round % count], 1, l.ssmOut, out.data(), nullptr, nullptr, b, others))
				return puts("refused"), 1;
			auto check = [&](const WeightView& w, const FewInputs& in, const std::vector<float>& got)
			{
				std::vector<float> strict(w.rows);
				RunMatVec(STORAGE_DECODE, w, 0, in.x.data(), strict.data());
				for (uint64_t r = 0; r < w.rows; r++)
					wrong += memcmp(&strict[r], &got[r], 4) != 0;
				all += w.rows;
			};
			check(l.ssmQkv, a, qkv);
			check(l.ssmGate, a, gate);
			check(l.ssmOut, b, out);
		}
		printf("share %.2f: results %llu, different %llu; added again %llu, refused %llu\n", share, (unsigned long long)all, (unsigned long long)wrong, (unsigned long long)GetCardLinear().again, (unsigned long long)GetCardLinear().refused);
		fflush(stdout);
		_Exit(wrong != 0);
	}
	fill(a, 2048, 0);
	fill(b, 4096, 0);
	auto rest = [] { double until = Now() + 0.0015; while (Now() < until); };
	for (int side = 0; side < 2; side++)
	{
		double first = 0, second = 0;
		const int ROUNDS = 30;
		for (int round = -3; round < ROUNDS; round++)
			for (size_t i = 0; i < count; i++)
			{
				const LayerWeights& l = layers[i];
				double t0 = Now();
				if (side)
					RunCardLinear(STORAGE_DECODE, GetCardLinear().qkv[i], 0, l.ssmQkv, qkv.data(), &l.ssmGate, gate.data(), a, others);
				else
				{
					others.clear();
					AddProduct(others, l.ssmQkv, 0, a, qkv.data());
					AddProduct(others, l.ssmGate, 0, a, gate.data());
					RunProducts(STORAGE_DECODE, others);
				}
				double t1 = Now();
				rest();
				double t2 = Now();
				if (side)
				{
					if (!RunCardLinear(STORAGE_DECODE, GetCardLinear().out[i], 1, l.ssmOut, out.data(), nullptr, nullptr, b, others))
					{
						AddProduct(others, l.ssmOut, 0, b, out.data());
						RunProducts(STORAGE_DECODE, others);
					}
				}
				else
				{
					others.clear();
					AddProduct(others, l.ssmOut, 0, b, out.data());
					RunProducts(STORAGE_DECODE, others);
				}
				if (round >= 0)
				{
					first += t1 - t0;
					second += Now() - t2;
				}
				rest();
				others.clear();
			}
		printf("%s share %.2f out %.2f: ms for a word: qkv and gate %.2f, out %.2f, both %.2f\n", side ? "card" : "processor", side ? share : 0, side ? shareOut : 0, 1000 * first / ROUNDS, 1000 * second / ROUNDS, 1000 * (first + second) / ROUNDS);
	}
	CardLinear& s = GetCardLinear();
	printf("trips %llu, again %llu; a trip: sending %.3f ms, waiting %.3f ms\n", (unsigned long long)s.products, (unsigned long long)s.again, 1000 * s.sending / s.products, 1000 * s.waiting / s.products);
	fflush(stdout);
	_Exit(0);
}
