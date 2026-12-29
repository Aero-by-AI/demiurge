// FastRows.h on real weights, against the processor bit by bit, and how fast it reads them.
//
// test_fast_device MODEL.gguf LAYER [--any-shape] [--control] [--rows N] [--old]
//   One matrix at a time goes to the card. A turn never reads what the last ones read: small matrices go in copies, so that no cache
//   holds them. --old: the first way (DeviceKernels.h) next to it. --rows: only the first N rows, for the run without a card.

#include <chrono>
#include <cstdio>
#include <random>

#include "../src/Device.h"
#include "../src/FastDevice.h"
#include "../src/FastPlace.h"
#include "../src/FewColumns.h"

constexpr uint32_t PICKS = 8;       // Experts of one step.
constexpr size_t FRESH = 160 << 20; // More than any cache of the card.

static double GetNow()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// `rows` rows of the experts of `picks`, one after the other, as DeviceRows.h wants them.
static void ReadMatrix(const WeightView& view, const std::vector<uint32_t>& picks, uint32_t rows, bool half, DeviceMatrix& matrix, std::vector<uint8_t>& values, std::vector<uint16_t>& scales)
{
	matrix = DeviceMatrix{};
	matrix.rows = rows;
	matrix.cols = (uint32_t)view.cols;
	matrix.experts = (uint32_t)picks.size();
	matrix.half = half;
	matrix.type = view.type == TYPE_Q8_0 ? DEVICE_Q8 : view.type == TYPE_BF16 ? DEVICE_BF16 : view.type == TYPE_F16 ? DEVICE_F16 : DEVICE_F32;
	size_t size = view.cols * (view.type == TYPE_Q8_0 ? 1 : view.type == TYPE_F32 ? 4 : 2), blocks = view.cols / 32, all = picks.size() * rows;
	values.resize(all * size);
	scales.resize(view.type == TYPE_Q8_0 ? all * blocks : 0);
#pragma omp parallel for
	for (int64_t r = 0; r < (int64_t)all; r++)
	{
		const uint8_t* from = GetWeightRow(view, picks[r / rows], r % rows);
		if (view.type != TYPE_Q8_0)
			memcpy(values.data() + r * size, from, size);
		else
			for (size_t b = 0; b < blocks; b++, from += 34)
			{
				memcpy(&scales[r * blocks + b], from, 2);
				memcpy(values.data() + r * size + b * 32, from + 2, 32);
			}
	}
	matrix.values = values.data();
	matrix.scales = scales.data();
}

int main(int argc, char** argv)
{
	bool any = false, control = false, old = false;
	uint32_t limit = 1u << 30;
	for (int i = 3; i < argc; i++)
	{
		std::string word = argv[i];
		any = any || word == "--any-shape";
		control = control || word == "--control";
		old = old || word == "--old";
		if (word == "--rows" && i + 1 < argc)
			limit = atoi(argv[++i]);
	}
	std::string error;
	Model model;
	DeviceInfo info;
	auto fail = [&](const std::string& what)
	{
		printf("%s: %s\n", what.c_str(), error.c_str());
		CloseFast();
		CloseDevice();
		return 2;
	};
	if (argc < 3 || !OpenModel(argv[1], any, model, error))
		return fail("model");
	if ((old && !OpenDevice(info, error)) || !OpenFast(error))
		return fail("card");

	const FastLayout layouts[] = { { 8, 1, 1 }, { 16, 1, 1 }, { 16, 2, 1 }, { 16, 4, 1 }, { 32, 2, 1 }, { 32, 4, 1 }, { 32, 8, 1 }, { 32, 4, 2 }, { 32, 2, 4 } };
	std::mt19937 random(9);
	std::normal_distribution<float> normal;
	uint64_t outputs = 0, different = 0, settled = 0;
	bool lost = false, first = true;
	std::string prefix = "blk." + std::string(argv[2]) + ".";
	for (const auto& [name, view] : ListBindings(model))
	{
		if (view->tensor.compare(0, prefix.size(), prefix) != 0 || view->rows < 2 || view->cols < 32 || view->cols % 32 || (view->type != TYPE_Q8_0 && view->type != TYPE_BF16 && view->type != TYPE_F16 && view->type != TYPE_F32) || view == &model.pleTable)
			continue;
		uint32_t cols = (uint32_t)view->cols, rows = std::min(limit, (uint32_t)view->rows), blocks = cols / 32;
		if (!ChooseLayout(cols).lanes)
		{
			printf("%-28s type %2d %5u x %5u: no layout, stays in the first way\n", name.c_str(), (int)view->type, rows, cols);
			continue;
		}
		uint32_t step = view->experts > 1 ? std::min<uint32_t>(PICKS, (uint32_t)view->experts) : 1, turns = limit < (1u << 30) ? 1 : 16;
		std::vector<uint32_t> picks; // Of the first turn. The real experts of a step are far apart in memory: here they are next to each other.
		for (uint32_t e = 0; e < step; e++)
			picks.push_back(view->experts > PICKS ? random() % (uint32_t)view->experts : e);
		DeviceMatrix raw;
		std::vector<uint8_t> values, placedValues;
		std::vector<uint16_t> scales, placedScales;
		ReadMatrix(*view, picks, rows, name.size() > 7 && name.compare(name.size() - 7, 7, ".router") == 0, raw, values, scales); // Block.h rounds only the router to half.
		size_t oneSize = values.size() + scales.size() * 2;
		uint32_t copies = turns == 1 ? 1 : std::max<uint32_t>(2, std::min<uint32_t>(turns, (uint32_t)(FRESH / oneSize + 1)));
		for (uint32_t count : { 1u, 3u, 8u })
		{
			FewInputs in;
			SetInputs(in, count, cols);
			for (float& x : in.x)
				x = normal(random);
			ReserveDigits(in);
			for (uint32_t c = 0; c < count; c++)
				QuantizeColumn(in, c);
			std::vector<float> full((size_t)step * count * view->rows), truth((size_t)step * count * rows), out(truth.size());
			std::vector<Product> products;
			for (uint32_t e = 0; e < step; e++)
				AddProduct(products, *view, picks[e], in, full.data() + (size_t)e * count * view->rows, raw.half);
			RunProducts(STORAGE_DECODE, products);
			for (size_t i = 0; i < truth.size(); i++)
				truth[i] = full[i / rows * view->rows + i % rows];
			void *reals = nullptr, *digits = nullptr, *steps = nullptr, *ordered = nullptr, *result = nullptr, *wrong = nullptr, *weights = nullptr, *weightScales = nullptr;
			uint32_t bad = 0;
			if (!TakeFastMemory(reals, in.x.size() * 4, error) || !TakeFastMemory(ordered, in.x.size() * 4, error) || !TakeFastMemory(digits, in.x.size(), error) || !TakeFastMemory(steps, (size_t)count * blocks * 4, error) || !TakeFastMemory(result, out.size() * 4, error) || !TakeFastMemory(wrong, 4, error)
				|| !TakeFastMemory(weights, values.size() * 2 * copies, error) || !TakeFastMemory(weightScales, scales.size() * 2 * copies + 16, error)
				|| !CopyToFast(reals, in.x.data(), in.x.size() * 4, error) || !CopyToFast(wrong, &bad, 4, error))
				return fail(name);
			auto check = [&](const char* way, double seconds, uint64_t again)
			{
				if (!CopyFromFast(out.data(), result, out.size() * 4, error) || !CopyFromFast(&bad, wrong, 4, error))
					return false;
				uint64_t wrongs = bad;
				for (size_t i = 0; i < out.size(); i++)
					wrongs += memcmp(&out[i], &truth[i], 4) != 0;
				outputs += out.size();
				different += wrongs;
				double read = (double)rows * view->rowBytes * step;
				printf("%-28s type %2d %5u x %5u, %u at a time, %u inputs, %-12s: %7.1f us, %6.1f GB/s, again %5.2f a turn, DIFFERENT %llu of %zu\n", name.c_str(), (int)view->type, rows, cols, step, count, way, seconds * 1e6, read / seconds / 1e9, (double)again / turns, (unsigned long long)wrongs, out.size());
				return true;
			};
			for (const FastLayout& layout : layouts)
			{
				if (32 * layout.lanes * layout.blocks * layout.segments != cols)
					continue;
				FastMatrix placed;
				PlaceMatrix(raw, layout, placed, placedValues, placedScales);
				if (control && first)
					placedValues[5] ^= 64;
				first = false;
				for (uint32_t copy = 0; copy < copies; copy++)
					if (!CopyToFast((uint8_t*)weights + placedValues.size() * copy, placedValues.data(), placedValues.size(), error) || (!placedScales.empty() && !CopyToFast((uint8_t*)weightScales + placedScales.size() * 2 * copy, placedScales.data(), placedScales.size() * 2, error)))
						return fail(name);
				placed.values = weights;
				placed.scales = (const uint16_t*)weightScales;
				FastInput input;
				input.reals = placed.type == DEVICE_Q8 ? nullptr : (const float*)ordered;
				input.digits = placed.type == DEVICE_Q8 ? (const int8_t*)digits : nullptr;
				input.scales = (const uint32_t*)steps;
				std::vector<std::vector<FastJob>> jobs(copies);
				for (uint32_t copy = 0; copy < copies; copy++)
					for (uint32_t e = 0; e < step; e++)
					{
						FastJob job;
						job.weight = placed;
						job.input = input;
						job.out = (float*)result + (size_t)e * count * rows;
						job.expert = copy * step + e;
						job.count = count;
						job.outStride = rows;
						jobs[copy].push_back(job);
					}
				uint64_t again = 0;
				bool gone = false;
				if (!PlaceFastInputs((const float*)reals, layout, cols, count, input, (uint32_t*)wrong, error) || !WaitFast(nullptr, gone, error))
					return fail(name);
				double from = GetNow();
				for (uint32_t turn = 0; turn < turns; turn++)
					if (!RunFastJobs(jobs[turn % copies], error))
						return fail(name);
				double sent = GetNow();
				if (!WaitFast(&again, gone, error))
					return fail(name);
				double seconds = (GetNow() - from) / turns;
				(void)sent;
				lost = lost || gone;
				settled += again / turns;
				std::string way = std::to_string(layout.lanes) + "x" + std::to_string(layout.blocks) + "x" + std::to_string(layout.segments) + (placed.type == DEVICE_F32 && view->type != TYPE_F32 ? " F32" : "");
				if (!check(way.c_str(), seconds, again))
					return fail(name);
			}
			if (old)
			{
				DeviceMatrix there = raw;
				for (uint32_t copy = 0; copy < copies; copy++)
					if (!CopyToFast((uint8_t*)weights + values.size() * copy, values.data(), values.size(), error) || (!scales.empty() && !CopyToFast((uint8_t*)weightScales + scales.size() * 2 * copy, scales.data(), scales.size() * 2, error)))
						return fail(name);
				there.values = weights;
				there.scales = (const uint16_t*)weightScales;
				std::vector<std::vector<DeviceJob>> jobs(copies);
				for (uint32_t copy = 0; copy < copies; copy++)
					for (uint32_t e = 0; e < step; e++)
					{
						DeviceJob job;
						job.weight = there;
						job.input.reals = (const float*)reals;
						job.input.digits = (const int8_t*)digits;
						job.input.scales = (const uint16_t*)steps;
						job.out = (float*)result + (size_t)e * count * rows;
						job.expert = copy * step + e;
						job.count = count;
						job.inputStride = cols;
						job.outStride = rows;
						jobs[copy].push_back(job);
					}
				if (!CloseDeviceInputs((const float*)reals, (int8_t*)digits, (uint16_t*)steps, cols, count, (uint32_t*)wrong, error) || !WaitDevice(error))
					return fail(name);
				double from = GetNow();
				for (uint32_t turn = 0; turn < turns; turn++)
					if (!RunDeviceJobs(jobs[turn % copies], error))
						return fail(name);
				if (!WaitDevice(error) || !check("first way", (GetNow() - from) / turns, 0))
					return fail(name);
			}
			for (void* memory : { reals, ordered, digits, steps, result, wrong, weights, weightScales })
				FreeFastMemory(memory);
		}
	}
	CloseFast();
	CloseDevice();
	bool good = (different != 0) == control && !lost;
	printf("%s: %llu outputs, different %llu, added again %.4f%%%s\n", good ? "ALL OK" : "FAILED", (unsigned long long)outputs, (unsigned long long)different, 100.0 * settled / outputs, lost ? ", A LIST WAS TOO SHORT" : "");
	return good ? 0 : 1;
}
