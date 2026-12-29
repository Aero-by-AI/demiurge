// The products of the card against the ones of the processor, bit by bit, on real weights, and how fast the card reads them.
//
// test_device MODEL.gguf LAYER [--any-shape] [--control]
//   Takes the matrices of one layer to the card: under 1 GB on the real model. --control: one weight changes; the test must see it.

#include <chrono>
#include <cstdio>
#include <random>

#include "../src/Device.h"
#include "../src/FewColumns.h"

struct Loaded
{
	std::string name;
	const WeightView* view = nullptr;
	DeviceMatrix matrix;
};

// The row layout of the file -> the one of the card. Rows are read where they are, all the processors at once.
static bool LoadMatrix(const WeightView& view, DeviceMatrix& matrix, bool half, std::string& error)
{
	matrix = DeviceMatrix{};
	matrix.rows = (uint32_t)view.rows;
	matrix.cols = (uint32_t)view.cols;
	matrix.experts = (uint32_t)view.experts;
	matrix.half = half;
	size_t rows = (size_t)view.rows * view.experts, blocks = view.cols / 32;
	if (view.type != TYPE_Q8_0 && view.type != TYPE_BF16 && view.type != TYPE_F16 && view.type != TYPE_F32)
		return error = "a type the card does not read", false;
	size_t size = view.type == TYPE_Q8_0 ? view.cols : view.type == TYPE_F32 ? view.cols * 4 : view.cols * 2;
	matrix.type = view.type == TYPE_Q8_0 ? DEVICE_Q8 : view.type == TYPE_BF16 ? DEVICE_BF16 : view.type == TYPE_F16 ? DEVICE_F16 : DEVICE_F32;
	std::vector<uint8_t> values(rows * size);
	std::vector<uint16_t> scales(view.type == TYPE_Q8_0 ? rows * blocks : 0);
	#pragma omp parallel for schedule(static)
	for (int64_t r = 0; r < (int64_t)rows; r++)
	{
		const uint8_t* from = GetWeightRow(view, r / view.rows, r % view.rows);
		if (view.type != TYPE_Q8_0)
		{
			memcpy(values.data() + r * size, from, size);
			continue;
		}
		for (size_t b = 0; b < blocks; b++, from += 34)
		{
			memcpy(&scales[r * blocks + b], from, 2);
			memcpy(values.data() + r * size + b * 32, from + 2, 32);
		}
	}
	void *digits = nullptr, *steps = nullptr;
	if (!TakeDeviceMemory(digits, values.size(), error) || !CopyToDevice(digits, values.data(), values.size(), error))
		return false;
	matrix.values = digits;
	if (scales.empty())
		return true;
	if (!TakeDeviceMemory(steps, scales.size() * 2, error) || !CopyToDevice(steps, scales.data(), scales.size() * 2, error))
		return false;
	matrix.scales = (const uint16_t*)steps;
	return true;
}

static double GetNow()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
	bool any = false, control = false;
	for (int i = 3; i < argc; i++)
	{
		any = any || std::string(argv[i]) == "--any-shape";
		control = control || std::string(argv[i]) == "--control";
	}
	std::string error;
	Model model;
	DeviceInfo info;
	auto fail = [&](const char* what)
	{
		printf("%s: %s\n", what, error.c_str());
		CloseDevice();
		return 2;
	};
	if (argc < 3 || !OpenModel(argv[1], any, model, error))
		return fail("model");
	if (!OpenDevice(info, error))
		return fail("card");
	printf("%s, %.1f of %.1f GB free\n", info.name.c_str(), info.freeBytes / 1e9, info.allBytes / 1e9);
	std::vector<Loaded> list;
	std::string prefix = "blk." + std::string(argv[2]) + ".";
	double begin = GetNow();
	size_t bytes = 0;
	for (const auto& [name, view] : ListBindings(model))
	{
		if (view->tensor.compare(0, prefix.size(), prefix) != 0 || view->rows < 2 || view->cols < 32 || view->cols % 32 || (view->type != TYPE_Q8_0 && view->type != TYPE_BF16 && view->type != TYPE_F16 && view->type != TYPE_F32) || view == &model.pleTable)
			continue;
		list.push_back({ name, view, {} });
		if (!LoadMatrix(*view, list.back().matrix, view->rows == model.config.experts, error))
			return fail(name.c_str());
		bytes += view->rows * view->experts * view->rowBytes;
	}
	printf("%zu matrices, %.0f MB on the card in %.1f s\n", list.size(), bytes / 1e6, GetNow() - begin);
	if (control && !list.empty())
	{
		uint8_t byte = 0;
		uint8_t* at = (uint8_t*)list[0].matrix.values + 5;
		if (!CopyFromDevice(&byte, at, 1, error) || !(byte ^= 64, CopyToDevice(at, &byte, 1, error)))
			return fail("control");
	}

	std::mt19937 random(9);
	std::normal_distribution<float> normal;
	uint64_t outputs = 0, different = 0;
	for (Loaded& one : list)
		for (uint32_t count : { 1u, 3u, 8u })
		{
			const WeightView& view = *one.view;
			uint32_t cols = (uint32_t)view.cols, rows = (uint32_t)view.rows, blocks = cols / 32;
			FewInputs in;
			SetInputs(in, count, cols);
			for (float& x : in.x)
				x = normal(random);
			ReserveDigits(in);
			for (uint32_t c = 0; c < count; c++)
				QuantizeColumn(in, c);
			std::vector<uint32_t> experts;
			for (uint32_t e = 0; e < std::min<uint32_t>(8, (uint32_t)view.experts); e++)
				experts.push_back(view.experts > 8 ? random() % (uint32_t)view.experts : e);
			std::vector<float> truth(experts.size() * count * rows), out(truth.size());
			std::vector<Product> products;
			for (size_t e = 0; e < experts.size(); e++)
				AddProduct(products, view, experts[e], in, truth.data() + e * count * rows, one.matrix.half);
			RunProducts(STORAGE_DECODE, products);

			void *reals = nullptr, *digits = nullptr, *scales = nullptr, *result = nullptr, *wrong = nullptr;
			uint32_t bad = 0;
			if (!TakeDeviceMemory(reals, in.x.size() * 4, error) || !TakeDeviceMemory(digits, in.x.size(), error) || !TakeDeviceMemory(scales, (size_t)count * blocks * 2, error) || !TakeDeviceMemory(result, out.size() * 4, error) || !TakeDeviceMemory(wrong, 4, error)
				|| !CopyToDevice(reals, in.x.data(), in.x.size() * 4, error) || !CopyToDevice(wrong, &bad, 4, error))
				return fail(one.name.c_str());
			std::vector<DeviceJob> jobs;
			for (size_t e = 0; e < experts.size(); e++)
			{
				DeviceJob job;
				job.weight = one.matrix;
				job.input.reals = (const float*)reals;
				job.input.digits = (const int8_t*)digits;
				job.input.scales = (const uint16_t*)scales;
				job.out = (float*)result + e * count * rows;
				job.expert = experts[e];
				job.count = count;
				job.inputStride = cols;
				job.outStride = rows;
				jobs.push_back(job);
			}
			if (!CloseDeviceInputs((const float*)reals, (int8_t*)digits, (uint16_t*)scales, cols, count, (uint32_t*)wrong, error) || !RunDeviceJobs(jobs, error) || !WaitDevice(error))
				return fail(one.name.c_str());
			const int TURNS = 20;
			double from = GetNow();
			for (int turn = 0; turn < TURNS; turn++)
				if (!RunDeviceJobs(jobs, error))
					return fail(one.name.c_str());
			if (!WaitDevice(error))
				return fail(one.name.c_str());
			double seconds = (GetNow() - from) / TURNS;
			if (!CopyFromDevice(out.data(), result, out.size() * 4, error) || !CopyFromDevice(&bad, wrong, 4, error))
				return fail(one.name.c_str());
			uint64_t wrongs = bad;
			for (size_t i = 0; i < out.size(); i++)
				wrongs += memcmp(&out[i], &truth[i], 4) != 0;
			outputs += out.size();
			different += wrongs;
			double read = (double)rows * view.rowBytes * experts.size();
			printf("%-28s type %2d %5u x %5u, %zu at a time, %u inputs: %7.1f us, %6.1f GB/s, DIFFERENT %llu of %zu\n", one.name.c_str(), (int)view.type, rows, cols, experts.size(), count, seconds * 1e6, read / seconds / 1e9, (unsigned long long)wrongs, out.size());
			for (void* memory : { reals, digits, scales, result, wrong })
				FreeDeviceMemory(memory);
		}
	for (Loaded& one : list)
	{
		FreeDeviceMemory((void*)one.matrix.values);
		FreeDeviceMemory((void*)one.matrix.scales);
	}
	CloseDevice();
	printf("%s: %llu outputs, different %llu\n", (different != 0) == control ? "ALL OK" : "FAILED", (unsigned long long)outputs, (unsigned long long)different);
	return (different != 0) == control ? 0 : 1;
}
