#include "../FastMatVec.h"
#include "Gufo.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <omp.h>

using fast::Tensor;
using fast::Type;
using fast::Mode;
using G = oracle::core::GgmlType;

struct Shape
{
	const char* name;
	Type type;
	G original;
	size_t rows, cols;
	bool narrow = false;
	size_t experts = 1;
};

constexpr Shape shapes[] =
{
	{"Q8", Type::Q8_0, G::kQ8_0, 12288, 2048},
	{"Q8", Type::Q8_0, G::kQ8_0, 4096, 2048},
	{"Q8", Type::Q8_0, G::kQ8_0, 8192, 2048},
	{"Q8", Type::Q8_0, G::kQ8_0, 512, 2048, false, 3},
	{"Q8", Type::Q8_0, G::kQ8_0, 2048, 512, false, 3},
	{"router", Type::F32, G::kF32, 256, 2048, true},
	{"BF16", Type::BF16, G::kBF16, 256, 8192},
	{"BF16", Type::BF16, G::kBF16, 8192, 260},
	{"Q8", Type::Q8_0, G::kQ8_0, 256, 8192},
	{"F16", Type::F16, G::kF16, 256, 8192},
	{"F32", Type::F32, G::kF32, 35, 259, false, 2},
	{"narrowQ8", Type::Q8_0, G::kQ8_0, 37, 96, true, 3}
};

static uint32_t seed = 0x482c37ab;
static uint32_t NextNumber()
{
	seed ^= seed << 13;
	seed ^= seed >> 17;
	seed ^= seed << 5;
	return seed;
}

static float NextValue()
{
	return float(NextNumber() >> 8) * 0x1p-24f;
}

static std::vector<uint8_t> MakeWeights(Shape s)
{
	const oracle::TensorRef ref{nullptr, s.original, s.cols, s.rows, s.experts};
	std::vector<uint8_t> bytes(1 + s.experts * s.rows * ref.RowBytes());
	// Desalinhado inclusive para o FP16.
	auto* p = bytes.data() + 1;
	const size_t n = s.experts * s.rows * s.cols;
	if (s.type == Type::Q8_0)
	{
		for (size_t i = 0; i < n; i += 32, p += 34)
		{
			uint16_t d = uint16_t(0x1000 + NextNumber() % 2304);
			if (NextNumber() % 8 == 0)
				d |= 0x8000;
			std::memcpy(p, &d, 2);
			for (int j = 0; j < 32; ++j)
				p[j + 2] = uint8_t(NextNumber());
		}
	}
	else
	{
		for (size_t i = 0; i < n; ++i)
		{
			const float a = NextValue() - 0.5f;
			if (s.type == Type::F32)
				std::memcpy(p + 4 * i, &a, 4);
			else
			{
				uint16_t h = s.type == Type::BF16 ? uint16_t(std::bit_cast<uint32_t>(a) >> 16)
					: uint16_t((NextNumber() & 0x8000) | (NextNumber() % 0x3800));
				std::memcpy(p + 2 * i, &h, 2);
			}
		}
	}
	return bytes;
}

static std::vector<float> MakeInput(size_t n, size_t batch, int kind)
{
	std::vector<float> x(n * batch);
	for (size_t j = 0; j < x.size(); ++j)
	{
		const float a = NextValue() + NextValue() + NextValue() + NextValue() - 2.0f;
		switch (kind)
		{
		case 0: x[j] = a; break;
		case 1: x[j] = (j % n / 32) % 3 == 0 ? 0.0f : a; break;
		case 2: x[j] = (j % n / 32) % 2 ? a * 0x1p21f : a; break;
		case 3: x[j] = (j % n / 32) % 2 ? a * 0x1p-17f : a * 0x1p-100f; break;
		}
	}
	return x;
}

struct Stats
{
	size_t cases = 0, outputs = 0, retries = 0;
};

static Stats exact, automatic, edge;

static void PrintStats(const char* path, Stats s)
{
	std::printf("%s cases=%zu outputs=%zu different=0 retries=%zu\n", path, s.cases, s.outputs, s.retries);
}

static void CheckCase(Shape s, const uint8_t* data, const std::vector<float>& input, const char* kind,
	size_t expected_retries = SIZE_MAX)
{
	const size_t b = input.size() / s.cols;
	const size_t e = s.experts - 1;
	const Tensor w{data, s.type, s.cols, s.rows, s.experts};
	const oracle::TensorRef ref{data, s.original, s.cols, s.rows, s.experts};
	std::vector<float> expected(b * s.rows), actual(expected.size());
	#pragma omp parallel for schedule(static)
	for (int c = 0; c < int(b); ++c)
	{
		oracle::ReferenceModel model;
		model.MatVec(ref, e, {input.data() + c * s.cols, s.cols}, {expected.data() + c * s.rows, s.rows}, s.narrow);
	}
	for (Mode mode : {Mode::Auto, Mode::Exact})
	{
		const bool block = s.type == Type::Q8_0 && !s.narrow;
		if (mode == Mode::Exact && !block)
			continue;
		const char* path = mode == Mode::Auto && block ? "block" : "exact";
		std::fill(actual.begin(), actual.end(), std::bit_cast<float>(0x7fc000a5u));
		const size_t count = fast::RunMatVec(w, e, input, actual, mode, s.narrow);
		for (size_t r = 0; r < s.rows; ++r)
			for (size_t c = 0; c < b; ++c)
			{
				const auto u = std::bit_cast<uint32_t>(actual[r * b + c]);
				const auto v = std::bit_cast<uint32_t>(expected[c * s.rows + r]);
				if (u != v)
				{
					std::fprintf(stderr, "FAIL %s %s %s %zux%zu B=%zu e=%zu row=%zu c=%zu got=%08x gufo=%08x retries=%zu\n",
						s.name, path, kind, s.rows, s.cols, b, e, r, c, u, v, count);
					std::exit(1);
				}
			}
		if (mode == Mode::Auto && expected_retries != SIZE_MAX && count != expected_retries)
		{
			std::fprintf(stderr, "FAIL %s retries=%zu expected=%zu\n", kind, count, expected_retries);
			std::exit(1);
		}
		Stats& st = expected_retries != SIZE_MAX ? edge : (mode == Mode::Auto && block ? automatic : exact);
		++st.cases;
		st.outputs += actual.size();
		st.retries += count;
		std::printf("%s %s %s %zux%zu B=%zu e=%zu outputs=%zu different=0 retries=%zu\n",
			s.name, path, kind, s.rows, s.cols, b, e, actual.size(), count);
		std::fflush(stdout);
	}
}

static void CheckEdges()
{
	const Shape s{"Q8", Type::Q8_0, G::kQ8_0, 1, 64};
	gufo::quant::block_q8_0 blocks[2]{};
	const auto* data = reinterpret_cast<const uint8_t*>(blocks);
	blocks[0].d = 1;
	blocks[0].qs[0] = 1;
	blocks[1].d = 0x7800;
	blocks[1].qs[0] = 1;
	blocks[1].qs[1] = -1;
	std::vector<float> x(64);
	x[0] = 0x1p-24f;
	x[31] = 127 * x[0];
	x[32] = x[33] = 32768;
	x[63] = 127 * x[32];
	// Blocos dão 2^-48. A soma original perde esse termo antes do cancelamento.
	CheckCase(s, data, x, "cancel", 1);

	blocks[0].d = blocks[1].d = 0x3c00;
	for (auto& block : blocks)
		for (auto& v : block.qs)
			v = -128;
	x.assign(64 * 65, 127);
	CheckCase(s, data, x, "saturation", 0);
	x.assign(64, 0);
	CheckCase(s, data, x, "zero", 0);
	x.assign(64, 127);
	x[1] = 0.5f;
	x[2] = -1.5f;
	CheckCase(s, data, x, "ties", 0);
	x.assign(64, 0x1p100f);
	CheckCase(s, data, x, "half_overflow", 1);
	x.assign(64, std::numeric_limits<float>::denorm_min());
	CheckCase(s, data, x, "scale_underflow", 1);
}

static void RunTests()
{
	CheckEdges();
	const char* kinds[] = {"normal", "zeros", "large", "tiny"};
	for (Shape s : shapes)
	{
		const auto bytes = MakeWeights(s);
		for (int b : {1, 3, 50, 64, 100, 1600})
			for (int i = 0; i < 4; ++i)
				CheckCase(s, bytes.data() + 1, MakeInput(s.cols, b, i), kinds[i]);
	}
	PrintStats("block", automatic);
	PrintStats("exact", exact);
	PrintStats("edge", edge);
}

static void MeasureRate(Shape s, size_t b, int threads)
{
	using Clock = std::chrono::steady_clock;
	omp_set_num_threads(threads);
	const auto bytes = MakeWeights(s);
	const Tensor w{bytes.data() + 1, s.type, s.cols, s.rows, s.experts};
	const auto input = MakeInput(s.cols, b, 0);
	std::vector<float> out(s.rows * b);
	const auto start = Clock::now();
	const auto x = fast::QuantizeColumns(input, w.cols);
	const double prep = std::chrono::duration<double>(Clock::now() - start).count();
	fast::RunMatVecBlockBatch(w, w.experts - 1, x, out);
	size_t passes = 0, retries = 0;
	double elapsed;
	const auto t = Clock::now();
	do
	{
		retries += fast::RunMatVecBlockBatch(w, w.experts - 1, x, out);
		++passes;
		elapsed = std::chrono::duration<double>(Clock::now() - t).count();
	}
	while (elapsed < 3);
	std::printf("%zux%zu B=%zu threads=%d prep_ms=%.3f passes=%zu retries=%zu %.4e produtos/s sample=%g\n",
		s.rows, s.cols, b, threads, prep * 1000, passes, retries, double(s.rows) * s.cols * b * passes / elapsed, out[0]);
	std::fflush(stdout);
}

int main(int argc, char** argv)
{
	omp_set_dynamic(0);
#ifdef FAST_MATVEC_SCALAR
	std::puts("scalar");
#elif defined(__AVX512VNNI__)
	std::puts("AVX-512 VNNI");
#elif defined(__AVX2__)
	std::puts("AVX2");
#else
	#error Missing SIMD target
#endif
	RunTests();
	if (argc == 2 && std::strcmp(argv[1], "--bench") == 0)
		for (int threads : {16, 32})
		{
			MeasureRate(shapes[0], 512, threads);
			MeasureRate(shapes[0], 64, threads);
			MeasureRate(shapes[3], 1600, threads);
			MeasureRate(shapes[4], 1600, threads);
		}
}
