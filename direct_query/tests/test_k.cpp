// Weights of 4, 5 and 6 bits: opened as ggml does, the strict product against numpy, and the fast ones against the strict, bit by bit.
// test_k k.bin
#include <cstdio>
#include <fstream>
#include <random>
#include "../src/FewColumns.h"

int main(int argc, char** argv)
{
	std::ifstream file(argv[1], std::ios::binary);
	uint32_t head[5];
	uint64_t opened = 0, wrongOpened = 0, products = 0, far = 0, fast = 0, wrongFast = 0;
	double worst = 0;
	std::mt19937 random(5);
	std::normal_distribution<float> normal;
	while (file.read((char*)head, sizeof(head)))
	{
		uint32_t type = head[0], rows = head[1], cols = head[2], inputs = head[3];
		WeightView w;
		w.type = type;
		w.cols = cols;
		w.rows = rows;
		w.experts = 1;
		w.rowBytes = GetRowBytes(type, cols);
		std::vector<uint8_t> raw(rows * w.rowBytes);
		std::vector<float> floats(rows * cols), x(inputs * cols), row(cols);
		std::vector<double> y(rows * inputs), size(rows * inputs);
		file.read((char*)raw.data(), raw.size());
		file.read((char*)floats.data(), floats.size() * 4);
		file.read((char*)x.data(), x.size() * 4);
		file.read((char*)y.data(), y.size() * 8);
		file.read((char*)size.data(), size.size() * 8);
		w.data = raw.data();
		for (uint32_t r = 0; r < rows; r++)
		{
			DecodeRow(type, raw.data() + r * w.rowBytes, cols, row.data());
			for (uint32_t i = 0; i < cols; i++, opened++)
				wrongOpened += row[i] != floats[r * cols + i];
			for (uint32_t c = 0; c < inputs; c++, products++)
			{
				double off = std::fabs(RunStrictRow(STORAGE_DECODE, w, 0, r, x.data() + c * cols, false) - y[r * inputs + c]) / (size[r * inputs + c] + 1e-300);
				worst = std::max(worst, off);
				far += !(off < 2e-7);
			}
		}
		// Few and many columns, in and out of the usual range.
		for (uint32_t count : { 1, 2, 3, 4, 5, 9, 12, 64, 77 })
		{
			FewInputs in;
			SetInputs(in, count, cols);
			for (uint32_t c = 0; c < count; c++)
				for (uint32_t i = 0; i < cols; i++)
				{
					int kind = (c + count) % 7;
					float v = normal(random);
					GetInput(in, c)[i] = kind == 1 ? (v < 0 ? -1.f : 1.f) : kind == 2 ? (i / 32 % 3 ? v : 0) : kind == 3 && count == 77 && i < 32 ? 1e-44f : kind == 4 ? v * 1e-6f : v;
				}
			ReserveDigits(in);
			for (uint32_t c = 0; c < count; c++)
				QuantizeColumn(in, c);
			std::vector<float> out(count * rows);
			std::vector<Product> list;
			AddProduct(list, w, 0, in, out.data());
			RunProducts(STORAGE_DECODE, list);
			for (uint32_t c = 0; c < count; c++)
				for (uint32_t r = 0; r < rows; r++, fast++)
				{
					float strict = RunStrictRow(STORAGE_DECODE, w, 0, r, GetInput(in, c), false), got = out[c * rows + r];
					wrongFast += memcmp(&strict, &got, 4) != 0 && !(strict == 0 && got == 0) && !(std::isnan(strict) && std::isnan(got));
				}
		}
	}
	printf("OPENED\t%llu weights\tDIFFERENT %llu\nSTRICT\t%llu products x numpy\tfar %llu\tworst %.2g of the size\nFAST\t%llu products x strict\tDIFFERENT %llu\tredone %.4f%%\n", (unsigned long long)opened, (unsigned long long)wrongOpened,
		(unsigned long long)products, (unsigned long long)far, worst, (unsigned long long)fast, (unsigned long long)wrongFast, 100.0 * g_fewRecomputed / g_fewOutputs);
	return !opened || !fast || wrongOpened || far || wrongFast;
}
