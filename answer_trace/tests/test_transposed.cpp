// RunTransposed for many against the same thing one by one, as it was before, bit by bit. With matrices large
// enough to go in 16 parts: those of the tiny models are not.   exit 1 when a number is not the same
#include <cstdio>
#include <cstring>
#include <random>

#include "../src/PathTrace.h"

inline std::vector<double> RunAlone(const WeightView& w, uint64_t expert, const std::vector<double>& y)
{
	const int parts = w.rows * w.cols > 100000 ? 16 : 1;
	std::vector<std::vector<double>> sums(parts, std::vector<double>(w.cols, 0.0));
	std::vector<float> row(w.cols);
	for (int p = 0; p < parts; p++)
		for (uint64_t r = w.rows * p / parts; r < w.rows * (p + 1) / parts; r++)
		{
			if (y[r] == 0)
				continue;
			DecodeRow(w.type, GetWeightRow(w, expert, r), w.cols, row.data());
			for (uint64_t i = 0; i < w.cols; i++)
				sums[p][i] += y[r] * row[i];
		}
	for (int p = 1; p < parts; p++)
		for (uint64_t i = 0; i < w.cols; i++)
			sums[0][i] += sums[p][i];
	return sums[0];
}

int main()
{
	std::mt19937 random(7);
	std::normal_distribution<double> normal;
	int bad = 0, cases = 0, split = 0;
	for (uint32_t type : { (uint32_t)TYPE_F32, (uint32_t)TYPE_Q8_0 })
		for (auto [rows, cols] : { std::pair<uint64_t, uint64_t>{ 40, 64 }, { 512, 2048 }, { 2048, 512 }, { 700, 160 }, { 9, 16384 } })
			for (size_t count : { 1, 2, 31, 32, 33, 71 })
			{
				WeightView w;
				w.type = type;
				w.rows = rows;
				w.cols = cols;
				w.experts = 2;
				w.rowBytes = type == TYPE_F32 ? cols * 4 : cols / 32 * 34;
				std::vector<uint8_t> data(rows * w.rowBytes * 2);
				if (type == TYPE_F32)
					for (size_t i = 0; i < data.size() / 4; i++)
						((float*)data.data())[i] = (float)normal(random);
				else
					for (size_t at = 0; at < data.size(); at += 34)
					{
						uint16_t scale = (uint16_t)(0x1000 + random() % 0x800); // Half floats between 0.0005 and 0.002.
						memcpy(data.data() + at, &scale, 2);
						for (int i = 2; i < 34; i++)
							data[at + i] = (uint8_t)random();
					}
				w.data = data.data();
				Pulls ys(count);
				for (size_t k = 0; k < count; k++)
					if (k % 5 != 3) // Some words have nothing to send back.
						for (uint64_t r = 0; r < rows; r++)
							ys[k].push_back(r % 7 == k % 7 || r == 5 ? 0.0 : normal(random));
				Pulls got = RunTransposed(w, 1, ys);
				cases++;
				split += rows * cols > 100000;
				bool same = got.size() == count;
				for (size_t k = 0; same && k < count; k++)
				{
					std::vector<double> want = ys[k].empty() ? std::vector<double>() : RunAlone(w, 1, ys[k]);
					same = want.size() == got[k].size() && !memcmp(want.data(), got[k].data(), want.size() * sizeof(double));
				}
				bad += !same;
			}
	printf("%d of %d equal, %d of them in 16 parts\n", cases - bad, cases, split);
	return bad > 0;
}
