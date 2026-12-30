// Lemma check + cost of a block: runs N real tokens one by one keeping the input and the
// output of every matrix product, then redoes the products with n tokens at once.
// Every output must have the same bits. Prints the time of both.
//
// dq_block MODEL.gguf TOKENS.txt N [n n n...]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>

#include "../src/Ops.h"

struct ProductLog
{
	WeightView weight;
	uint64_t expert = 0;
	bool half = false;
	std::vector<int> tokens;   // Which token each column belongs to.
	std::vector<float> x;      // [columns][cols]
	std::vector<float> y;      // [columns][rows]
};

inline std::map<std::pair<const void*, uint64_t>, size_t> g_find;
inline std::vector<ProductLog> g_logs;
inline int g_token = 0;
inline double g_products = 0;

inline double GetNow()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void LogMatVec(Storage storage, const WeightView& w, uint64_t expert, const float* x, float* y, bool half = false)
{
	double t = GetNow();
	RunMatVec(storage, w, expert, x, y, half);
	g_products += GetNow() - t;
	auto [it, fresh] = g_find.try_emplace({ (const void*)w.data, expert }, g_logs.size());
	if (fresh)
	{
		g_logs.emplace_back();
		g_logs.back().weight = w;
		g_logs.back().expert = expert;
		g_logs.back().half = half;
	}
	ProductLog& log = g_logs[it->second];
	log.tokens.push_back(g_token);
	log.x.insert(log.x.end(), x, x + w.cols);
	log.y.insert(log.y.end(), y, y + w.rows);
}

#define RunMatVec LogMatVec
#include "../src/Step.h"
#undef RunMatVec

inline bool GetFastTensor(const WeightView& w, fast::Tensor& tensor)
{
	tensor.data = w.data;
	tensor.cols = w.cols;
	tensor.rows = w.rows;
	tensor.experts = w.experts;
	switch (w.type)
	{
	case TYPE_Q8_0: tensor.type = fast::Type::Q8_0; break;
	case TYPE_BF16: tensor.type = fast::Type::BF16; break;
	case TYPE_F16: tensor.type = fast::Type::F16; break;
	case TYPE_F32: tensor.type = fast::Type::F32; break;
	default: return false;
	}
	return w.rowBytes == fast::GetStride(tensor);
}

int main(int argc, char** argv)
{
	std::string error;
	Model model;
	if (argc < 5 || !OpenModel(argv[1], false, model, error))
	{
		printf("open: %s\n", error.c_str());
		return 2;
	}
	int count = atoi(argv[3]);
	std::vector<int32_t> tokens;
	std::ifstream file(argv[2]);
	for (int32_t t; (int)tokens.size() < count && file >> t;)
		tokens.push_back(t);
	count = (int)tokens.size();
	if (count < 2)
		return printf("dq_block needs two tokens or more\n"), 2;
	g_fastMatVec = true;
	RunState run;
	StartRun(run, model, STORAGE_DECODE, (uint32_t)count);
	std::vector<float> logits, wide;
	double single = 0, first = 0;
	for (int i = 0; i < count; i++)
	{
		g_token = i;
		double t = GetNow(), before = g_products;
		if (!StepToken(run, tokens[i], &logits, &wide, error))
		{
			printf("step: %s\n", error.c_str());
			return 1;
		}
		if (i == 0)
			first = g_products - before;
		(void)t;
	}
	single = (g_products - first) / (count - 1);
	printf("ONE BY ONE\t%d tokens\t%.1f ms of products per token (first left out)\n", count, 1000 * single);

	uint64_t bad = 0;
	std::vector<float> x, y;
	for (int a = 4; a < argc; a++)
	{
		int n = std::min(atoi(argv[a]), count);
		double shared = 0, experts = 0;
		uint64_t calls = 0, expertCalls = 0, columns = 0, checked = 0, skipped = 0, wrong = 0;
		int blocks = std::max(1, std::min(count / n, n >= 16 ? 4 : 6));
		for (int block = 0; block < blocks; block++)
			for (ProductLog& log : g_logs)
			{
				size_t from = std::lower_bound(log.tokens.begin(), log.tokens.end(), block * n) - log.tokens.begin();
				size_t to = std::lower_bound(log.tokens.begin(), log.tokens.end(), (block + 1) * n) - log.tokens.begin();
				size_t batch = to - from;
				if (!batch)
					continue;
				const WeightView& w = log.weight;
				fast::Tensor tensor;
				if (!GetFastTensor(w, tensor))
				{
					skipped++;
					continue;
				}
				x.assign(log.x.begin() + from * w.cols, log.x.begin() + to * w.cols);
				y.resize(batch * w.rows);
				double t = GetNow();
				fast::RunMatVec(tensor, log.expert, std::span<const float>(x), std::span<float>(y), fast::Mode::Auto, log.half);
				t = GetNow() - t;
				bool expert = w.experts > 1;
				(expert ? experts : shared) += t;
				(expert ? expertCalls : calls)++;
				columns += expert ? batch : 0;
				for (size_t c = 0; c < batch; c++)
					for (size_t r = 0; r < w.rows; r++, checked++)
						wrong += std::memcmp(&y[r * batch + c], &log.y[(from + c) * w.rows + r], 4) != 0;
			}
		double total = 1000 * (shared + experts) / blocks;
		printf("BLOCK\tn %3d\tblocks %d\t%8.1f ms (common %.1f, experts %.1f)\t%.1f ms per token\t%.2fx one by one\tcolumns per expert %.2f\tchecked %llu\tDIFFERENT %llu\tskipped %llu\n",
			n, blocks, total, 1000 * shared / blocks, 1000 * experts / blocks, total / n, 1000 * single * n / total, expertCalls ? (double)columns / expertCalls : 0,
			(unsigned long long)checked, (unsigned long long)wrong, (unsigned long long)skipped);
		fflush(stdout);
		bad += wrong;
	}
	return bad ? 1 : 0;
}
