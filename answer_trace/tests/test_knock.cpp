// Is a piece really taken out, and only it? Three checks on a tiny model:
//   zero      amount 0 gives the bits of StepToken, starting at any layer
//   weights   the same knock done another way: the piece's weights are scaled by
//             1 - amount in a copy of the model, which then runs with StepToken
//   earlier   the same, on a word before the last
//
// test_knock MODEL TOKENS decode|fast|float32 TAKE     exit 1 when one is off

#include <cstring>
#include <list>

#include "../src/KnockOut.h"

static const double LIMIT = 2e-5; // Largest score difference against the largest score.

struct Patched
{
	Model model;
	std::list<std::vector<float>> room;
};

// A float copy of a matrix, with some of its places scaled.
template <class Scale>
inline void PatchWeight(Patched& patched, WeightView& w, Scale scale)
{
	std::vector<float>& to = patched.room.emplace_back((size_t)(std::max<uint64_t>(w.experts, 1) * w.rows * w.cols));
	for (uint64_t e = 0; e < std::max<uint64_t>(w.experts, 1); e++)
		for (uint64_t r = 0; r < w.rows; r++)
		{
			float* row = to.data() + (e * w.rows + r) * w.cols;
			DecodeRow(w.type, GetWeightRow(w, e, r), w.cols, row);
			for (uint64_t i = 0; i < w.cols; i++)
				row[i] = (float)(row[i] * scale(e, r, i));
		}
	w.data = (const uint8_t*)to.data();
	w.type = TYPE_F32;
	w.rowBytes = w.cols * sizeof(float);
}

inline void PatchModel(Patched& patched, const Model& model, const std::vector<Knock>& knocks, int32_t token)
{
	patched.model.config = model.config;
	patched.model.embedding = model.embedding;
	patched.model.output = model.output;
	patched.model.headMix = model.headMix;
	patched.model.pleTable = model.pleTable;
	patched.model.layers = model.layers;
	const ModelConfig& c = model.config;
	for (const Knock& knock : knocks)
	{
		double keep = 1 - knock.amount;
		if (knock.kind == PIECE_ENTRY)
		{
			PatchWeight(patched, patched.model.embedding, [&](uint64_t, uint64_t r, uint64_t) { return r == (uint64_t)token ? keep : 1.0; });
			continue;
		}
		LayerWeights& layer = patched.model.layers[(size_t)knock.layer];
		if (knock.kind == PIECE_PLE) // Only whole: the convolution also brings the words before.
		{
			PatchWeight(patched, layer.pleValue, [](uint64_t, uint64_t, uint64_t) { return 0.0; });
			PatchWeight(patched, layer.pleConv, [](uint64_t, uint64_t, uint64_t) { return 0.0; });
		}
		else if (knock.kind == PIECE_EXPERT)
			PatchWeight(patched, layer.expertDown, [&](uint64_t e, uint64_t, uint64_t) { return e == knock.index ? keep : 1.0; });
		else if (knock.kind == PIECE_SHARED)
			PatchWeight(patched, layer.sharedDown, [&](uint64_t, uint64_t, uint64_t) { return keep; });
		else
		{
			uint32_t dim = layer.linear ? c.ssmHeadDim : c.headDim;
			PatchWeight(patched, layer.linear ? layer.ssmOut : layer.attnOut, [&](uint64_t, uint64_t, uint64_t i) { return i / dim == knock.index ? keep : 1.0; });
		}
	}
}

inline Knock MakeKnock(std::mt19937& random, const Model& model, const WordRecord& word, bool wide)
{
	const ModelConfig& c = model.config;
	Knock knock;
	uint32_t kind = random() % (wide ? 6 : 3);
	knock.amount = random() % 2 ? 1.0 : 2.5;
	if (kind == 4 || (kind == 5 && c.pleLayer < 0))
		return knock; // The entry word.
	if (kind == 5)
		return { PIECE_PLE, c.pleLayer, 0, 1.0 };
	knock.layer = (int)(random() % c.layers);
	bool linear = model.layers[(size_t)knock.layer].linear;
	knock.kind = kind == 0 ? PIECE_SHARED : kind == 1 ? PIECE_EXPERT : linear ? PIECE_LINEAR_HEAD : PIECE_ATTENTION_HEAD;
	const std::vector<uint32_t>& chosen = word.layers[(size_t)knock.layer].chosen;
	knock.index = knock.kind == PIECE_SHARED ? 0 : knock.kind == PIECE_EXPERT ? chosen[random() % chosen.size()] : (uint32_t)(random() % (linear ? c.ssmValueHeads : c.heads));
	return knock;
}

inline double GetGap(const std::vector<float>& a, const std::vector<float>& b)
{
	double gap = 0, size = 1e-30;
	for (size_t i = 0; i < a.size(); i++)
	{
		gap = std::max(gap, std::fabs((double)a[i] - b[i]));
		size = std::max(size, (double)std::fabs(a[i]));
	}
	return gap / size;
}

int main(int argc, char** argv)
{
	std::string error;
	std::vector<int32_t> tokens;
	Model model;
	if (argc != 5)
		return PrintError("usage: test_knock MODEL TOKENS decode|fast|float32 TAKE");
	if (!ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], true, model, error))
		return PrintError(error);
	std::string mode = argv[3];
#ifdef DQ_FAST_MATVEC
	g_fastMatVec = mode == "fast";
#endif
	tokens.resize(std::min(tokens.size(), (size_t)atol(argv[4])));
	const ModelConfig& c = model.config;
	Storage storage = mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	RunState run, before, middle; // middle: before the word of the third check.
	StartRun(run, model, storage, (uint32_t)tokens.size());
	std::vector<WordRecord> words(tokens.size());
	std::vector<float> logits, residual, altered, expected;
	size_t early = tokens.size() / 2;
	for (size_t t = 0; t < tokens.size(); t++)
	{
		run.trace = nullptr;
		run.probe = nullptr;
		if (t == early)
			middle = run;
		if (t + 1 == tokens.size())
			before = run;
		words[t].probe.layers.resize(c.layers);
		run.trace = &words[t].step;
		run.probe = &words[t].probe;
		if (!StepToken(run, tokens[t], &logits, &residual, error))
			return PrintError(error);
		IndexWord(words[t], model, tokens[t]);
	}

	std::mt19937 random(20261228);
	RunState scratch = before;
	uint32_t zeroWrong = 0, changed = 0, tries = 0, routes = 0;
	for (uint32_t i = 0; i < c.layers; i++)
		for (int k = 0; k < 4; k++)
		{
			Knock knock = MakeKnock(random, model, words.back(), true);
			if (knock.kind != PIECE_ENTRY && knock.kind != PIECE_PLE)
				knock.layer = (int)i, knock.kind = k % 2 ? PIECE_SHARED : model.layers[i].linear ? PIECE_LINEAR_HEAD : PIECE_ATTENTION_HEAD, knock.index = 0;
			knock.amount = 0;
			KnockResult result;
			std::vector<float> wide;
			if (!StepWithout(scratch, &before, words.back(), { knock }, &altered, &wide, result, error))
				return PrintError(error);
			zeroWrong += memcmp(altered.data(), logits.data(), logits.size() * 4) || memcmp(wide.data(), residual.data(), residual.size() * 4) || result.routeChanges || result.absent;
		}

	double worst = 0, worstEarly = 0;
	if (storage == STORAGE_FLOAT32) // Scaled weights would round their inputs differently in the other modes.
		for (int k = 0; k < 40; k++)
		{
			bool last = k < 28;
			const WordRecord& word = last ? words.back() : words[early];
			std::vector<Knock> knocks;
			for (int left = 1 + k % 4; left > 0; left--)
			{
				Knock knock = MakeKnock(random, model, word, true);
				if (!last && knock.kind == PIECE_PLE) // Its weights at 0 would also wipe what the next words read back from it.
					continue;
				bool twice = std::any_of(knocks.begin(), knocks.end(), [&](const Knock& other) { return other.kind == knock.kind && other.layer == knock.layer && other.index == knock.index; });
				if (!twice)
					knocks.push_back(knock);
			}
			Patched patched;
			PatchModel(patched, model, knocks, word.token);
			RunState plain = last ? before : middle, mine = middle;
			plain.model = &patched.model;
			if (!StepToken(plain, word.token, &expected, nullptr, error))
				return PrintError(error);
			plain.model = &model;
			KnockResult result;
			if (!StepWithout(last ? scratch : mine, last ? &before : nullptr, word, knocks, &altered, nullptr, result, error))
				return PrintError(error);
			if (!last)
				for (size_t t = early + 1; t < tokens.size(); t++)
					if (!StepToken(plain, tokens[t], &expected, nullptr, error) || !StepToken(mine, tokens[t], &altered, nullptr, error))
						return PrintError(error);
			double gap = GetGap(expected, altered);
			(last ? worst : worstEarly) = std::max(last ? worst : worstEarly, gap);
			changed += GetGap(logits, altered) > 1e-3;
			routes += result.routeChanges > 0;
			tries++;
		}
	bool ok = zeroWrong == 0 && worst <= LIMIT && worstEarly <= LIMIT && changed * 2 >= tries;
	PrintLine("{\"event\":\"knock\",\"ok\":" + std::string(ok ? "true" : "false") + ",\"zero_wrong\":" + std::to_string(zeroWrong) + ",\"weights\":" + WriteReal(worst, 3) + ",\"earlier\":" + WriteReal(worstEarly, 3)
		+ ",\"changed\":" + std::to_string(changed) + ",\"tries\":" + std::to_string(tries) + ",\"rerouted\":" + std::to_string(routes) + "}");
	CloseModel(model);
	return ok ? 0 : 1;
}
