// The tape and the touches on a tiny model.
//
// test_tape MODEL TOKENS decode|fast|float32 TAKE EVERY     one line; exit 1 when a check fails

#include <cstring>
#include <list>
#include <map>

#include "../src/Find.h"

static const double LIMIT = 2e-5; // Only for heads and experts against scaled weights, the limit of test_knock.

static bool IsSame(const std::vector<float>& a, const std::vector<float>& b)
{
	return a.size() == b.size() && (a.empty() || !memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}

static bool IsSameState(const RunState& a, const RunState& b)
{
	bool same = a.position == b.position && a.pleNext == b.pleNext && IsSame(a.pleHistory, b.pleHistory) && !memcmp(&a.ngram, &b.ngram, sizeof(a.ngram)) && a.linear.size() == b.linear.size();
	for (size_t i = 0; same && i < a.linear.size(); i++)
		same = IsSame(a.linear[i].conv, b.linear[i].conv) && IsSame(a.linear[i].memory, b.linear[i].memory) && a.attention[i].blocks == b.attention[i].blocks && IsSame(a.attention[i].keys, b.attention[i].keys)
			&& IsSame(a.attention[i].values, b.attention[i].values) && IsSame(a.attention[i].indexKeys, b.attention[i].indexKeys) && IsSame(a.attention[i].blockKeys, b.attention[i].blockKeys);
	return same;
}

static std::vector<float> GetMark(const StepTrace& step, const char* name, int layer)
{
	const StepTrace::Mark* mark = FindMark(step, name, layer);
	return mark ? std::vector<float>(step.values.begin() + mark->start, step.values.begin() + mark->start + mark->count) : std::vector<float>();
}

struct Patched
{
	Model model;
	std::list<std::vector<float>> room;
};

static void CopyModel(Patched& to, const Model& model)
{
	to.model.config = model.config;
	to.model.embedding = model.embedding;
	to.model.output = model.output;
	to.model.headMix = model.headMix;
	to.model.pleTable = model.pleTable;
	to.model.layers = model.layers;
}

template <class Scale>
static void PatchWeight(Patched& patched, WeightView& w, Scale scale)
{
	uint64_t experts = std::max<uint64_t>(w.experts, 1);
	std::vector<float>& to = patched.room.emplace_back((size_t)(experts * w.rows * w.cols));
	for (uint64_t e = 0; e < experts; e++)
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

static std::map<std::string, uint32_t> g_wrong, g_tried;

static void Check(const char* name, bool ok)
{
	g_tried[name]++;
	g_wrong[name] += !ok;
}

static double GetGap(const std::vector<float>& a, const std::vector<float>& b)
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
	if (argc != 6)
		return PrintError("usage: test_tape MODEL TOKENS decode|fast|float32 TAKE EVERY");
	if (!ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], true, model, error))
		return PrintError(error);
	std::string mode = argv[3];
#ifdef DQ_FAST_MATVEC
	g_fastMatVec = mode == "fast";
#endif
	if (atol(argv[4]) > 0) // 0: the whole text.
		tokens.resize(std::min(tokens.size(), (size_t)atol(argv[4])));
	const ModelConfig& c = model.config;
	Storage storage = mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	uint32_t count = (uint32_t)tokens.size(), room = count + 8;
	std::vector<uint32_t> places = { 0, 1, count / 2, count / 2 + 1, count - 1 };
	std::sort(places.begin(), places.end());
	places.erase(std::unique(places.begin(), places.end()), places.end());
	while (places.back() >= count)
		places.pop_back();

	// 1. Recording does not change the run.
	RunState bare;
	std::map<uint32_t, RunState> kept; // The state before each place, copied from the bare run.
	std::vector<std::vector<float>> scores(count);
	StartRun(bare, model, storage, room);
	Tape tape;
	StartTape(tape, model, storage, room, (uint32_t)atol(argv[5]));
	for (uint32_t t = 0; t < count; t++)
	{
		if (std::count(places.begin(), places.end(), t))
			kept[t] = bare;
		std::vector<float> wide, recorded;
		if (!StepToken(bare, tokens[t], &scores[t], &wide, error) || !RecordWord(tape, tokens[t], &recorded, error))
			return PrintError(error);
		Check("record", IsSame(scores[t], recorded) && IsSame(wide, tape.words[t].residual));
	}
	Check("record", IsSameState(bare, tape.run));

	// 2. Going back gives the state of then, and the way from there is the same.
	for (uint32_t place : places)
	{
		RunState back;
		if (!SeekTape(tape, place, back, error))
		{
			Check("seek", false);
			continue;
		}
		Check("seek", IsSameState(back, kept[place]));
		bool same = true;
		for (uint32_t t = place; t < count; t++)
		{
			std::vector<float> logits;
			uint32_t absent = 0;
			// Half of the way with each step: without touches they are the same.
			if (!(t % 2 ? StepToken(back, tokens[t], &logits, nullptr, error) : StepTouched(back, tokens[t], {}, &logits, nullptr, absent, error)))
				return PrintError(error);
			same = same && IsSame(logits, scores[t]);
		}
		Check("again", same && IsSameState(back, bare));
	}

	// 3. Touches that change nothing.
	std::mt19937 random(20261228);
	const TouchPlace lists[] = { TOUCH_START, TOUCH_BLOCK, TOUCH_MIDDLE, TOUCH_EXPERTS, TOUCH_END, TOUCH_MEMORY, TOUCH_ENTRY, TOUCH_HEAD, TOUCH_SHARED };
	const char* marks[TOUCH_PLACES] = { nullptr, nullptr, nullptr, "attn_block", "attn_block", "res_mid", "ffn_block", "ffn_block", "ffn_block", "res_layer" };
	auto runFrom = [&](const std::vector<Touch>& touches, Rerun& again)
	{
		if (RunAgain(tape, touches, count, 0, again, error))
			return true;
		PrintError(error);
		return false;
	};
	for (uint32_t i = 0; i < c.layers; i++)
		for (TouchPlace place : lists)
		{
			if (place == TOUCH_MEMORY && !model.layers[i].linear)
				continue;
			Touch touch;
			touch.from = places[random() % places.size()];
			touch.to = touch.from + 1;
			touch.layer = place == TOUCH_ENTRY ? 0 : i;
			touch.place = place;
			touch.amount = 1;
			if (marks[place] && !IsPiece(place) && random() % 2) // Its own values, from the tape.
			{
				touch.kind = TOUCH_SET;
				touch.values = GetMark(tape.words[touch.from].step, marks[place], (int)i);
			}
			Rerun again;
			bool ok = runFrom({ touch }, again);
			for (size_t k = 0; ok && k < again.words.size(); k++)
				ok = !FindParting(tape.words[again.from + k].step, again.words[k].step).found && IsSame(again.words[k].residual, tape.words[again.from + k].residual);
			Check("nothing", ok && IsSameState(again.run, bare));
		}

	// 4. The touch goes in where it was asked, and only there.
	uint32_t moved = 0, asked = 0;
	const TouchPlace streamPlaces[] = { TOUCH_START, TOUCH_BLOCK, TOUCH_MIDDLE, TOUCH_EXPERTS, TOUCH_END };
	for (uint32_t i = 0; i < c.layers; i++)
		for (TouchPlace place : streamPlaces)
		{
			size_t size = place == TOUCH_BLOCK || place == TOUCH_EXPERTS ? c.hidden : GetWideDim(c);
			Touch touch;
			touch.from = places[random() % places.size()];
			touch.to = touch.from + 1;
			touch.layer = i;
			touch.place = place;
			touch.first = random() % size;
			touch.count = 1 + random() % (size - touch.first);
			touch.kind = (TouchKind)(random() % 3);
			touch.amount = touch.kind == TOUCH_SCALE ? 0.5 : 0.25;
			Rerun again;
			if (!runFrom({ touch }, again))
				return 1;
			const StepTrace &was = tape.words[touch.from].step, &now = again.words[0].step;
			Parting parting = FindParting(was, now);
			const ModelConfig& k = c;
			std::vector<float> streams = GetMark(was, "res_mid", (int)i), before;
			// The hand's version of the touched list, from the tape alone.
			auto touchByHand = [&](std::vector<float> list)
			{
				for (size_t j = touch.first; j < touch.first + touch.count; j++)
					list[j] = touch.kind == TOUCH_SCALE ? (float)((double)list[j] * 0.5) : touch.kind == TOUCH_ADD ? (float)((double)list[j] + 0.25) : 0.25f;
				return list;
			};
			auto addByHand = [&](std::vector<float> to, const std::vector<float>& block, const std::vector<float>& inject)
			{
				for (size_t j = 0; j < to.size(); j++)
				{
					float weight = 2.0f * GetSigmoid(inject[j / k.hidden] / (float)k.streams);
					to[j] += block[j % k.hidden] * weight;
				}
				return to;
			};
			before = GetMark(was, "res_ple", (int)i);
			if (before.empty() && i > 0)
				before = GetMark(was, "res_layer", (int)i - 1);
			if (before.empty())
			{
				before.resize(GetWideDim(c));
				for (uint32_t s = 0; s < c.streams; s++)
					DecodeRow(model.embedding.type, GetWeightRow(model.embedding, 0, (uint64_t)tokens[touch.from]), c.hidden, before.data() + (size_t)s * c.hidden);
			}
			bool ok = parting.found ? parting.layer == (int)i : true; // A stretch of zeros times 0.5 does not part.
			std::vector<float> mixed, inject;
			if (place == TOUCH_START)
			{
				std::vector<float> list = touchByHand(before);
				MixStreams(tape.run, model.layers[i].attnMix, list, mixed, &inject);
				ok = ok && IsSame(mixed, GetMark(now, "attn_mixed", (int)i)) && IsSame(inject, GetMark(now, "attn_inject", (int)i));
				ok = ok && IsSame(addByHand(list, GetMark(now, "attn_block", (int)i), inject), GetMark(now, "res_mid", (int)i));
			}
			else if (place == TOUCH_BLOCK)
			{
				std::vector<float> list = touchByHand(GetMark(was, "attn_block", (int)i));
				ok = ok && parting.place == "attn_block" && IsSame(list, GetMark(now, "attn_block", (int)i));
				ok = ok && IsSame(addByHand(before, list, GetMark(was, "attn_inject", (int)i)), GetMark(now, "res_mid", (int)i));
			}
			else if (place == TOUCH_MIDDLE)
			{
				std::vector<float> list = touchByHand(streams);
				MixStreams(tape.run, model.layers[i].ffnMix, list, mixed, &inject);
				ok = ok && parting.place == "res_mid" && IsSame(list, GetMark(now, "res_mid", (int)i)) && IsSame(mixed, GetMark(now, "ffn_mixed", (int)i)) && IsSame(inject, GetMark(now, "ffn_inject", (int)i));
			}
			else if (place == TOUCH_EXPERTS)
			{
				std::vector<float> list = touchByHand(GetMark(was, "ffn_block", (int)i));
				ok = ok && parting.place == "ffn_block" && IsSame(list, GetMark(now, "ffn_block", (int)i));
				ok = ok && IsSame(addByHand(streams, list, GetMark(was, "ffn_inject", (int)i)), GetMark(now, "res_layer", (int)i));
			}
			else
			{
				std::vector<float> list = touchByHand(GetMark(was, "res_layer", (int)i));
				ok = ok && IsSame(list, GetMark(now, "res_layer", (int)i));
				if (i + 1 < c.layers && (int32_t)(i + 1) != c.pleLayer) // The end of a layer is the start of the next.
				{
					Touch next = touch;
					next.layer = i + 1;
					next.place = TOUCH_START;
					Rerun other;
					if (!runFrom({ next }, other))
						return 1;
					ok = ok && IsSame(other.words.back().residual, again.words.back().residual) && IsSameState(other.run, again.run);
				}
			}
			Check("hand", ok);
			asked++;
			moved += !IsSame(again.words[0].residual, tape.words[touch.from].residual);
		}

	// 5. The same change made another way, by a run that knows nothing of touches, up to the last word.
	auto compareWith = [&](const char* name, const Touch& touch, const Model& other, const std::vector<float>* memory, double limit)
	{
		Rerun again;
		RunState plain = kept[touch.from];
		if (!runFrom({ touch }, again))
			return false;
		if (memory)
			plain.linear[touch.layer].memory = *memory;
		bool same = true;
		for (uint32_t t = touch.from; t < count; t++)
		{
			std::vector<float> logits, mine;
			plain.model = t == touch.from ? &other : &model;
			if (!StepToken(plain, tokens[t], &logits, nullptr, error))
			{
				PrintError(error);
				return false;
			}
			GetScores(again.run, again.words[t - touch.from].residual, mine);
			same = same && (limit > 0 ? GetGap(logits, mine) <= limit : IsSame(logits, mine));
		}
		plain.model = &model;
		Check(name, same && (limit > 0 || IsSameState(plain, again.run)));
		return true;
	};
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		Touch touch;
		touch.layer = i;
		touch.from = places[i % places.size()];
		touch.to = touch.from + 1;
		if (layer.linear)
		{
			touch.place = TOUCH_MEMORY;
			touch.kind = TOUCH_ADD;
			touch.amount = 0.125;
			touch.first = c.ssmHeadDim;
			touch.count = c.ssmHeadDim;
			std::vector<float> memory = kept[touch.from].linear[i].memory;
			for (size_t j = 0; j < touch.count; j++)
				memory[touch.first + j] = (float)(memory[touch.first + j] + 0.125);
			if (!compareWith("memory", touch, model, &memory, 0))
				return 1;
		}
		touch = Touch{ touch.from, touch.to, i, TOUCH_BLOCK, TOUCH_SCALE, 0, 0, 0, {} };
		Patched quiet;
		CopyModel(quiet, model);
		LayerWeights& still = quiet.model.layers[i];
		PatchWeight(quiet, layer.linear ? still.ssmOut : still.attnOut, [](uint64_t, uint64_t, uint64_t) { return 0.0; });
		if (!compareWith("off", touch, quiet.model, nullptr, 0))
			return 1;
		touch.place = TOUCH_EXPERTS;
		Patched idle;
		CopyModel(idle, model);
		PatchWeight(idle, idle.model.layers[i].expertDown, [](uint64_t, uint64_t, uint64_t) { return 0.0; });
		PatchWeight(idle, idle.model.layers[i].sharedDown, [](uint64_t, uint64_t, uint64_t) { return 0.0; });
		if (!compareWith("off", touch, idle.model, nullptr, 0))
			return 1;
		if (storage != STORAGE_FLOAT32) // Scaled weights would round their inputs differently in the other modes.
			continue;
		uint32_t dim = layer.linear ? c.ssmHeadDim : c.headDim, head = random() % (layer.linear ? c.ssmValueHeads : c.heads);
		touch.place = TOUCH_HEAD;
		touch.amount = 0.5;
		touch.first = head;
		Patched single;
		CopyModel(single, model);
		LayerWeights& alone = single.model.layers[i];
		PatchWeight(single, layer.linear ? alone.ssmOut : alone.attnOut, [&](uint64_t, uint64_t, uint64_t k) { return k / dim == head ? 0.5 : 1.0; });
		if (!compareWith("piece", touch, single.model, nullptr, LIMIT))
			return 1;
		const StepTrace::Mark* route = nullptr;
		int current = -1;
		for (const StepTrace::Mark& mark : tape.words[touch.from].step.marks)
		{
			current = mark.layer >= 0 ? mark.layer : current;
			if (current == (int)i && !strcmp(mark.name, "experts"))
				route = &mark;
		}
		uint32_t expert = (uint32_t)tape.words[touch.from].step.values[route->start];
		touch.place = TOUCH_EXPERT;
		touch.first = expert;
		Patched called;
		CopyModel(called, model);
		PatchWeight(called, called.model.layers[i].expertDown, [&](uint64_t e, uint64_t, uint64_t) { return e == expert ? 0.5 : 1.0; });
		if (!compareWith("piece", touch, called.model, nullptr, LIMIT))
			return 1;
	}
	Touch entry{ places.back(), places.back() + 1, 0, TOUCH_ENTRY, TOUCH_SCALE, 0.5, 0, 0, {} };
	Patched word;
	CopyModel(word, model);
	PatchWeight(word, word.model.embedding, [&](uint64_t, uint64_t r, uint64_t) { return r == (uint64_t)tokens[entry.from] ? 0.5 : 1.0; });
	if (!compareWith("entry", entry, word.model, nullptr, 0))
		return 1;

	// 6. After the touch the model goes on writing: the same words as a plain run fed with them.
	{
		Touch touch{ count - 1, count, c.layers / 2, TOUCH_EXPERTS, TOUCH_SCALE, 0, 0, 0, {} };
		Rerun again;
		if (!RunAgain(tape, { touch }, count, 6, again, error))
			return PrintError(error);
		RunState plain;
		if (!SeekTape(tape, count - 1, plain, error))
			return PrintError(error);
		uint32_t absent = 0;
		bool same = again.words.size() == 7;
		std::vector<float> logits;
		if (!StepTouched(plain, tokens[count - 1], { touch }, &logits, nullptr, absent, error))
			return PrintError(error);
		for (size_t k = 1; same && k < again.words.size(); k++)
		{
			int32_t next = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
			same = next == again.words[k].token;
			if (!StepToken(plain, next, &logits, nullptr, error))
				return PrintError(error);
		}
		Check("write", same && IsSameState(plain, again.run));
	}

	// 7. What cannot be done is refused.
	{
		Rerun again;
		Touch bad{ 0, 1, c.layers, TOUCH_BLOCK, TOUCH_SCALE, 0, 0, 0, {} };
		Check("refuse", !RunAgain(tape, { bad }, count, 0, again, error));
		bad = { 0, 1, 0, TOUCH_BLOCK, TOUCH_SCALE, 0, c.hidden, 1, {} };
		Check("refuse", !RunAgain(tape, { bad }, count, 0, again, error));
		bad = { count, count + 1, 0, TOUCH_BLOCK, TOUCH_SCALE, 0, 0, 0, {} };
		Check("refuse", !RunAgain(tape, { bad }, count, 0, again, error));
		RunState back;
		Check("refuse", !SeekTape(tape, count + 1, back, error));
	}

	// 8. The search, against a plain look at every word.
	{
		auto getBest = [](const std::vector<float>& x, uint32_t without)
		{
			uint32_t best = without == 0 ? 1 : 0;
			for (uint32_t i = 0; i < x.size(); i++)
				if (i != without && x[i] > x[best])
					best = i;
			return best;
		};
		auto getMargin = [&](const std::vector<float>& x)
		{
			uint32_t best = getBest(x, UINT32_MAX);
			return (double)x[best] - (double)x[getBest(x, best)];
		};
		FindRule rule;
		rule.margin = getMargin(scores[count / 2]) * 1.0001 + 1e-9;
		int expected = -1;
		for (uint32_t t = 0; t < count && expected < 0; t++)
			if (getMargin(scores[t]) < rule.margin)
				expected = (int)t;
		Check("find", FindWord(tape.words, nullptr, 0, rule) == expected);

		rule.kind = FIND_EXPERT;
		for (rule.layer = 0; rule.layer < c.layers; rule.layer++)
		{
			std::vector<std::vector<uint32_t>> routes;
			for (uint32_t t = 0; t < count; t++) // Called again by hand from what the experts read.
			{
				RunState scratch;
				StepTrace route;
				std::vector<float> out;
				StartRun(scratch, model, storage, 1);
				scratch.trace = &route;
				RunExperts(scratch, model.layers[rule.layer], GetMark(tape.words[t].step, "ffn_mixed", (int)rule.layer), out);
				routes.emplace_back(route.values.begin(), route.values.end());
			}
			rule.expert = routes[count - 1][0];
			expected = -1;
			for (uint32_t t = 0; t < count && expected < 0; t++)
				if (std::count(routes[t].begin(), routes[t].end(), rule.expert))
					expected = (int)t;
			Check("find", FindWord(tape.words, nullptr, 0, rule) == expected);
		}

		Touch strong{ 0, count, c.layers - 1, TOUCH_END, TOUCH_SCALE, -1, 0, 0, {} };
		Rerun again;
		if (!RunAgain(tape, { strong }, count, 0, again, error))
			return PrintError(error);
		rule.kind = FIND_WINNER;
		expected = -1;
		for (uint32_t t = 0; t < count && expected < 0; t++)
		{
			std::vector<float> mine;
			GetScores(again.run, again.words[t].residual, mine);
			if (getBest(mine, UINT32_MAX) != getBest(scores[t], UINT32_MAX))
				expected = (int)t;
		}
		Check("find", expected >= 0 && FindWord(again.words, tape.words.data(), tape.words.size(), rule) == expected);
		Check("find", FindWord(tape.words, tape.words.data(), tape.words.size(), rule) == -1);
	}

	uint32_t wrong = 0;
	std::string line = "{\"event\":\"tape\",\"stops\":" + std::to_string(tape.stops.size()) + ",\"asked\":" + std::to_string(asked) + ",\"moved\":" + std::to_string(moved);
	for (const auto& [name, tried] : g_tried)
	{
		wrong += g_wrong[name];
		line += ",\"" + name + "\":[" + std::to_string(g_wrong[name]) + "," + std::to_string(tried) + "]";
	}
	bool ok = wrong == 0 && moved * 2 >= asked;
	PrintLine(line + ",\"ok\":" + (ok ? "true" : "false") + "}");
	CloseModel(model);
	return ok ? 0 : 1;
}
