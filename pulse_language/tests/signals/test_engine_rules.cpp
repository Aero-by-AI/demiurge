// The rules on a tiny model.
//   none    without rules, and with one that never holds, every word has the bits of StepToken
//   steady  a rule from the first word of the answer is the same as a plug from that position on
//   when    the words in which a rule acts are found again here, by another way, from the trace of the engine; and the engine with
//           exactly those plugs gives the same bits
//   push    the same as putting the sum in the place of the shared expert
//   skip    the same as turning off every expert of the layer, without calculating them
//   stop    the words of the stop are written and the model goes on after them
//
//   file    a compiled program goes in and out: what it does is what its lines say, and the model comes back as it was
//
// test_engine_rules MODEL.gguf TOKENS.txt float32|decode FILE.circuit

#include <fstream>

#include "../../src/SignalsDemiurge.h"

static int g_failures = 0, g_checks = 0;

static void Check(const char* name, bool good, const std::string& more = "")
{
	g_checks++;
	g_failures += !good;
	if (!good)
		printf("FAIL %s %s\n", name, more.c_str());
}

using Logits = std::vector<std::vector<float>>;

struct Bench
{
	const Model* model;
	Storage storage;
	std::vector<int32_t> tokens;
	uint32_t start; // The last word of the question.
	RunState ready; // Before it.
};

static Logits RunRules(const Bench& bench, const Pulse::Rules& rules, const Sockets* base = nullptr, std::vector<std::vector<double>>* weights = nullptr, std::vector<std::vector<float>>* scales = nullptr, uint32_t* skipped = nullptr, std::vector<std::vector<float>>* pushes = nullptr)
{
	Pulse::RulesRun run;
	RunState state = bench.ready;
	std::string error;
	if (!Pulse::StartRules(run, bench.model->config, rules, base, error))
		printf("%s\n", error.c_str()), exit(2);
	Logits logits;
	for (size_t t = bench.start; t < bench.tokens.size(); t++)
	{
		logits.emplace_back();
		if (!Pulse::StepRules(run, state, bench.tokens[t], &logits.back(), error))
			printf("%s\n", error.c_str()), exit(2);
		if (weights)
			weights->push_back(run.signals.weights);
		if (scales)
			scales->push_back(run.signals.scales[0]);
		if (pushes)
			pushes->push_back(run.signals.pushes[0]);
	}
	if (skipped)
		*skipped = run.skipped;
	return logits;
}

// By the engine alone, word by word. sockets: one for each word.
static Logits RunPlugs(const Bench& bench, const std::vector<Sockets>& sockets, std::vector<StepTrace>* traces = nullptr)
{
	RunState state = bench.ready;
	std::string error;
	Logits logits;
	for (size_t t = bench.start; t < bench.tokens.size(); t++)
	{
		size_t word = t - bench.start;
		StepTrace trace;
		state.trace = traces ? &trace : nullptr;
		state.sockets = word < sockets.size() ? &sockets[word] : nullptr;
		logits.emplace_back();
		if (!StepToken(state, bench.tokens[t], &logits.back(), nullptr, error))
			printf("%s\n", error.c_str()), exit(2);
		if (traces)
			traces->push_back(trace);
	}
	return logits;
}

static double GetGap(const Logits& a, const Logits& b)
{
	double gap = 0, largest = 0;
	for (size_t t = 0; t < a.size(); t++)
		for (size_t i = 0; i < a[t].size(); i++)
		{
			gap = std::max(gap, (double)std::fabs(a[t][i] - b[t][i]));
			largest = std::max(largest, (double)std::fabs(b[t][i]));
		}
	return gap / largest;
}

static std::vector<float> GetTraced(const StepTrace& trace, const std::string& name, uint32_t layer)
{
	for (const StepTrace::Mark& mark : trace.marks)
		if (name == mark.name && mark.layer == (int)layer)
			return { trace.values.begin() + (long)mark.start, trace.values.begin() + (long)(mark.start + mark.count) };
	return {};
}

static std::vector<float> GetLeaving(const StepTrace& trace, uint32_t layer, uint32_t hidden)
{
	std::vector<float> residual = GetTraced(trace, "res_layer", layer), mean(hidden);
	for (uint32_t i = 0; i < hidden; i++)
	{
		long double sum = 0;
		for (size_t k = i; k < residual.size(); k += hidden)
			sum += residual[k];
		mean[i] = (float)(sum / (residual.size() / hidden));
	}
	return mean;
}

static long double GetCosine(const std::vector<float>& a, const std::vector<float>& b)
{
	long double along = 0, size = 0;
	for (size_t i = 0; i < a.size(); i++)
		along += (long double)a[i] * b[i], size += (long double)a[i] * a[i];
	return size > 0 ? along / std::sqrt(size) : 0;
}

static std::vector<float> DrawDirection(std::mt19937& random, uint32_t hidden)
{
	std::normal_distribution<float> normal;
	std::vector<float> direction(hidden);
	double size = 0;
	for (float& value : direction)
		value = normal(random), size += (double)value * value;
	for (float& value : direction)
		value = (float)(value / std::sqrt(size));
	return direction;
}

static Plug MakePlug(const Pulse::Piece& piece, float scale)
{
	Sockets sockets;
	Pulse::AddPlugs({ { piece, scale } }, 0, UINT32_MAX, sockets);
	return sockets.plugs[0];
}

// The words of the answer, one by one, with what is in now.
static Logits RunLive(Pulse::Live& live, const Pulse::LiveRules& rules, const Bench& bench, const Pulse::Circuit* last)
{
	Pulse::RulesRun run;
	RunState state;
	std::string error;
	Logits logits;
	if (!Pulse::OpenRuled(live, rules, bench.storage, { bench.tokens.begin(), bench.tokens.begin() + bench.start + 1 }, 40, last, run, state, error))
		printf("%s\n", error.c_str()), exit(2);
	for (size_t t = bench.start; t < bench.tokens.size(); t++)
	{
		logits.emplace_back();
		if (!Pulse::StepRules(run, state, bench.tokens[t], &logits.back(), error))
			printf("%s\n", error.c_str()), exit(2);
	}
	return logits;
}

static void TestFile(Bench& bench, Model& model, const char* path, const Logits& plain)
{
	std::string error, text;
	std::ifstream file(path, std::ios::binary);
	text.assign(std::istreambuf_iterator<char>(file), {});
	std::istringstream in(text);
	std::vector<Pulse::RuledCircuit> read;
	Check("file: reads", Pulse::ReadRuledCircuits(in, read, error) && read.size() == 2, error);
	if (read.size() != 2)
		return;
	for (const Pulse::RuledCircuit& ruled : read)
		Check("file: the same lines", text.find(Pulse::WriteRules(ruled.rules) + "end\n") != std::string::npos);
	Pulse::RuledCircuit &a = read[0], &b = read[1];
	const ModelConfig& c = model.config;
	Check("file: what it has", a.rules.signals.size() == 1 && a.rules.list.size() == 2 && a.circuit.distortions.size() == 1 && a.circuit.always.size() == 1 && a.circuit.kept.size() == 2
		&& b.rules.list.size() == 2 && Pulse::HasOnlyRules(b.circuit) && b.circuit.kept.size() == 1);

	Pulse::DemiurgeEngine engine;
	Pulse::Live& live = engine.live;
	Pulse::LiveRules rules;
	live.model = &model;
	engine.storage = bench.storage;
	Check("file: empty", RunLive(live, rules, bench, nullptr) == plain);
	Check("file: a goes in", Pulse::InjectRuled(live, rules, a, error), error);
	Check("file: twice", !Pulse::InjectRuled(live, rules, a, error) && rules.circuits.size() == 1);
	Logits onlyA = RunLive(live, rules, bench, &a.circuit);
	// The same by hand: the weights by Live, the rest plug by plug.
	{
		Bench now = bench;
		StartRun(now.ready, model, bench.storage, 64);
		Pulse::ConnectRun(live, now.ready);
		for (uint32_t t = 0; t < bench.start; t++)
			StepToken(now.ready, bench.tokens[t], nullptr, nullptr, error);
		Sockets base = live.sockets;
		Plug head = MakePlug(Pulse::Head(1, 0), 0);
		head.from = bench.start, head.to = bench.start + 1;
		base.plugs.push_back(head);
		Pulse::Rules one;
		Pulse::Rule rule;
		one.signals = a.rules.signals;
		rule.when = { { 0, true, 0 } };
		rule.last = 2, rule.fade = 1;
		rule.scales = { { Pulse::Shared(1), { 0.5f, -1, 0 } } };
		rule.pushes = { { c.layers - 1, { 0.5f, 0, -1 }, a.rules.list[0].pushes[0].direction } };
		one.list.push_back(rule);
		rule = Pulse::Rule{};
		rule.wait = 1, rule.last = 3;
		rule.skips = { c.layers - 1 };
		one.list.push_back(rule);
		Check("file: a is what it says", RunRules(now, one, &base) == onlyA && onlyA != plain);
	}
	Check("file: b goes in", Pulse::InjectRuled(live, rules, b, error), error);
	Logits both = RunLive(live, rules, bench, &a.circuit);
	Check("file: a leaves", Pulse::EjectRuled(live, rules, a.circuit.name));
	Logits onlyB = RunLive(live, rules, bench, nullptr);
	Check("file: b alone", onlyB == RunRules(bench, b.rules) && onlyB != plain && both != onlyA && both != onlyB);
	Check("file: a comes back", Pulse::InjectRuled(live, rules, a, error), error);
	Check("file: the order counts nothing", GetGap(RunLive(live, rules, bench, &a.circuit), both) < (bench.storage == STORAGE_FLOAT32 ? 2e-4 : 5e-2));
	Check("file: all leave", Pulse::EjectRuled(live, rules, a.circuit.name) && Pulse::EjectRuled(live, rules, b.circuit.name) && !Pulse::EjectRuled(live, rules, a.circuit.name));
	Check("file: as it was", RunLive(live, rules, bench, nullptr) == plain && RunPlugs(bench, {}) == plain && live.changed.empty() && rules.all.list.empty());

	for (Pulse::RuledCircuit& ruled : read)
	{
		std::vector<Pulse::AnswerReport> kept;
		Check("keep", Pulse::KeepRuled(engine, rules, ruled, kept, error), error);
		for (size_t i = 0; i < kept.size(); i++)
		{
			const Pulse::Kept& asked = ruled.circuit.kept[i];
			for (bool inside : { false, true })
			{
				bool still = !inside && !ruled.circuit.distortions.empty(); // The answer without it is read with its matrices already in 32 bits.
				if (inside)
					Pulse::InjectRuled(live, rules, ruled, error);
				if (still)
					Pulse::InjectStill(live, ruled.circuit, error);
				Pulse::RulesRun run;
				RunState state;
				Pulse::Tokens said;
				Pulse::OpenRuled(live, rules, bench.storage, asked.question, asked.words, inside ? &ruled.circuit : nullptr, run, state, error);
				Pulse::AnswerWithRules(run, state, asked.question, asked.words, ruled.circuit.stop, said, error);
				Check("keep: the answer", !said.empty() && said == (inside ? kept[i].after : kept[i].before));
				if (inside || still)
					Pulse::EjectRuled(live, rules, ruled.circuit.name);
			}
			Check("keep: the first other word", (kept[i].before == kept[i].after) == (kept[i].changedAt < 0));
		}
		Check("keep: out at the end", live.circuits.empty() && rules.circuits.empty());
	}

	const char* bad[][2] = { { "circuit B", "skip 1\ncircuit B" }, { "rule 1 3 0 again\n", "" }, { "when 0", "when 5" }, { "scale shared 1", "scale head 1 0" }, { "circuit B", "circuit B\nsomething 1" } };
	for (auto& pair : bad)
	{
		std::string other = text;
		size_t at = other.find(pair[0]);
		std::istringstream wrong(at == std::string::npos ? text : other.replace(at, std::string(pair[0]).size(), pair[1]));
		std::vector<Pulse::RuledCircuit> none;
		bool good = Pulse::ReadRuledCircuits(wrong, none, error);
		if (std::string(pair[1]).empty()) // Without its `rule` line the skip belongs to the rule before it: it reads, and it is another program.
			Check("file: another program", good && none[0].rules.list.size() == 1);
		else
			Check(pair[1], !good && none.empty() && !error.empty());
	}
}

int main(int argc, char** argv)
{
	std::string error;
	Bench bench;
	Model model;
	if (argc != 5 || !ReadTokens(argv[2], bench.tokens, error) || !OpenModel(argv[1], true, model, error))
		return PrintError("test_engine_rules MODEL TOKENS float32|decode " + error);
	const ModelConfig& c = model.config;
	bench.tokens.resize(std::min<size_t>(bench.tokens.size(), 30));
	bench.model = &model;
	bench.storage = std::string(argv[3]) == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	bench.start = 8;
	StartRun(bench.ready, model, bench.storage, 64);
	for (uint32_t t = 0; t < bench.start; t++)
		if (!StepToken(bench.ready, bench.tokens[t], nullptr, nullptr, error))
			return PrintError(error);
	size_t words = bench.tokens.size() - bench.start;
	std::mt19937 random(5);
	std::vector<StepTrace> traces;
	const Logits plain = RunPlugs(bench, {}, &traces);

	Check("none", RunRules(bench, {}) == plain);
	{
		Pulse::Rules idle;
		idle.signals.push_back({ 1, DrawDirection(random, c.hidden) });
		Pulse::Rule rule;
		rule.when.push_back({ 0, true, 2 });
		rule.scales = { { Pulse::Head(0, 0), { 0, 0, -1 } }, { Pulse::Shared(c.layers - 1), { 0, 0, -1 } } };
		rule.pushes = { { 1, { 1, 0, -1 }, DrawDirection(random, c.hidden) } };
		rule.skips = { 0 };
		idle.list.push_back(rule);
		Check("never holds", RunRules(bench, idle) == plain);
	}

	{
		Pulse::Rules rules;
		Pulse::Rule rule;
		rule.last = 0;
		rule.scales = { { Pulse::Head(0, 0), { 0.25f, 0, -1 } }, { Pulse::Shared(1), { -1, 0, -1 } } };
		rules.list.push_back(rule);
		Sockets sockets;
		sockets.plugs = { MakePlug(Pulse::Head(0, 0), 0.25f), MakePlug(Pulse::Shared(1), -1) };
		Logits with = RunRules(bench, rules);
		Check("steady", with == RunPlugs(bench, std::vector<Sockets>(words, sockets)) && with != plain);
		Sockets base;
		base.plugs = { MakePlug(Pulse::Shared(0), 0.5f) };
		Sockets both = sockets;
		both.plugs.insert(both.plugs.begin(), base.plugs[0]);
		Check("over what was plugged", RunRules(bench, rules, &base) == RunPlugs(bench, std::vector<Sockets>(words, both)));
	}

	int acted = 0, rested = 0;
	for (int trial = 0; trial < 24; trial++)
	{
		Pulse::Rules rules;
		uint32_t layer = random() % c.layers;
		rules.signals.push_back({ layer, DrawDirection(random, c.hidden) });
		std::vector<long double> seen;
		for (const StepTrace& trace : traces)
			seen.push_back(GetCosine(GetLeaving(trace, layer, c.hidden), rules.signals[0].direction));
		std::sort(seen.begin(), seen.end());
		Pulse::Rule rule;
		bool above = trial % 2 == 0;
		rule.when.push_back({ 0, above, (float)((seen[words / 2] + seen[words / 2 - 1]) / 2) });
		const uint32_t times[][4] = { { 0, 1, 0, 0 }, { 0, 2, 2, 0 }, { 1, 1, 3, 1 }, { 2, 3, 0, 0 } };
		rule.wait = times[trial % 4][0], rule.last = times[trial % 4][1], rule.fade = times[trial % 4][2], rule.once = times[trial % 4][3];
		bool route = trial % 3 == 0;
		Pulse::Gain follow = { 0.5f, -1, 0 }, off = { 0, 0, -1 };
		std::vector<Pulse::Piece> pieces;
		for (uint32_t l : { layer, 0u, std::min(layer + 1, c.layers - 1), c.layers - 1 })
			for (Pulse::Piece piece : { Pulse::Head(l, 0), Pulse::Shared(l) })
				if (std::none_of(pieces.begin(), pieces.end(), [&](const Pulse::Piece& other) { return other == piece; }))
					pieces.push_back(piece);
		for (const Pulse::Piece& piece : pieces)
			rule.scales.push_back({ piece, route ? follow : off });
		rules.list.push_back(rule);
		std::vector<std::vector<double>> weights;
		std::vector<std::vector<float>> scales;
		Logits with = RunRules(bench, rules, nullptr, &weights, &scales);

		std::vector<Sockets> sockets(words);
		for (size_t t = 0; t < words; t++)
			for (size_t i = 0; i < pieces.size(); i++)
				sockets[t].plugs.push_back(MakePlug(pieces[i], scales[t][i]));
		std::vector<StepTrace> again;
		Check("when: the bits", RunPlugs(bench, sockets, &again) == with);

		// The same rule told in another way: from the list of the words that hold, each word looks back.
		std::vector<bool> holds;
		std::vector<long double> cosine;
		for (const StepTrace& trace : again)
		{
			cosine.push_back(GetCosine(GetLeaving(trace, layer, c.hidden), rules.signals[0].direction));
			holds.push_back(above ? (float)cosine.back() > rule.when[0].value : (float)cosine.back() < rule.when[0].value);
		}
		std::vector<double> wanted(words, 0.0);
		for (size_t t = 0; t < words;)
		{
			if (!holds[t])
			{
				t++;
				continue;
			}
			size_t begin = t + rule.wait, end = begin + rule.last; // [begin, end) whole.
			for (size_t k = t; !rule.once && k < words && k <= end + rule.fade; k++) // Holding in the word in which it would leave, it stays.
				if (holds[k])
					end = std::max(end, k + rule.last);
			// While fading it may hold again: the words of the fade before it stay as they were.
			size_t from = begin, whole = begin + rule.last;
			for (size_t k = begin; k < words && k < end + rule.fade; k++)
			{
				for (size_t j = t; !rule.once && j <= k; j++)
					if (holds[j])
						whole = std::max(whole, j + rule.last);
				wanted[k] = k < whole ? 1 : std::max(0.0, 1 - (double)(k - whole + 1) / (rule.fade + 1));
				from = k + 1;
			}
			if (rule.once)
				break;
			t = std::max(from, t + 1);
		}
		for (size_t t = 0; t < words; t++)
		{
			Check("when: the time", std::fabs(wanted[t] - weights[t][0]) < 1e-9, std::to_string(trial) + " word " + std::to_string(t) + ": " + std::to_string(weights[t][0]) + " for " + std::to_string(wanted[t]));
			for (size_t i = 0; i < pieces.size(); i++)
			{
				bool late = pieces[i].layer <= layer;
				double weight = late ? (t ? wanted[t - 1] : 0) : wanted[t];
				double strength = route ? 0.5 - (double)(late ? (t ? cosine[t - 1] : 0) : cosine[t]) : 0;
				Check("when: the strength", std::fabs(scales[t][i] - (1 + (strength - 1) * weight)) < 1e-5);
			}
			acted += wanted[t] > 0;
			rested += wanted[t] == 0;
		}
	}
	Check("some acted and some did not", acted > 60 && rested > 60, std::to_string(acted) + " " + std::to_string(rested));

	for (int trial = 0; trial < 6; trial++)
	{
		uint32_t layer = 1 + random() % (c.layers - 1);
		Pulse::Rules rules;
		rules.signals.push_back({ layer - 1, DrawDirection(random, c.hidden) });
		Pulse::Rule rule;
		rule.last = 0;
		rule.pushes = { { layer, { 0.3f, trial % 2 ? 0.5f : 0.0f, trial % 2 ? 0 : -1 }, DrawDirection(random, c.hidden) } };
		rules.list.push_back(rule);
		std::vector<std::vector<float>> pushes;
		Logits with = RunRules(bench, rules, nullptr, nullptr, nullptr, nullptr, &pushes);
		// By the engine: the shared expert writes what it wrote and the push, which its own gate then makes smaller.
		RunState state = bench.ready;
		Logits wanted;
		for (size_t t = 0; t < words; t++)
		{
			StepTrace trace;
			Sockets sockets;
			Plug read = MakePlug(Pulse::Shared(layer), 1), put = read;
			read.action = PLUG_READ, put.action = PLUG_REPLACE;
			sockets.plugs = { read, put };
			sockets.read = [&](const Plug&, uint32_t, const float* result, uint32_t dim)
			{
				std::vector<float> mixed = GetTraced(trace, "ffn_mixed", layer);
				float gate = 0;
				RunMatVec(bench.storage, model.layers[layer].sharedSwitch, 0, mixed.data(), &gate, true);
				double size = 0, along = rule.pushes[0].strength.base;
				for (float value : mixed)
					size += (double)value * value;
				if (trial % 2)
					along += 0.5 * (double)GetCosine(GetLeaving(trace, layer - 1, c.hidden), rules.signals[0].direction);
				Check("push: how much", std::fabs(along - pushes[t][0]) < 1e-5);
				sockets.plugs[1].value.assign(result, result + dim);
				for (uint32_t i = 0; i < dim; i++)
					sockets.plugs[1].value[i] += (float)(along * std::sqrt(size) * rule.pushes[0].direction[i] / GetSigmoid(gate));
			};
			state.trace = &trace;
			state.sockets = &sockets;
			wanted.emplace_back();
			if (!StepToken(state, bench.tokens[bench.start + t], &wanted.back(), nullptr, error))
				return PrintError(error);
		}
		// In 8 bits a last digit can turn a step of the rounding of a layer above.
		Check("push", GetGap(with, wanted) < (bench.storage == STORAGE_FLOAT32 ? 2e-4 : 5e-2) && GetGap(with, plain) > 1e-3, std::to_string(GetGap(with, wanted)) + " " + std::to_string(GetGap(with, plain)));
	}

	{
		uint32_t layer = 1;
		Pulse::Rules rules;
		Pulse::Rule rule;
		rule.wait = 3;
		rule.last = 5;
		rule.skips = { layer };
		rules.list.push_back(rule);
		uint32_t skipped = 0;
		Logits with = RunRules(bench, rules, nullptr, nullptr, nullptr, &skipped);
		std::vector<Sockets> sockets(words);
		for (size_t t = 3; t < 8; t++)
		{
			for (uint32_t e = 0; e < c.experts; e++)
				sockets[t].plugs.push_back(MakePlug(Pulse::Expert(layer, e), 0));
			sockets[t].plugs.push_back(MakePlug(Pulse::Shared(layer), 0));
		}
		Check("skip", with == RunPlugs(bench, sockets) && with != plain);
		Check("skip: not calculated", skipped == 5);
		Check("skip: the words before", std::equal(with.begin(), with.begin() + 3, plain.begin()));
	}

	{
		Pulse::Rules rules;
		Pulse::Rule rule;
		rule.wait = 2;
		rule.stop = Pulse::STOP_THINKING;
		rule.stopWords = { 3, 4 };
		rules.list.push_back(rule);
		auto answer = [&](const Pulse::Rules& used)
		{
			Pulse::RulesRun run;
			RunState state = bench.ready;
			Pulse::Tokens said;
			Check("starts", Pulse::StartRules(run, c, used, nullptr, error), error);
			Check("answers", Pulse::AnswerWithRules(run, state, { bench.tokens.begin(), bench.tokens.begin() + bench.start + 1 }, 8, -1, said, error), error);
			return said;
		};
		Pulse::Tokens free = answer({}), said = answer(rules);
		RunState state = bench.ready;
		std::vector<float> logits;
		int32_t token = bench.tokens[bench.start];
		bool same = true;
		for (size_t t = 0; t < said.size(); t++) // What was written goes back in, and the model chooses the rest.
		{
			StepToken(state, token, &logits, nullptr, error);
			int32_t chosen = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
			token = said[t];
			same = same && (t == 2 ? token == 3 : t == 3 ? token == 4 : token == chosen);
		}
		Check("stop", said.size() == 8 && same && std::equal(free.begin(), free.begin() + 2, said.begin()));
	}

	TestFile(bench, model, argv[4], plain);

	auto refused = [&](const char* name, const std::function<void(Pulse::Rules&)>& change)
	{
		Pulse::Rules rules;
		rules.signals.push_back({ 1, DrawDirection(random, c.hidden) });
		rules.list.emplace_back();
		rules.list[0].skips = { 1 };
		change(rules);
		Pulse::RulesRun run;
		Check(name, !Pulse::StartRules(run, c, rules, nullptr, error) && !error.empty());
	};
	refused("layer", [&](Pulse::Rules& rules) { rules.list[0].skips = { c.layers }; });
	refused("signal layer", [&](Pulse::Rules& rules) { rules.signals[0].layer = c.layers; });
	refused("piece", [&](Pulse::Rules& rules) { rules.list[0].scales = { { Pulse::Head(0, 1000), { 0, 0, -1 } } }; });
	refused("hidden", [&](Pulse::Rules& rules) { rules.list[0].pushes = { { 1, { 1, 0, -1 }, DrawDirection(random, c.hidden + 1) } }; });
	refused("signal hidden", [&](Pulse::Rules& rules) { rules.signals[0].direction = DrawDirection(random, c.hidden - 1); });
	refused("word", [&](Pulse::Rules& rules) { rules.list[0].stop = Pulse::STOP_ANSWER, rules.list[0].stopWords = { (int32_t)c.vocab }; });
	printf("%d of %d passed, acted in %d words of %d\n", g_checks - g_failures, g_checks, acted, acted + rested);
	CloseModel(model);
	return g_failures != 0;
}
