// Proves the circuits of a compiled Pulse file, each on its own questions or else on the text given.
// If one holds and there is a text, runs the text with it on. Disk and CPU only; the model file is only read.
//
// pulse_run MODEL.gguf [TOKENS.txt] FILE.circuit --seed N [--mode decode|fast|float32] [--words 24]
//
// Lines: text; then for each circuit: a proof for each question, judged for each proof, kept for each answer to keep,
// and `proven` or `refused`, with `on` if there is a text. A circuit that distorts the weights or has rules also gives, on the text, `answer`
// three times: before it goes in, with it in, and after it is out. The rules are not in the proof, but they are in the answers to keep.
// The verdict is also written in FILE.circuit, in a line of comment (Judged.h): the chat tells when a circuit goes in without it.

#include "../src/Judged.h"
#include "../src/SignalsDemiurge.h"

inline std::string WriteList(const std::vector<double>& values)
{
	std::string out = "[";
	for (double value : values)
		out += (out.size() > 1 ? "," : "") + (std::isnan(value) ? std::string("null") : WriteReal(value));
	return out + "]";
}

const char* g_outcomes[] = { "holds", "fails", "untested" };

inline std::string WriteNumbers(const Pulse::Tokens& tokens)
{
	std::string out = "[";
	for (int32_t token : tokens)
		out += (out.size() > 1 ? "," : "") + std::to_string(token);
	return out + "]";
}

inline void PrintReport(const Pulse::Circuit& circuit, const Pulse::Report& report)
{
	std::string head = "\",\"circuit\":\"" + circuit.name + "\"";
	for (const Pulse::ProofReport& proof : report.proofs)
	{
		std::string name = head + ",\"proof\":\"" + proof.name + "\"";
		for (size_t i = 0; i < proof.verdicts.size(); i++)
		{
			const Pulse::Verdict& v = proof.verdicts[i];
			PrintLine("{\"event\":\"proof" + name + ",\"question\":" + std::to_string(i) + ",\"outcome\":\"" + g_outcomes[v.outcome] + "\",\"why\":\"" + v.why + "\",\"first\":" + std::to_string(v.first) + ",\"base\":" + WriteReal(v.base)
				+ ",\"acting\":" + std::to_string(v.acting) + ",\"together\":" + WriteReal(v.together) + ",\"doses\":" + WriteList({ v.doses[0], v.doses[1] }) + ",\"draws\":" + WriteList(v.draws) + ",\"alone\":" + WriteList(v.alone) + ",\"equal_push\":" + WriteList(v.equalPush) + "}");
		}
		PrintLine("{\"event\":\"judged" + name + ",\"outcome\":\"" + g_outcomes[proof.outcome] + "\",\"held\":" + std::to_string(proof.held) + ",\"needed\":" + std::to_string(proof.needed) + ",\"questions\":" + std::to_string(proof.verdicts.size()) + ",\"chance\":" + WriteReal(proof.chance, 4) + "}");
	}
	for (size_t i = 0; i < report.kept.size(); i++)
		PrintLine("{\"event\":\"kept" + head + ",\"question\":" + std::to_string(i) + ",\"changed_at\":" + std::to_string(report.kept[i].changedAt) + ",\"before\":" + WriteNumbers(report.kept[i].before) + ",\"after\":" + WriteNumbers(report.kept[i].after) + "}");
}

inline bool ShowAnswers(Pulse::DemiurgeEngine& engine, Pulse::LiveRules& rules, const Pulse::RuledCircuit& ruled, const std::vector<int32_t>& tokens, uint32_t words, std::string& error)
{
	const Pulse::Circuit& circuit = ruled.circuit;
	for (const char* when : { "before", "in", "out" })
	{
		if (std::string(when) == "in" ? !Pulse::InjectRuled(engine.live, rules, ruled, error) : std::string(when) == "out" && !Pulse::EjectRuled(engine.live, rules, circuit.name))
			return false;
		Pulse::RulesRun run;
		RunState state;
		Pulse::Tokens answer;
		if (!Pulse::OpenRuled(engine.live, rules, engine.storage, tokens, words, nullptr, run, state, error) || !Pulse::AnswerWithRules(run, state, tokens, words, circuit.stop, answer, error))
			return false;
		PrintLine("{\"event\":\"answer\",\"circuit\":\"" + circuit.name + "\",\"when\":\"" + when + "\",\"matrices\":" + std::to_string(engine.live.changed.size()) + ",\"rules\":" + std::to_string(rules.all.list.size())
			+ ",\"skipped\":" + std::to_string(run.skipped) + ",\"words\":" + WriteNumbers(answer) + "}");
	}
	return true;
}

// The proof only looks at the last word of the question, without the rules; the answers to keep are read with them.
inline bool ProveRuled(Pulse::DemiurgeEngine& engine, Pulse::LiveRules& rules, Pulse::RuledCircuit& ruled, const std::vector<int32_t>& tokens, uint32_t seed, Pulse::Report& report, std::string& error)
{
	if (ruled.rules.list.empty())
		return Pulse::ProveCircuit(engine, ruled.circuit, tokens, seed, report, error);
	Pulse::Circuit alone = ruled.circuit;
	alone.kept.clear();
	if (!alone.proofs.empty() && !Pulse::ProveCircuit(engine, alone, tokens, seed, report, error))
		return false;
	if (!Pulse::KeepRuled(engine, rules, ruled, report.kept, error))
		return false;
	ruled.circuit.proven = (alone.proofs.empty() || alone.proven) && std::all_of(report.kept.begin(), report.kept.end(), [](const Pulse::AnswerReport& now) { return now.changedAt < 0; });
	return true;
}

// The word that decides the answer, with all of the circuit on.
inline bool ReadDeciding(Pulse::DemiurgeEngine& engine, Pulse::LiveRules& rules, const Pulse::RuledCircuit& ruled, const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& error)
{
	Pulse::RulesRun run;
	RunState state;
	if (!Pulse::InjectRuled(engine.live, rules, ruled, error))
		return false;
	bool good = Pulse::OpenRuled(engine.live, rules, engine.storage, tokens, 1, &ruled.circuit, run, state, error) && Pulse::StepRules(run, state, tokens.back(), &logits, error);
	Pulse::EjectRuled(engine.live, rules, ruled.circuit.name);
	return good;
}

int main(int argc, char** argv)
{
	std::vector<std::string> plain;
	std::string mode = "decode", error;
	long seed = -1, words = 24;
	for (int i = 1; i < argc; i++)
	{
		std::string name = argv[i];
		if (name == "--mode" && i + 1 < argc)
			mode = argv[++i];
		else if (name == "--seed" && i + 1 < argc)
			seed = atol(argv[++i]);
		else if (name == "--words" && i + 1 < argc)
			words = atol(argv[++i]);
		else
			plain.push_back(name);
	}
	if (plain.size() < 2 || plain.size() > 3 || seed < 0 || words < 1 || (mode != "decode" && mode != "fast" && mode != "float32"))
		return PrintError("usage: pulse_run MODEL.gguf [TOKENS.txt] FILE.circuit --seed N [--mode decode|fast|float32] [--words 24]");
#ifdef DQ_FAST_MATVEC
	g_fastMatVec = mode == "fast";
#else
	if (mode == "fast")
		return PrintError("this program was built without the fast mode");
#endif
	std::ifstream file(plain.back());
	std::vector<Pulse::RuledCircuit> circuits;
	std::vector<int32_t> tokens;
	bool withText = plain.size() == 3;
	Model model;
	if (!file)
		return PrintError("no file " + plain.back());
	if (!Pulse::ReadRuledCircuits(file, circuits, error) || (withText && !ReadTokens(plain[1], tokens, error)) || !OpenModel(plain[0], true, model, error))
		return PrintError(error);
	for (const Pulse::RuledCircuit& ruled : circuits)
	{
		const Pulse::Circuit& circuit = ruled.circuit;
		if (!Pulse::CheckPieces(model.config, circuit, error) || !Pulse::CheckDistortions(model, circuit, error) || !Pulse::CheckRulesModel(model.config, ruled.rules, error))
			return PrintError(error);
		if (!withText && (circuit.proofs.empty() ? circuit.kept.empty() : circuit.proofs[0].questions.empty()))
			return PrintError(circuit.name + " has no questions, so it needs a text");
	}
	Pulse::DemiurgeEngine engine;
	engine.live.model = &model;
	engine.storage = mode == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	std::vector<int32_t> pair;
	if (withText)
	{
		Pulse::DemiurgeText text;
		if (!Pulse::OpenText(engine, tokens, {}, text, error))
			return PrintError(error);
		PrintLine("{\"event\":\"text\",\"words\":" + std::to_string(tokens.size()) + ",\"answer\":" + std::to_string(text.answer) + ",\"runner_up\":" + std::to_string(text.runnerUp) + ",\"margin\":" + WriteReal(text.margin) + "}");
		pair = { (int32_t)text.answer, (int32_t)text.runnerUp };
	}
	Pulse::LiveRules rules;
	std::vector<Pulse::Judged> judged;
	for (Pulse::RuledCircuit& ruled : circuits)
	{
		const Pulse::Circuit& circuit = ruled.circuit;
		if (withText && (Pulse::IsSteady(circuit) || !ruled.rules.list.empty()) && !ShowAnswers(engine, rules, ruled, tokens, (uint32_t)words, error))
			return PrintError(error);
		if (circuit.proofs.empty() && circuit.kept.empty())
			continue;
		Pulse::Report report;
		if (!ProveRuled(engine, rules, ruled, tokens, (uint32_t)seed, report, error))
			return PrintError(error);
		PrintReport(circuit, report);
		PrintLine(std::string("{\"event\":\"") + (circuit.proven ? "proven" : "refused") + "\",\"circuit\":\"" + circuit.name + "\"}");
		judged.push_back({ circuit.name, Pulse::SumCircuit(ruled), circuit.proven, std::filesystem::path(plain[0]).filename().string() });
		if (!circuit.proven || !withText)
			continue;
		std::vector<float> logits;
		if (!ReadDeciding(engine, rules, ruled, tokens, logits, error))
			return PrintError(error);
		const std::vector<int32_t>& two = circuit.between.empty() ? pair : circuit.between;
		uint32_t winner = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
		PrintLine("{\"event\":\"on\",\"circuit\":\"" + circuit.name + "\",\"margin\":" + WriteReal((double)logits[(size_t)two[0]] - (double)logits[(size_t)two[1]]) + ",\"winner\":" + std::to_string(winner) + "}");
	}
	CloseModel(model);
	file.close();
	if (!judged.empty() && !Pulse::SaveJudged(plain.back(), judged, error))
		return PrintError(error);
	return 0;
}
