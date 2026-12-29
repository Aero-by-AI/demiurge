// Pulse on the engine, on a tiny model. Bit by bit, no tolerance.
//   road     what the proof reads is what the whole text gives with the circuit connected
//   before   the words before the last one are untouched
//   weights  the same circuit done another way: the strength goes into a copy of the weights, for the last word only
//   luck     a piece taken by chance passes the proof about as often as the proof says it may: 1 in draws + 1
//   ask      the same for a circuit over 4 questions, and there at most the chance that the report says
//   answer   the answer to keep is the one the common road writes, word by word, with the circuit only on the last word of the question
//   between  the distance is the one of the two words asked for
//   draws    of the same kind and quarter of the layers, in use on this word, and none of the circuit
//
// test_engine MODEL.gguf TOKENS.txt float32|decode

#include "../src/PulseDemiurge.h"

static int g_failures = 0, g_checks = 0;

static void Check(const char* name, bool good, const std::string& more = "")
{
	g_checks++;
	g_failures += !good;
	if (!good)
		printf("FAIL %s %s\n", name, more.c_str());
}

static std::vector<std::vector<float>> RunText(const Model& model, Storage storage, const std::vector<int32_t>& tokens, const Sockets* sockets)
{
	RunState run;
	std::string error;
	StartRun(run, model, storage, (uint32_t)tokens.size());
	run.sockets = sockets;
	std::vector<std::vector<float>> logits(tokens.size());
	for (size_t t = 0; t < tokens.size(); t++)
		if (!StepToken(run, tokens[t], &logits[t], nullptr, error))
			printf("%s\n", error.c_str()), exit(2);
	return logits;
}

// The last matrix of an expert, or the columns of a head, times the strength. In float, so only where the engine also reads floats.
static double RunScaledWeights(const Pulse::DemiurgeText& text, Storage storage, const Pulse::Action& action, int32_t token)
{
	Model copy;
	copy.config = text.model->config;
	copy.embedding = text.model->embedding;
	copy.output = text.model->output;
	copy.headMix = text.model->headMix;
	copy.pleTable = text.model->pleTable;
	copy.layers = text.model->layers;
	const ModelConfig& c = copy.config;
	LayerWeights& layer = copy.layers[action.piece.layer];
	WeightView& w = action.piece.kind == Pulse::PIECE_EXPERT ? layer.expertDown : action.piece.kind == Pulse::PIECE_SHARED ? layer.sharedDown : layer.linear ? layer.ssmOut : layer.attnOut;
	uint64_t experts = std::max<uint64_t>(w.experts, 1);
	std::vector<float> room((size_t)(experts * w.rows * w.cols));
	for (uint64_t e = 0; e < experts; e++)
		for (uint64_t r = 0; r < w.rows; r++)
		{
			float* row = room.data() + (e * w.rows + r) * w.cols;
			DecodeRow(w.type, GetWeightRow(w, e, r), w.cols, row);
			for (uint64_t i = 0; i < w.cols; i++)
				if (action.piece.kind == Pulse::PIECE_SHARED || (action.piece.kind == Pulse::PIECE_EXPERT ? e == action.piece.index : i / GetHeadDim(c, action.piece.layer) == action.piece.index))
					row[i] *= action.strength;
		}
	w.data = (const uint8_t*)room.data();
	w.type = TYPE_F32;
	w.rowBytes = w.cols * sizeof(float);
	RunState run = text.before;
	run.model = &copy;
	run.storage = storage;
	std::string error;
	std::vector<float> logits;
	if (!StepToken(run, token, &logits, nullptr, error))
		printf("%s\n", error.c_str()), exit(2);
	return (double)logits[text.answer] - (double)logits[text.runnerUp];
}

// The answer written without Pulse: the whole text again for each word.
static Pulse::Tokens WriteSlowly(const Model& model, Storage storage, std::vector<int32_t> tokens, const Sockets* sockets, uint32_t words)
{
	Pulse::Tokens answer;
	while (answer.size() < words)
	{
		std::vector<float> last = RunText(model, storage, tokens, sockets).back();
		answer.push_back((int32_t)(std::max_element(last.begin(), last.end()) - last.begin()));
		tokens.push_back(answer.back());
	}
	return answer;
}

static void TestAnswers(Pulse::DemiurgeEngine& engine, Pulse::DemiurgeText& text, const std::vector<int32_t>& tokens)
{
	const Model& model = *engine.live.model;
	std::string error;
	uint32_t last = (uint32_t)tokens.size() - 1;
	std::mt19937 random(11);
	Pulse::Tokens plain, answer;
	Check("plain answer", Pulse::ReadAnswer(text, {}, 6, -1, plain, error) && plain == WriteSlowly(model, engine.storage, tokens, nullptr, 6) && plain[0] == (int32_t)text.answer, error);
	int changed = 0;
	for (int trial = 0; trial < 6; trial++)
	{
		std::vector<Pulse::Action> actions;
		for (int i = 0; i < 4; i++)
			actions.push_back({ Pulse::GetPiece(text.pool[random() % text.pool.size()]), trial % 2 ? -6.0f : 9.0f });
		Sockets sockets;
		Pulse::AddPlugs(actions, last, last + 1, sockets);
		Check("answer", Pulse::ReadAnswer(text, actions, 6, -1, answer, error) && answer == WriteSlowly(model, engine.storage, tokens, &sockets, 6), error);
		changed += answer != plain;
	}
	Check("some answer changed", changed > 0);
	Check("stops", Pulse::ReadAnswer(text, {}, 6, plain[0], answer, error) && answer == Pulse::Tokens({ plain[0] }));

	std::vector<float> logits = RunText(model, engine.storage, tokens, nullptr).back();
	double margin = 0;
	for (int32_t a : { 3, 40, (int32_t)text.runnerUp })
	{
		Pulse::DemiurgeText two;
		int32_t b = a == 7 ? 8 : 7;
		Check("between", Pulse::OpenText(engine, tokens, { a, b }, two, error) && Pulse::ReadMargin(two, {}, margin, error) && margin == two.margin && margin == (double)logits[(size_t)a] - (double)logits[(size_t)b] && two.answer == text.answer);
	}
	Pulse::DemiurgeText none;
	Check("no such word", !Pulse::OpenText(engine, { 1, (int32_t)model.config.vocab }, {}, none, error) && !Pulse::OpenText(engine, tokens, { 1, -1 }, none, error) && !Pulse::OpenText(engine, {}, {}, none, error));
}

// Pieces by chance over 4 questions: the report has to be the one of each question alone, and few may pass.
static void TestQuestions(Pulse::DemiurgeEngine& engine, Pulse::DemiurgeText& text, const std::vector<int32_t>& tokens)
{
	std::string error;
	std::vector<Pulse::Tokens> questions;
	for (size_t i = 0; i < 4; i++)
		questions.emplace_back(tokens.begin() + (long)i * 5, tokens.begin() + (long)i * 5 + 12);
	std::mt19937 random(17);
	int held = 0, judged = 0;
	double chance = 0;
	for (int trial = 0; trial < 60; trial++)
	{
		Pulse::Piece piece = Pulse::GetPiece(text.pool[random() % text.pool.size()]);
		Pulse::Circuit circuit = Pulse::MakeCircuit("Ask");
		Pulse::Scale(circuit, { piece }, 0);
		Pulse::Prove(circuit, { piece }, Pulse::Random(5), "key", questions);
		Pulse::Report report;
		if (!Pulse::ProveCircuit(engine, circuit, {}, (uint32_t)trial, report, error))
		{
			Check("runs questions", false, error);
			return;
		}
		const Pulse::ProofReport& proof = report.proofs[0];
		chance = proof.chance;
		judged += proof.outcome != Pulse::OUTCOME_UNTESTED;
		held += circuit.proven;
		for (size_t i = 0; trial < 8 && i < questions.size(); i++)
		{
			Pulse::DemiurgeText one;
			double margin = 0;
			Check("each question", Pulse::OpenText(engine, questions[i], {}, one, error) && Pulse::ReadMargin(one, { { piece, 0 } }, margin, error) && proof.verdicts[i].base == one.margin && proof.verdicts[i].together == margin - one.margin
				&& proof.verdicts[i].first == (int32_t)one.answer && (proof.verdicts[i].acting == 1) == (Pulse::GetPieceSize(one, piece) > 0));
		}
	}
	Check("luck of questions", held <= judged * chance + 3 * std::sqrt(judged * chance * (1 - chance)), std::to_string(held) + " of " + std::to_string(judged));
	printf("over questions %d of %d held\n", held, judged);
}

int main(int argc, char** argv)
{
	std::string error;
	std::vector<int32_t> tokens;
	Model model;
	if (argc != 4 || !ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], true, model, error))
		return PrintError("test_engine MODEL TOKENS float32|decode " + error);
	tokens.resize(std::min<size_t>(tokens.size(), 40));
	Storage storage = std::string(argv[3]) == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	const ModelConfig& c = model.config;
	Pulse::DemiurgeEngine engine;
	engine.live.model = &model;
	engine.storage = storage;
	Pulse::DemiurgeText text;
	if (!Pulse::OpenText(engine, tokens, {}, text, error))
		return PrintError(error);
	std::vector<std::vector<float>> plain = RunText(model, storage, tokens, nullptr);
	uint32_t last = (uint32_t)tokens.size() - 1;
	double margin = 0;
	Check("untouched", Pulse::ReadMargin(text, {}, margin, error) && margin == text.margin && margin == (double)plain[last][text.answer] - (double)plain[last][text.runnerUp]);

	std::vector<float> order = plain[last];
	std::sort(order.rbegin(), order.rend());
	Check("first two words", text.answer != text.runnerUp && plain[last][text.answer] == order[0] && plain[last][text.runnerUp] == order[1]);

	std::mt19937 random(5);
	const float strengths[] = { 0, 0.3f, -1, 2.5f, 1.0009765625f };
	int moved = 0, drawn = 0;
	for (int trial = 0; trial < 25; trial++)
	{
		Pulse::Group group;
		for (int i = 0; i < 1 + trial % 4; i++)
		{
			Pulse::Piece piece = Pulse::GetPiece(text.pool[random() % text.pool.size()]);
			if (std::find(group.begin(), group.end(), piece) == group.end())
				group.push_back(piece);
		}
		float strength = strengths[trial % 5];
		Pulse::Circuit circuit = Pulse::MakeCircuit("Trial");
		Pulse::Scale(circuit, group, strength);
		Pulse::Prove(circuit, group, Pulse::Random(5));
		Sockets sockets;
		Check("refused before the proof", !Pulse::ConnectCircuit(c, circuit, last, sockets, error) && sockets.plugs.empty());
		Check("connects", Pulse::ConnectCircuit(c, circuit, last, sockets, error, true) && sockets.plugs.size() == group.size());
		std::vector<std::vector<float>> with = RunText(model, storage, tokens, &sockets);
		Check("road", Pulse::ReadMargin(text, Pulse::ListActions(circuit), margin, error) && margin == (double)with[last][text.answer] - (double)with[last][text.runnerUp], std::to_string(margin));
		Check("before", std::equal(with.begin(), with.end() - 1, plain.begin()));
		moved += margin != text.margin;
		if (storage == STORAGE_FLOAT32 && group.size() == 1) // There the scaled weights and the scaled result round apart by a hair.
		{
			double weights = RunScaledWeights(text, storage, { group[0], strength }, tokens.back());
			double largest = std::fabs(*std::max_element(plain[last].begin(), plain[last].end(), [](float a, float b) { return std::fabs(a) < std::fabs(b); }));
			Check("weights", std::fabs(weights - margin) <= 2e-5 * largest, std::to_string(weights) + " " + std::to_string(margin));
		}
		Pulse::Group other;
		std::vector<Pulse::Action> rest = { { Pulse::GetPiece(text.pool[random() % text.pool.size()]), 0 } };
		bool full = Pulse::DrawPieces(text, group, rest, random, other);
		drawn += full;
		for (size_t i = 0; i < other.size(); i++)
		{
			Check("draw acts", Pulse::GetPieceSize(text, other[i]) > 0);
			Check("draw is another", std::find(group.begin(), group.end(), other[i]) == group.end() && !(other[i] == rest[0].piece));
			if (full)
				Check("draw is alike", other[i].kind == group[i].kind && other[i].layer * 4 / c.layers == group[i].layer * 4 / c.layers);
		}
	}
	Check("something moved", moved >= 20, std::to_string(moved));
	Check("something drawn", drawn >= 5, std::to_string(drawn));

	// With 5 draws, 1 in 6. A little room for the few trials, and none for a proof that lets anything pass.
	int judged = 0, held = 0;
	for (int trial = 0; trial < 300; trial++)
	{
		Pulse::Piece piece = Pulse::GetPiece(text.pool[random() % text.pool.size()]);
		Pulse::Circuit circuit = Pulse::MakeCircuit("Luck");
		Pulse::Scale(circuit, { piece }, 0);
		Pulse::Prove(circuit, { piece }, Pulse::Random(5));
		Pulse::Verdict verdict;
		std::mt19937 seed((uint32_t)trial);
		if (!Pulse::RunProof(text, circuit, circuit.proofs[0], true, seed, verdict, error))
			return PrintError(error);
		judged += verdict.outcome != Pulse::OUTCOME_UNTESTED;
		held += verdict.outcome == Pulse::OUTCOME_HOLDS;
	}
	Check("luck", held <= judged / 6.0 + 3 * std::sqrt(judged * 5 / 36.0), std::to_string(held) + " of " + std::to_string(judged));

	TestAnswers(engine, text, tokens);
	TestQuestions(engine, text, tokens);
	Pulse::Circuit ghost = Pulse::MakeCircuit("Ghost");
	Pulse::Scale(ghost, { Pulse::Expert(c.layers, 0) }, 0);
	Pulse::Prove(ghost, { Pulse::Expert(c.layers, 0) }, Pulse::Random(5));
	Sockets none;
	Check("no such layer", !Pulse::CheckPieces(c, ghost, error) && !Pulse::ConnectCircuit(c, ghost, last, none, error, true));
	ghost.proofs[0].actions[0].piece = Pulse::Head(0, 1000);
	Check("no such head", !Pulse::CheckPieces(c, ghost, error));
	printf("%d of %d passed, %d of 25 moved the answer, %d full draws, by chance %d of %d held\n", g_checks - g_failures, g_checks, moved, drawn, held, judged);
	CloseModel(model);
	return g_failures != 0;
}
