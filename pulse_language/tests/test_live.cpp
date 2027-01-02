// Circuits that distort the weights, going in and out of a tiny model.
//   matrix   the matrices with the circuit in are those written here, by another way
//   weights  and what the engine gives is what it gives with them (in 8 bits a last digit can turn a whole step of the rounding of a
//            layer above, so there it is asked bit by bit with the same matrices, and only the float32 mode also takes the ones made here)
//   road     the same words by the block reader of the chat
//   out      after the last one leaves, the model is the one of the file: same pointers, same bits
//   order    in and out in any order gives what is left, and nothing else
//   middle   in and out during a text: the words already read stay
//   proof    with a circuit in the weights, the proof reads the distance of the distorted model
//
// test_live MODEL.gguf TOKENS.txt float32|decode [FILE.circuit OUT.bin]      with a file: only writes the matrices, before and after

#include <map>

#include "../src/PulseDemiurge.h"
#include "../../direct_query/src/Block.h"

static int g_failures = 0, g_checks = 0;

static void Check(const char* name, bool good, const std::string& more = "")
{
	g_checks++;
	g_failures += !good;
	if (!good)
		printf("FAIL %s %s\n", name, more.c_str());
}

using Logits = std::vector<std::vector<float>>;

static Logits RunText(const Model& model, Storage storage, const std::vector<int32_t>& tokens, const Sockets* sockets)
{
	RunState run;
	std::string error;
	StartRun(run, model, storage, (uint32_t)tokens.size());
	run.sockets = sockets;
	Logits logits(tokens.size());
	for (size_t t = 0; t < tokens.size(); t++)
		if (!StepToken(run, tokens[t], &logits[t], nullptr, error))
			printf("%s\n", error.c_str()), exit(2);
	return logits;
}

static double GetGap(const Logits& a, const Logits& b)
{
	double gap = 0, largest = 0;
	for (size_t t = 0; t < a.size(); t++)
		for (size_t i = 0; i < a[t].size(); i++)
		{
			gap = std::max(gap, (double)std::fabs(a[t][i] - b[t][i]));
			largest = std::max(largest, (double)std::fabs(a[t][i]));
		}
	return gap / largest;
}

static std::vector<float> DecodeMatrix(const WeightView& w)
{
	std::vector<float> room((size_t)(w.rows * w.cols));
	for (uint64_t r = 0; r < w.rows; r++)
		DecodeRow(w.type, GetWeightRow(w, 0, r), w.cols, room.data() + r * w.cols);
	return room;
}

// The matrices of a layer that write in the stream, found here without the library.
static std::vector<WeightView*> ListMatrices(LayerWeights& layer) { return { layer.linear ? &layer.ssmOut : &layer.attnOut, &layer.sharedDown }; }

// Distorts by hand, one element at a time, and gives the way back.
struct ByHand
{
	std::list<std::vector<float>> rooms;
	std::vector<std::pair<WeightView*, WeightView>> back;
	std::vector<const WeightView*> order;

	void Put(WeightView* w, const std::vector<float>& matrix)
	{
		back.push_back({ w, *w });
		order.push_back(w);
		rooms.push_back(matrix);
		w->data = (const uint8_t*)rooms.back().data();
		w->type = TYPE_F32;
		w->rowBytes = w->cols * 4;
	}

	void Undo()
	{
		for (size_t i = back.size(); i-- > 0;)
			*back[i].first = back[i].second;
		back.clear();
	}
};

static std::vector<float> Draw(std::mt19937& random, size_t count, double size)
{
	std::normal_distribution<double> draw(0, size);
	std::vector<float> values(count);
	for (float& value : values)
		value = (float)draw(random);
	return values;
}

static int WriteMatrices(Pulse::Live& live, const char* circuitPath, const char* outPath)
{
	std::string error;
	std::ifstream in(circuitPath);
	std::vector<Pulse::Circuit> circuits;
	if (!Pulse::ReadCircuits(in, circuits, error) || !Pulse::InjectCircuit(live, circuits[0], error))
		return PrintError(error);
	FILE* out = fopen(outPath, "wb");
	for (const Pulse::Live::Changed& changed : live.changed)
	{
		uint32_t head[4] = { changed.layer, (uint32_t)changed.matrix, (uint32_t)changed.original.rows, (uint32_t)changed.original.cols };
		std::vector<float> before = DecodeMatrix(changed.original);
		fwrite(head, 4, 4, out);
		fwrite(before.data(), 4, before.size(), out);
		fwrite(changed.room.data(), 4, changed.room.size(), out);
	}
	fclose(out);
	return 0;
}

int main(int argc, char** argv)
{
	std::string error;
	std::vector<int32_t> tokens;
	Model model;
	if ((argc != 4 && argc != 6) || !ReadTokens(argv[2], tokens, error) || !OpenModel(argv[1], true, model, error))
		return PrintError("test_live MODEL TOKENS float32|decode [FILE.circuit OUT.bin] " + error);
	Pulse::DemiurgeEngine engine;
	Pulse::Live& live = engine.live;
	live.model = &model;
	if (argc == 6)
		return WriteMatrices(live, argv[4], argv[5]);
	tokens.resize(std::min<size_t>(tokens.size(), 24));
	Storage storage = engine.storage = std::string(argv[3]) == "float32" ? STORAGE_FLOAT32 : STORAGE_DECODE;
	const ModelConfig& c = model.config;
	std::mt19937 random(9);
	const Logits plain = RunText(model, storage, tokens, nullptr);
	std::vector<LayerWeights> asOpened = model.layers;
	auto isPlain = [&]()
	{
		bool same = live.changed.empty() && live.sockets.plugs.empty();
		for (uint32_t i = 0; i < c.layers; i++)
			for (size_t k = 0; k < 2; k++)
				same = same && ListMatrices(model.layers[i])[k]->data == ListMatrices(asOpened[i])[k]->data && ListMatrices(model.layers[i])[k]->type == ListMatrices(asOpened[i])[k]->type && ListMatrices(model.layers[i])[k]->rowBytes == ListMatrices(asOpened[i])[k]->rowBytes;
		return same && RunText(model, storage, tokens, &live.sockets) == plain;
	};

	int moved = 0;
	for (int trial = 0; trial < 12; trial++)
	{
		Pulse::Circuit circuit = Pulse::MakeCircuit("Trial");
		ByHand hand;
		uint32_t first = random() % c.layers;
		std::vector<uint32_t> layers = { first, (uint32_t)((first + 1 + random() % (c.layers - 1)) % c.layers), first }; // The last on top of the first.
		const float strengths[] = { 1, 2, -0.7f, 0.5f };
		bool adds = trial % 3 == 2;
		for (size_t n = 0; n < layers.size(); n++)
		{
			float strength = strengths[(trial + n) % 4];
			LayerWeights& layer = model.layers[layers[n]];
			if (adds)
			{
				bool shared = n == 1;
				WeightView* w = ListMatrices(layer)[shared];
				uint32_t rank = 1 + random() % 3;
				std::vector<float> up = Draw(random, rank * w->rows, 0.05), read = Draw(random, rank * w->cols, 0.05), matrix = DecodeMatrix(*w);
				Pulse::Add(circuit, layers[n], shared ? Pulse::MATRIX_SHARED : layer.linear ? Pulse::MATRIX_MEMORY : Pulse::MATRIX_ATTENTION, rank, up, read, strength);
				for (uint64_t r = 0; r < w->rows; r++)
					for (uint64_t i = 0; i < w->cols; i++)
					{
						long double change = 0;
						for (uint32_t k = 0; k < rank; k++)
							change += (long double)up[k * w->rows + r] * read[k * w->cols + i];
						matrix[r * w->cols + i] = (float)(matrix[r * w->cols + i] + strength * change);
					}
				hand.Put(w, matrix);
				continue;
			}
			std::vector<float> direction = Draw(random, c.hidden, 3);
			long double size = 0;
			for (float value : direction)
				size += (long double)value * value;
			Pulse::Remove(circuit, layers[n], direction, strength);
			for (WeightView* w : ListMatrices(layer))
			{
				std::vector<float> matrix = DecodeMatrix(*w), changed = matrix;
				for (uint64_t i = 0; i < w->cols; i++)
				{
					long double along = 0;
					for (uint64_t r = 0; r < w->rows; r++)
						along += (long double)direction[r] * matrix[r * w->cols + i];
					for (uint64_t r = 0; r < w->rows; r++)
						changed[r * w->cols + i] = (float)(matrix[r * w->cols + i] - strength * direction[r] * along / size);
					if (n == 0 && strength == 1) // Taken out: what is left has nothing along it.
					{
						long double left = 0, whole = 0;
						for (uint64_t r = 0; r < w->rows; r++)
							left += (long double)direction[r] * changed[r * w->cols + i], whole += std::fabs((long double)direction[r] * matrix[r * w->cols + i]);
						Check("removed", std::fabs(left) <= 1e-5 * whole + 1e-12);
					}
				}
				hand.Put(w, changed);
			}
		}
		Logits wanted = RunText(model, storage, tokens, nullptr);
		hand.Undo();
		Check("in", Pulse::InjectCircuit(live, circuit, error) && !live.changed.empty(), error);
		Logits with = RunText(model, storage, tokens, &live.sockets);
		if (storage == STORAGE_FLOAT32)
			Check("weights", GetGap(with, wanted) <= 2e-4, std::to_string(GetGap(with, wanted)));
		// What was made here for each matrix, the last time that it was put in.
		std::map<const WeightView*, const std::vector<float>*> made;
		auto room = hand.rooms.begin();
		for (const WeightView* w : hand.order)
			made[w] = &*room++;
		Check("how many", made.size() == live.changed.size());
		ByHand same;
		std::vector<std::pair<WeightView*, WeightView>> inside;
		for (const Pulse::Live::Changed& changed : live.changed)
		{
			WeightView* w = Pulse::GetMatrix(model.layers[changed.layer], changed.matrix);
			const std::vector<float>* mine = made.count(w) ? made[w] : nullptr;
			double gap = 1, largest = 0;
			if (mine && mine->size() == changed.room.size())
			{
				gap = 0;
				for (size_t i = 0; i < mine->size(); i++)
					gap = std::max(gap, (double)std::fabs((*mine)[i] - changed.room[i])), largest = std::max(largest, (double)std::fabs((*mine)[i]));
				gap /= largest;
			}
			Check("matrix", gap <= 1e-6, std::to_string(gap));
			inside.push_back({ w, *w });
			same.Put(w, changed.room);
		}
		Check("same bits", RunText(model, storage, tokens, nullptr) == with);
		for (auto& [w, view] : inside)
			*w = view;
		moved += GetGap(with, plain) > 1e-3;

		RunState run;
		BlockWork work;
		std::vector<float> block;
		StartRun(run, model, storage, (uint32_t)tokens.size());
		Pulse::ConnectRun(live, run);
		Check("block", RunBlock(run, work, tokens.data(), (uint32_t)tokens.size(), 0, &block, nullptr, nullptr, error), error);
		Logits rows;
		for (size_t t = 0; t < tokens.size(); t++)
			rows.emplace_back(block.begin() + (long)(t * c.vocab), block.begin() + (long)((t + 1) * c.vocab));
		Check("road", GetGap(rows, with) <= 2e-4, std::to_string(GetGap(rows, with)));
		Check("twice", !Pulse::InjectCircuit(live, circuit, error) && error.find("already in") != std::string::npos && RunText(model, storage, tokens, &live.sockets) == with);
		Check("not there", !Pulse::EjectCircuit(live, "Other") && RunText(model, storage, tokens, &live.sockets) == with);
		Check("out", Pulse::EjectCircuit(live, "Trial") && isPlain());
	}
	Check("something moved", moved >= 10, std::to_string(moved));

	// Three circuits: two on the same matrices and one of pieces.
	Pulse::Circuit circuits[3] = { Pulse::MakeCircuit("A"), Pulse::MakeCircuit("B"), Pulse::MakeCircuit("C") };
	Pulse::Remove(circuits[0], 1, Draw(random, c.hidden, 1), 1);
	Pulse::Remove(circuits[1], 1, Draw(random, c.hidden, 1), 1.5f);
	Pulse::Reinforce(circuits[1], 2, Draw(random, c.hidden, 1), 1);
	Pulse::ScaleAlways(circuits[2], { Pulse::Head(0, 0), Pulse::Shared(2) }, 0.25f);
	auto put = [&](std::vector<int> which)
	{
		live.circuits.clear();
		Pulse::RefreshLive(live);
		for (int i : which)
			Check("put", Pulse::InjectCircuit(live, circuits[i], error), error);
		return RunText(model, storage, tokens, &live.sockets);
	};
	Logits alone[3] = { put({ 0 }), put({ 1 }), put({ 2 }) }, last = put({ 1, 2 }), all = put({ 0, 1, 2 });
	Check("each is another", alone[0] != alone[1] && alone[1] != alone[2] && alone[2] != plain && all != last);
	Check("first leaves", Pulse::EjectCircuit(live, "A") && RunText(model, storage, tokens, &live.sockets) == last);
	Check("second leaves", Pulse::EjectCircuit(live, "B") && RunText(model, storage, tokens, &live.sockets) == alone[2]);
	Check("all left", Pulse::EjectCircuit(live, "C") && isPlain());

	// Pieces in every word: the same as their columns, or the whole matrix, times the strength.
	{
		LayerWeights& layer = model.layers[0];
		WeightView* out = ListMatrices(layer)[0], *shared = ListMatrices(model.layers[2])[1];
		std::vector<float> matrix = DecodeMatrix(*out), whole = DecodeMatrix(*shared);
		for (uint64_t r = 0; r < out->rows; r++)
			for (uint32_t i = 0; i < GetHeadDim(c, 0); i++)
				matrix[r * out->cols + i] *= 0.25f;
		for (float& value : whole)
			value *= 0.25f;
		ByHand hand;
		hand.Put(out, matrix);
		hand.Put(shared, whole);
		Logits wanted = RunText(model, storage, tokens, nullptr);
		hand.Undo();
		// Decode: the piece keeps its matrix in 8 bits and the copy made here is in 32, so there only the plugs are compared.
		if (storage == STORAGE_FLOAT32)
			Check("pieces", GetGap(alone[2], wanted) <= 2e-4, std::to_string(GetGap(alone[2], wanted)));
		Sockets plugs;
		for (AddressKind kind : { Pulse::GetAddressKind(Pulse::Head(0, 0).kind), Pulse::GetAddressKind(Pulse::Shared(2).kind) })
		{
			Plug plug;
			plug.kind = kind;
			plug.layer = plugs.plugs.empty() ? 0 : 2;
			plug.action = PLUG_SCALE;
			plug.scale = 0.25f;
			plugs.plugs.push_back(plug);
		}
		Check("plugs", RunText(model, storage, tokens, &plugs) == alone[2]);
	}

	// In at the word 8, out at the word 16.
	{
		RunState run;
		StartRun(run, model, storage, (uint32_t)tokens.size());
		Pulse::ConnectRun(live, run);
		Logits rows(tokens.size());
		RunState kept;
		for (size_t t = 0; t < tokens.size(); t++)
		{
			if (t == 8)
				Check("in at 8", Pulse::InjectCircuit(live, circuits[1], error), error);
			if (t == 16)
				Check("out at 16", Pulse::EjectCircuit(live, "B"));
			Check("step", StepToken(run, tokens[t], &rows[t], nullptr, error), error);
			if (t == 15)
				kept = run;
		}
		Check("before it came in", std::equal(rows.begin(), rows.begin() + 8, plain.begin()));
		Check("while in", rows[8] != plain[8] && rows[15] != plain[15]);
		std::vector<float> next;
		Check("after it left", StepToken(kept, tokens[16], &next, nullptr, error) && next == rows[16]);
		Check("plain after", isPlain());
	}

	// The proof inside the distorted model, and the piece that is changed always is never drawn.
	{
		Pulse::Circuit circuit = circuits[1];
		Pulse::ScaleAlways(circuit, { Pulse::Shared(0), Pulse::Shared(2) }, 0); // One below and one above the piece of the proof.
		Pulse::Group key = { Pulse::Shared(1) };
		Pulse::Scale(circuit, key, 0);
		Pulse::Prove(circuit, key, Pulse::Random(5));
		Pulse::Keep(circuit, tokens, 5);
		Pulse::Report report;
		Check("proves", Pulse::ProveCircuit(engine, circuit, tokens, 3, report, error), error);
		Check("model back after the proof", isPlain());
		Check("in to compare", Pulse::InjectCircuit(live, circuit, error), error);
		Logits steady = RunText(model, storage, tokens, &live.sockets);
		Sockets sockets = live.sockets;
		uint32_t end = (uint32_t)tokens.size() - 1;
		Check("connects", Pulse::ConnectCircuit(c, circuit, end, sockets, error, true), error);
		Logits whole = RunText(model, storage, tokens, &sockets);
		std::vector<float> order = steady[end];
		size_t a = (size_t)(std::max_element(order.begin(), order.end()) - order.begin()), b = a ? 0 : 1;
		for (size_t i = 0; i < order.size(); i++)
			if (i != a && order[i] > order[b])
				b = i;
		const Pulse::Verdict& v = report.proofs[0].verdicts[0];
		double base = (double)steady[end][a] - (double)steady[end][b], now = (double)whole[end][a] - (double)whole[end][b];
		Check("proof base", v.base == base && v.first == (int32_t)a, std::to_string(v.base) + " " + std::to_string(base));
		Check("proof moved", v.together == now - base, std::to_string(v.together) + " " + std::to_string(now - base));
		Check("kept before", report.kept[0].before[0] == (int32_t)(std::max_element(plain[end].begin(), plain[end].end()) - plain[end].begin()));
		Check("kept after", report.kept[0].after[0] == (int32_t)(std::max_element(whole[end].begin(), whole[end].end()) - whole[end].begin()));
		Pulse::DemiurgeText text;
		Check("opens", Pulse::OpenText(engine, tokens, {}, text, error), error);
		for (int i = 0; i < 40; i++)
		{
			Pulse::Group drawn;
			Pulse::DrawPieces(text, key, {}, random, drawn);
			Check("not drawn", std::none_of(drawn.begin(), drawn.end(), [](const Pulse::Piece& piece) { return piece == Pulse::Shared(0) || piece == Pulse::Shared(2); }));
		}
		Pulse::EjectCircuit(live, circuit.name);
	}

	// Held still: the same matrices in 32 bits with nothing changed, as with a strength that is lost in the rounding. In the fast mode
	// of a model in 8 bits that alone gives other numbers, and they are not of the circuit.
	{
		Pulse::Circuit circuit = circuits[1], weak = circuits[1];
		Pulse::ScaleAlways(circuit, { Pulse::Shared(0) }, 0);
		for (Pulse::Distortion& d : weak.distortions)
			d.strength = 1e-30f;
#ifdef DQ_FAST_MATVEC
		for (bool fast : { false, true })
#else
		for (bool fast : { false })
#endif
		{
#ifdef DQ_FAST_MATVEC
			g_fastMatVec = fast;
#endif
			Logits before = RunText(model, storage, tokens, nullptr);
			Check("weak in", Pulse::InjectCircuit(live, weak, error), error);
			Logits wanted = RunText(model, storage, tokens, &live.sockets);
			Pulse::EjectCircuit(live, weak.name);
			Check("still in", Pulse::InjectStill(live, circuit, error), error);
			Check("still", RunText(model, storage, tokens, &live.sockets) == wanted && !live.changed.empty());
			Pulse::EjectCircuit(live, circuit.name);
			Check("still out", live.still.empty() && RunText(model, storage, tokens, nullptr) == before);
			printf("32 bits alone, fast %d: %s\n", fast, wanted == before ? "the same numbers" : "other numbers");
		}
#ifdef DQ_FAST_MATVEC
		g_fastMatVec = false;
#endif
	}

	// What is not of this model does not go in, and nothing changes.
	{
		uint32_t linear = 0;
		while (!model.layers[linear].linear)
			linear++;
		uint64_t cols = model.layers[linear].ssmOut.cols;
		std::vector<float> up(c.hidden, 0.1f), read((size_t)cols, 0.1f), longer(c.hidden + 1, 0.1f), shorter((size_t)cols - 1, 0.1f);
		auto refused = [&](const char* name, const std::function<void(Pulse::Circuit&)>& change)
		{
			Pulse::Circuit circuit = Pulse::MakeCircuit("Wrong");
			change(circuit);
			Check(name, !Pulse::InjectCircuit(live, circuit, error) && !error.empty() && live.circuits.empty());
		};
		refused("layer", [&](Pulse::Circuit& x) { Pulse::Remove(x, c.layers, up); });
		refused("hidden", [&](Pulse::Circuit& x) { Pulse::Remove(x, 0, longer); });
		refused("columns", [&](Pulse::Circuit& x) { Pulse::Add(x, linear, Pulse::MATRIX_MEMORY, 1, up, shorter); });
		refused("matrix", [&](Pulse::Circuit& x) { Pulse::Add(x, linear, Pulse::MATRIX_ATTENTION, 1, up, read); });
		refused("piece", [&](Pulse::Circuit& x) { Pulse::ScaleAlways(x, { Pulse::Head(0, 1000) }, 0); });
		Check("still plain", isPlain());
	}
	printf("%d of %d passed, %d of 12 moved the answers\n", g_checks - g_failures, g_checks, moved);
	CloseModel(model);
	return g_failures != 0;
}
