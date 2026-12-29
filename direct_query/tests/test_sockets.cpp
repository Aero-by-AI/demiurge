// The map of the pieces and the sockets of the heads, on a tiny model. Bit by bit, no tolerance.
//
// test_sockets MODEL TOKENS.txt float32|decode SCRATCH_FOLDER

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>

#include "Compare.h"
#include "../src/PieceMap.h"
#include "../src/Branches.h"
#include "../src/PlugList.h"
#include "../src/Predict.h"
#include "../src/Together.h"

struct Outcome
{
	std::vector<std::vector<float>> logits, wide; // [tokens]
	RunState end;
};

using Readings = std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::vector<float>>; // Layer, head, position.

static int g_failures = 0;
static bool g_noStream = false;

static void Report(const char* name, bool good, const std::string& more)
{
	g_failures += !good;
	printf("%s\t%s\t%s\n", good ? "ok" : "FAIL", name, more.c_str());
}

static std::string Tell(uint64_t value) { return std::to_string(value); }

static Outcome RunSlow(const Model& model, Storage storage, const std::vector<int32_t>& tokens, const Sockets* sockets)
{
	Outcome out;
	std::string error;
	StartRun(out.end, model, storage, 400);
	out.end.sockets = sockets;
	out.logits.resize(tokens.size());
	out.wide.resize(tokens.size());
	for (size_t t = 0; t < tokens.size(); t++)
		if (!StepToken(out.end, tokens[t], &out.logits[t], &out.wide[t], error))
			printf("step: %s\n", error.c_str()), exit(2);
	return out;
}

// In blocks of many sizes, some with wrong tokens at the end that are taken back.
static Outcome RunFast(const Model& model, Storage storage, const std::vector<int32_t>& tokens, const Sockets* sockets, bool junkToo = true)
{
	Outcome out;
	std::string error;
	std::mt19937 random(11);
	StartRun(out.end, model, storage, 400);
	out.end.sockets = sockets;
	BlockWork work;
	BlockUndo undo;
	ExpertStream stream;
	work.stream = &stream;
	g_streamFrom = g_noStream ? UINT32_MAX : 5;
	const uint32_t SIZES[] = { 1, 2, 5, 3, 8, 1, 4, 13, 7 };
	uint32_t vocab = model.config.vocab, wide = GetWideDim(model.config), blocks = 0;
	for (size_t at = 0; at < tokens.size(); blocks++)
	{
		uint32_t size = std::min<uint32_t>(SIZES[blocks % 9], (uint32_t)(tokens.size() - at)), junk = junkToo && blocks % 3 == 1 ? 1 + random() % 4 : 0;
		std::vector<int32_t> block(tokens.begin() + at, tokens.begin() + at + size);
		for (uint32_t i = 0; i < junk; i++)
			block.push_back((int32_t)(random() % vocab));
		std::vector<float> logits, states;
		if (!RunBlock(out.end, work, block.data(), (uint32_t)block.size(), 0, &logits, &states, junk ? &undo : nullptr, error))
			printf("block: %s\n", error.c_str()), exit(2);
		if (junk)
			KeepTokens(out.end, undo, size);
		for (uint32_t i = 0; i < size; i++)
		{
			out.logits.emplace_back(logits.begin() + (size_t)i * vocab, logits.begin() + (size_t)(i + 1) * vocab);
			out.wide.emplace_back(states.begin() + (size_t)i * wide, states.begin() + (size_t)(i + 1) * wide);
		}
		at += size;
	}
	CloseStream(stream);
	return out;
}

static CompareCount CompareOutcomes(const Outcome& a, const Outcome& b, size_t first = 0, size_t end = SIZE_MAX)
{
	CompareCount count;
	for (size_t t = first; t < std::min(end, a.logits.size()); t++)
	{
		CompareFloats(count, "token " + Tell(t) + " logits", a.logits[t].data(), a.logits[t].size(), b.logits[t].data(), b.logits[t].size());
		CompareFloats(count, "token " + Tell(t) + " wide", a.wide[t].data(), a.wide[t].size(), b.wide[t].data(), b.wide[t].size());
	}
	return count;
}

static CompareCount CompareEnds(const RunState& a, const RunState& b)
{
	CompareCount count;
	for (size_t i = 0; i < a.linear.size(); i++)
	{
		std::string p = "layer " + Tell(i);
		CompareFloats(count, p + " memory", a.linear[i].memory.data(), a.linear[i].memory.size(), b.linear[i].memory.data(), b.linear[i].memory.size());
		CompareFloats(count, p + " conv", a.linear[i].conv.data(), a.linear[i].conv.size(), b.linear[i].conv.data(), b.linear[i].conv.size());
		CompareFloats(count, p + " keys", a.attention[i].keys.data(), a.attention[i].keys.size(), b.attention[i].keys.data(), b.attention[i].keys.size());
		CompareFloats(count, p + " values", a.attention[i].values.data(), a.attention[i].values.size(), b.attention[i].values.data(), b.attention[i].values.size());
	}
	return count;
}

static Sockets ReadAll(const ModelConfig& c, Readings& readings, int only = -1, AddressKind kind = ADDRESS_HEAD)
{
	Sockets sockets;
	for (uint32_t l = 0; l < c.layers; l++)
		for (uint32_t h = 0; h < CountPieces(c, kind, l) && (only < 0 || only == (int)l); h++)
		{
			Plug plug;
			plug.kind = kind;
			plug.layer = l;
			plug.index = h;
			sockets.plugs.push_back(plug);
		}
	sockets.read = [&readings](const Plug& plug, uint32_t p, const float* x, uint32_t dim) { readings[{ plug.layer, plug.index, p }].assign(x, x + dim); };
	return sockets;
}

static bool SameBits(const std::vector<float>& a, const std::vector<float>& b)
{
	return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// The heads whose result differs somewhere.
static std::set<uint32_t> FindChanged(const Readings& a, const Readings& b)
{
	std::set<uint32_t> heads;
	for (const auto& [key, value] : a)
		if (!SameBits(value, b.at(key)))
			heads.insert(std::get<1>(key));
	return heads;
}

static uint8_t* GetFileBytes(Model& model, const PiecePart& part, const ByteRun& run)
{
	return const_cast<uint8_t*>(model.file.shards[part.view.shard].data) + run.offset;
}

static std::vector<uint8_t> CopyBytes(Model& model, const PiecePart& part)
{
	std::vector<uint8_t> bytes;
	for (const ByteRun& run : ListBytes(part))
		bytes.insert(bytes.end(), GetFileBytes(model, part, run), GetFileBytes(model, part, run) + run.length);
	return bytes;
}

static void PutBytes(Model& model, const PiecePart& part, const std::vector<uint8_t>& bytes)
{
	size_t at = 0;
	for (const ByteRun& run : ListBytes(part))
	{
		std::copy_n(bytes.begin() + at, run.length, GetFileBytes(model, part, run));
		at += run.length;
	}
}

enum Change { CHANGE_VALUE, CHANGE_ZERO, CHANGE_SIGN };

// Goes by the bytes the map lists, whatever they are; the scales of whole Q8_0 blocks stay.
static void ChangeBytes(Model& model, const PiecePart& part, Change change)
{
	const WeightView& w = part.view;
	for (const ByteRun& run : ListBytes(part))
	{
		uint8_t* p = GetFileBytes(model, part, run);
		if (w.type == TYPE_Q8_0)
		{
			for (uint64_t i = 0; i < run.length; i++)
			{
				uint64_t inBlock = (run.offset + i - w.fileOffset) % w.rowBytes % 34;
				if (inBlock >= 2)
					p[i] = change == CHANGE_ZERO ? 0 : change == CHANGE_SIGN ? (uint8_t)-(int8_t)p[i] : p[i] ^ 0x15;
			}
			continue;
		}
		size_t size = w.type == TYPE_F32 ? 4 : 2;
		for (uint64_t i = 0; i + size <= run.length; i += size)
		{
			if (change == CHANGE_ZERO)
				std::fill_n(p + i, size, 0);
			else if (change == CHANGE_SIGN)
				p[i + size - 1] ^= 0x80;
			else
				p[i + size - 2] ^= size == 4 ? 0x20 : 0x30; // Inside the fraction: the size of the number stays.
		}
	}
}

static void TestIdle(const Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	Outcome plain = RunFast(model, storage, tokens, nullptr);
	Sockets empty;
	CompareCount a = CompareOutcomes(plain, RunFast(model, storage, tokens, &empty));
	Report("no plug", a.different == 0, Tell(a.compared) + " values, different " + Tell(a.different));

	Readings fast, slow, probed;
	Sockets readers = ReadAll(model.config, fast), slowReaders = ReadAll(model.config, slow), same = readers;
	same.read = nullptr;
	for (Plug& plug : same.plugs)
		plug.action = PLUG_SCALE;
	CompareCount b = CompareOutcomes(plain, RunFast(model, storage, tokens, &readers)), one = CompareOutcomes(plain, RunFast(model, storage, tokens, &same));
	Report("every head read", b.different == 0, Tell(readers.plugs.size()) + " heads, different " + Tell(b.different));
	Report("every head at strength 1", one.different == 0, "different " + Tell(one.different));

	// The same numbers, taken by the older probe of the one-by-one engine.
	RunSlow(model, storage, tokens, &slowReaders);
	RunState run;
	MemoryProbe probe;
	std::string error;
	StartRun(run, model, storage, 400);
	probe.layers.resize(model.config.layers);
	run.probe = &probe;
	for (uint32_t t = 0; t < tokens.size(); t++)
	{
		StepToken(run, tokens[t], nullptr, nullptr, error);
		for (uint32_t l = 0; l < model.config.layers; l++)
			for (uint32_t h = 0, dim = GetHeadDim(model.config, l); h < CountPieces(model.config, ADDRESS_HEAD, l); h++)
				probed[{ l, h, t }].assign(probe.layers[l].output.begin() + (size_t)h * dim, probe.layers[l].output.begin() + (size_t)(h + 1) * dim);
	}
	uint64_t wrong = 0;
	for (const auto& [key, value] : probed)
		wrong += !fast.count(key) || !slow.count(key) || !SameBits(value, fast[key]) || !SameBits(value, slow[key]);
	Report("what is read", wrong == 0 && slow.size() == probed.size(), Tell(probed.size()) + " results, wrong " + Tell(wrong));
}

static Sockets DrawPlugs(const ModelConfig& c, std::mt19937& random, uint32_t from, uint32_t length)
{
	Sockets sockets;
	const float SCALES[] = { 0, -1, 2.5f, 0.3f };
	const AddressKind KINDS[] = { ADDRESS_HEAD, ADDRESS_EXPERT, ADDRESS_EXPERT, ADDRESS_HEAD, ADDRESS_SHARED, ADDRESS_HEAD, ADDRESS_EXPERT, ADDRESS_SHARED };
	for (int i = 0; i < 8; i++)
	{
		Plug plug;
		plug.kind = KINDS[i];
		plug.layer = random() % c.layers;
		plug.index = random() % CountPieces(c, plug.kind, plug.layer);
		plug.action = i % 3 == 2 ? PLUG_REPLACE : PLUG_SCALE;
		plug.scale = SCALES[random() % 4];
		plug.from = i == 0 ? from : from + random() % (length - from);
		if (i % 2)
			plug.to = plug.from + 1 + random() % 10;
		if (plug.action == PLUG_REPLACE)
			for (uint32_t d = 0; d < GetPlugDim(c, plug); d++)
				plug.value.push_back((float)(int)(random() % 200 - 100) / 64.0f);
		sockets.plugs.push_back(plug);
	}
	return sockets;
}

static void TestChanged(const Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	Outcome plain = RunSlow(model, storage, tokens, nullptr);
	std::mt19937 random(23);
	uint64_t outputs = 0, ends = 0, early = 0, idle = 0, compared = 0, flags = 0;
	std::string first;
	const int SETS = 8;
	for (int i = 0; i < SETS; i++)
	{
		uint32_t from = 3 + random() % 9;
		Sockets sockets = DrawPlugs(model.config, random, from, (uint32_t)tokens.size());
		Outcome slow = RunSlow(model, storage, tokens, &sockets), fast = RunFast(model, storage, tokens, &sockets);
		CompareCount a = CompareOutcomes(slow, fast), b = CompareEnds(slow.end, fast.end);
		outputs += a.different;
		ends += b.different;
		compared += a.compared + b.compared;
		first += first.empty() ? a.first + b.first : "";
		early += CompareOutcomes(plain, fast, 0, from).different;
		idle += CompareOutcomes(plain, fast, from).different == 0;
		flags += !slow.end.touched || !fast.end.touched || plain.end.touched;
	}
	Report("changed, blocks x one by one", outputs + ends + flags == 0, Tell(SETS) + " sets of 8 plugs, " + Tell(compared) + " values, different outputs " + Tell(outputs) + ", state " + Tell(ends) + " " + first);
	Report("nothing before the first word", early == 0, "different " + Tell(early));
	Report("the plugs do act", idle == 0, "sets with no effect " + Tell(idle));

	// The value of a head put back in its own place, and a run that goes on after the plug left and the state started again.
	Readings readings;
	Sockets reader = ReadAll(model.config, readings), back;
	RunFast(model, storage, tokens, &reader);
	for (const auto& [key, value] : readings)
	{
		Plug plug;
		std::tie(plug.layer, plug.index, plug.from) = key;
		plug.to = plug.from + 1;
		plug.action = PLUG_REPLACE;
		plug.value = value;
		back.plugs.push_back(plug);
	}
	CompareCount again = CompareOutcomes(plain, RunFast(model, storage, tokens, &back));
	Report("own value put back", again.different == 0, Tell(back.plugs.size()) + " values of heads, different " + Tell(again.different));
	Sockets moved = DrawPlugs(model.config, random, 0, (uint32_t)tokens.size());
	Outcome used = RunSlow(model, storage, tokens, &moved);
	ResetState(used.end);
	moved.plugs.clear();
	std::string error;
	CompareCount fresh;
	for (size_t t = 0; t < tokens.size(); t++)
	{
		std::vector<float> logits;
		StepToken(used.end, tokens[t], &logits, nullptr, error);
		CompareFloats(fresh, "token", plain.logits[t].data(), logits.size(), logits.data(), logits.size());
	}
	Report("unplugged and started again", fresh.different == 0 && !used.end.touched, "different " + Tell(fresh.different));
}

// Turning a head off in its socket against taking its columns out of the weights, at the bytes the map gives.
static void TestSurgery(Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	uint64_t different = 0, heads = 0, skipped = 0, idle = 0;
	std::string first, error;
	Outcome plain = RunFast(model, storage, tokens, nullptr);
	for (uint32_t l = 0; l < model.config.layers; l++)
		for (uint32_t h = 0; h < CountPieces(model.config, ADDRESS_HEAD, l); h++)
		{
			std::vector<PiecePart> parts;
			ListParts(model, { ADDRESS_HEAD, l, h }, parts, error);
			const PiecePart& output = parts.back();
			// Two heads in one Q8_0 block: rounding the input together, one off changes the other a little. True of the engine too.
			if (storage == STORAGE_DECODE && HasSplitBlocks(output))
			{
				skipped++;
				continue;
			}
			std::vector<uint8_t> before = CopyBytes(model, output);
			for (Change change : { CHANGE_ZERO, CHANGE_SIGN })
			{
				Sockets sockets;
				Plug plug;
				plug.layer = l;
				plug.index = h;
				plug.action = PLUG_SCALE;
				plug.scale = change == CHANGE_ZERO ? 0.0f : -1.0f;
				sockets.plugs.push_back(plug);
				Outcome plugged = RunFast(model, storage, tokens, &sockets);
				ChangeBytes(model, output, change);
				CompareCount count = CompareOutcomes(RunFast(model, storage, tokens, nullptr), plugged);
				PutBytes(model, output, before);
				different += count.different;
				first += first.empty() ? count.first : "";
				idle += CompareOutcomes(plain, plugged).different == 0;
			}
			heads++;
		}
	Report("socket x the weights of the head", different == 0 && idle == 0 && heads + skipped > 0, Tell(heads) + " heads off and reversed, " + Tell(skipped) + " skipped (shared block), different " + Tell(different) + ", no effect " + Tell(idle) + " " + first);
}

// Heads (layer, head) that keep nothing from one word to the next: what is left is under the rounding of a float.
static std::set<std::pair<uint32_t, uint32_t>> FindForgetful(const Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	std::set<std::pair<uint32_t, uint32_t>> heads;
	std::map<std::pair<uint32_t, uint32_t>, float> most;
	RunState run;
	MemoryProbe probe;
	std::string error;
	StartRun(run, model, storage, 400);
	probe.layers.resize(model.config.layers);
	run.probe = &probe;
	for (int32_t token : tokens)
	{
		StepToken(run, token, nullptr, nullptr, error);
		for (uint32_t l = 0; l < model.config.layers; l++)
			for (uint32_t h = 0; h < probe.layers[l].decay.size(); h++)
				most[{ l, h }] = std::max(most[{ l, h }], probe.layers[l].decay[h]);
	}
	for (const auto& [head, decay] : most)
		if (decay < 1e-8f)
			heads.insert(head);
	return heads;
}

// The same for the experts: off and reversed in the socket against the bytes of their last matrix. And their
// own values, read and put back.
static void TestExperts(Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	const ModelConfig& c = model.config;
	uint64_t different = 0, tried = 0, idle = 0, put = 0, values = 0;
	std::string error;
	Outcome plain = RunFast(model, storage, tokens, nullptr);
	for (AddressKind kind : { ADDRESS_EXPERT, ADDRESS_SHARED })
	{
		Readings readings, slow;
		Sockets reader = ReadAll(c, readings, -1, kind), slowReader = ReadAll(c, slow, -1, kind), back;
		different += CompareOutcomes(plain, RunFast(model, storage, tokens, &reader, false)).different;
		RunSlow(model, storage, tokens, &slowReader);
		put += readings.size() != slow.size() || !FindChanged(readings, slow).empty();
		for (const auto& [key, value] : readings)
		{
			Plug plug;
			plug.kind = kind;
			std::tie(plug.layer, plug.index, plug.from) = key;
			plug.to = plug.from + 1;
			plug.action = PLUG_REPLACE;
			plug.value = value;
			back.plugs.push_back(plug);
		}
		values += readings.size();
		put += CompareOutcomes(plain, RunFast(model, storage, tokens, &back)).different;
		for (uint32_t l = 0; l < c.layers; l++)
			for (uint32_t e = 0; e < CountPieces(c, kind, l); e++)
			{
				std::vector<PiecePart> parts;
				ListParts(model, { kind, l, e }, parts, error);
				auto down = std::find_if(parts.begin(), parts.end(), [](const PiecePart& part) { return std::string(part.role) == "down"; });
				std::vector<uint8_t> before = CopyBytes(model, *down);
				bool chosen = std::any_of(readings.begin(), readings.end(), [&](const auto& one) { return std::get<0>(one.first) == l && std::get<1>(one.first) == e; });
				for (Change change : { CHANGE_ZERO, CHANGE_SIGN })
				{
					Sockets sockets;
					Plug plug;
					plug.kind = kind;
					plug.layer = l;
					plug.index = e;
					plug.action = PLUG_SCALE;
					plug.scale = change == CHANGE_ZERO ? 0.0f : -1.0f;
					sockets.plugs.push_back(plug);
					Outcome plugged = RunFast(model, storage, tokens, &sockets);
					ChangeBytes(model, *down, change);
					g_noStream = true; // The stream reads the disk, where nothing changed.
					different += CompareOutcomes(RunFast(model, storage, tokens, nullptr), plugged).different;
					g_noStream = false;
					PutBytes(model, *down, before);
					idle += chosen != (CompareOutcomes(plain, plugged).different != 0);
					tried++;
				}
			}
	}
	Report("socket x the weights of the expert", different + idle == 0, Tell(tried) + " experts off or reversed, different " + Tell(different) + ", effect where not chosen or none where chosen " + Tell(idle));
	Report("experts' own values put back", put == 0, Tell(values) + " values, wrong " + Tell(put));
}

// The record a block leaves, bit by bit the one of StepToken, untouched and plugged; and the experts in memory of our own.
static void TestRecord(const Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	std::mt19937 random(31);
	Sockets plugs = DrawPlugs(model.config, random, 4, (uint32_t)tokens.size());
	uint64_t wrong = 0, marks = 0;
	std::string error, first;
	for (const Sockets* sockets : { (const Sockets*)nullptr, (const Sockets*)&plugs })
	{
		std::vector<StepTrace> slow(tokens.size()), fast(tokens.size());
		std::vector<MemoryProbe> slowProbe(tokens.size()), fastProbe(tokens.size());
		RunState a, b;
		StartRun(a, model, storage, 400);
		StartRun(b, model, storage, 400);
		a.sockets = b.sockets = sockets;
		BlockWork work;
		BlockRecord record;
		for (size_t t = 0; t < tokens.size(); t++)
		{
			slowProbe[t].layers.resize(model.config.layers);
			fastProbe[t].layers.resize(model.config.layers);
			a.trace = &slow[t];
			a.probe = &slowProbe[t];
			StepToken(a, tokens[t], nullptr, nullptr, error);
			record.steps.push_back(&fast[t]);
			record.probes.push_back(&fastProbe[t]);
		}
		work.record = &record;
		if (!RunBlock(b, work, tokens.data(), (uint32_t)tokens.size(), (uint32_t)tokens.size(), nullptr, nullptr, nullptr, error))
			printf("block: %s\n", error.c_str()), exit(2);
		for (size_t t = 0; t < tokens.size(); t++)
		{
			marks += slow[t].marks.size();
			for (const StepTrace::Mark& mark : slow[t].marks)
			{
				auto same = std::find_if(fast[t].marks.begin(), fast[t].marks.end(), [&](const StepTrace::Mark& m) { return !strcmp(m.name, mark.name) && m.layer == mark.layer && &m - fast[t].marks.data() == &mark - slow[t].marks.data(); });
				bool good = same != fast[t].marks.end() && same->count == mark.count && !memcmp(slow[t].values.data() + mark.start, fast[t].values.data() + same->start, mark.count * 4);
				wrong += !good;
				if (!good && first.empty())
					first = std::string("first: ") + mark.name + " " + Tell(mark.layer);
			}
			for (uint32_t l = 0; l < model.config.layers; l++)
			{
				const MemoryProbe::Layer &x = slowProbe[t].layers[l], &y = fastProbe[t].layers[l];
				wrong += !(SameBits(x.decay, y.decay) && SameBits(x.rate, y.rate) && SameBits(x.queries, y.queries) && SameBits(x.keys, y.keys) && SameBits(x.values, y.values) && SameBits(x.read, y.read) && SameBits(x.output, y.output) && SameBits(x.weights, y.weights) && x.visible == y.visible);
			}
		}
	}
	Report("record of a block x one by one", wrong == 0 && marks > 0, Tell(marks) + " marks, wrong " + Tell(wrong) + " " + first);
	Outcome plain = RunFast(model, storage, tokens, nullptr), plugged = RunFast(model, storage, tokens, &plugs);
	ExpertCache& cache = GetExpertCache();
	cache.guesses = 4;
	cache.learn = 0.2f;
	bool open = OpenExpertCache(model, 64ull << 20, 3);
	g_noStream = true;
	uint64_t different = open ? CompareOutcomes(plain, RunFast(model, storage, tokens, nullptr)).different + CompareOutcomes(plugged, RunFast(model, storage, tokens, &plugs)).different : 0;
	g_noStream = false;
	cache.entries.clear(); // Off again: the tests that follow go without it.
	Report("experts in our own memory", open && different == 0 && cache.hits + cache.misses > 0, Tell(cache.hits) + " at hand, " + Tell(cache.misses) + " read, " + Tell(cache.early) + " guessed, different " + Tell(different));
}

static void TestText(const Model& model)
{
	const ModelConfig& c = model.config;
	std::vector<Plug> plugs;
	std::string error, again;
	std::istringstream good("# comment\nhead 0 1 0\nexpert 1 2 -1.5 7  # one\n\nshared 2 0.25 3 9\n");
	bool ok = ReadPlugs(c, good, plugs, error) && plugs.size() == 3 && plugs[2].kind == ADDRESS_SHARED && plugs[2].to == 9 && plugs[1].from == 7;
	for (const Plug& plug : plugs)
		again += WritePlug(plug) + "|";
	ok = ok && again == "head 0 1 0|expert 1 2 -1.5 7|shared 2 0.25 3 9|";
	for (const char* bad : { "head 0 1", "heads 0 1 0", "expert 0 9999 0", "head 0 1 0 3 4 5", "head 0 1 0 x", "head a 1 0", "shared 99999 1", "expert 0 1 nan" })
	{
		Plug plug;
		if (ParsePlug(c, bad, plug, error))
			ok = false, again += std::string(" took ") + bad;
	}
	Report("plugs as text", ok, again);
}

// Changes the bytes of each part and looks at who moves: the heads the map names, and no other.
static void TestMap(Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	const ModelConfig& c = model.config;
	uint64_t tried = 0, wrong = 0, silent = 0;
	std::string first, error;
	auto forgetful = FindForgetful(model, storage, tokens);
	for (uint32_t l = 0; l < c.layers; l++)
	{
		Readings before;
		Sockets sockets = ReadAll(c, before, (int)l);
		Outcome plain = RunFast(model, storage, tokens, &sockets, false);
		for (uint32_t h = 0; h < CountPieces(c, ADDRESS_HEAD, l); h++)
		{
			std::vector<PiecePart> parts;
			ListParts(model, { ADDRESS_HEAD, l, h }, parts, error);
			for (const PiecePart& part : parts)
			{
				Readings after;
				Sockets again = ReadAll(c, after, (int)l);
				std::vector<uint8_t> bytes = CopyBytes(model, part);
				ChangeBytes(model, part, CHANGE_VALUE);
				Outcome moved = RunFast(model, storage, tokens, &again, false);
				PutBytes(model, part, bytes);
				std::set<uint32_t> changed = FindChanged(before, after), named(part.users.begin(), part.users.end());
				std::string role = part.role;
				bool index = role.rfind("index", 0) == 0, good = changed == named;
				// It forgets everything already: a little more or less may be under the rounding. No other head may move.
				if (role.rfind("forget", 0) == 0 && forgetful.count({ l, h }))
					good = std::includes(named.begin(), named.end(), changed.begin(), changed.end());
				if (role == "output") // Its columns come after the socket: no head moves, the answer does.
					good = changed.empty() && CompareOutcomes(plain, moved).different > 0;
				if (index) // It only acts when the text is longer than what the attention reads.
				{
					good = std::includes(named.begin(), named.end(), changed.begin(), changed.end());
					silent += changed.empty();
				}
				tried++;
				wrong += !good;
				if (!good && first.empty())
					first = "first: " + Tell(l) + "." + Tell(h) + " " + role + ", moved " + Tell(changed.size()) + " of " + Tell(named.size()) + " named";
			}
		}
	}
	Report("the map names who moves", wrong == 0, Tell(tried) + " parts changed, wrong " + Tell(wrong) + ", index parts with no effect " + Tell(silent) + ", heads that keep nothing " + Tell(forgetful.size()) + " " + first);
}

// Every byte of the tensors of the pieces belongs to as many pieces as the map says.
static void TestCover(const Model& model)
{
	const ModelConfig& c = model.config;
	std::map<std::pair<uint32_t, uint64_t>, std::pair<uint32_t, uint32_t>> owners; // Shard and byte: times listed, users.
	std::set<std::string> names;
	uint64_t wrong = 0, missing = 0, scales = 0;
	std::string error;
	for (uint32_t l = 0; l < c.layers; l++)
		for (AddressKind kind : { ADDRESS_HEAD, ADDRESS_EXPERT, ADDRESS_SHARED })
			for (uint32_t i = 0; i < CountPieces(c, kind, l); i++)
			{
				std::vector<PiecePart> parts;
				wrong += !ListParts(model, { kind, l, i }, parts, error);
				for (const PiecePart& part : parts)
				{
					names.insert(part.view.tensor);
					for (const ByteRun& run : ListBytes(part))
						for (uint64_t b = 0; b < run.length; b++)
						{
							auto& owner = owners[{ part.view.shard, run.offset + b }];
							owner.first++;
							wrong += owner.second && owner.second != part.users.size();
							owner.second = (uint32_t)part.users.size();
						}
				}
			}
	for (const auto& [place, owner] : owners)
		wrong += owner.first != owner.second;
	for (const std::string& name : names)
	{
		const GgufTensor* tensor = FindTensor(model.file, name);
		for (uint64_t b = 0; b < tensor->bytes; b++)
			if (!owners.count({ tensor->shard, tensor->fileOffset + b }))
			{
				bool scale = tensor->type == TYPE_Q8_0 && b % GetRowBytes(TYPE_Q8_0, tensor->dims[0]) % 34 < 2;
				scale ? scales++ : missing++;
			}
	}
	Report("every byte has its owners", wrong + missing == 0, Tell(names.size()) + " tensors, " + Tell(owners.size()) + " bytes, wrong " + Tell(wrong) + ", without owner " + Tell(missing) + ", scales of split blocks " + Tell(scales));
	std::vector<PiecePart> parts;
	Report("a piece that does not exist", !ListParts(model, { ADDRESS_HEAD, c.layers, 0 }, parts, error) && !ListParts(model, { ADDRESS_EXPERT, 0, c.experts }, parts, error), "refused");
}

// What the map says a head remembers: emptied, only its readers move at the next word.
static void TestState(const Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	const ModelConfig& c = model.config;
	uint64_t wrong = 0, tried = 0;
	std::string error;
	auto forgetful = FindForgetful(model, storage, tokens);
	std::vector<int32_t> known(tokens.begin(), tokens.end() - 1);
	Outcome begin = RunFast(model, storage, known, nullptr);
	for (uint32_t l = 0; l < c.layers; l++)
		for (uint32_t h = 0; h < CountPieces(c, ADDRESS_HEAD, l); h++)
		{
			Readings before, after;
			Sockets a = ReadAll(c, before, (int)l), b = ReadAll(c, after, (int)l);
			RunState plain = begin.end, emptied = begin.end;
			plain.sockets = &a;
			emptied.sockets = &b;
			HeadState place = GetHeadState(emptied, l, h);
			for (uint32_t i = 0; place.memory && i < place.dim * place.dim; i++)
				place.memory[i] = 0;
			for (uint32_t w = 0; place.values && w < place.words; w++)
				std::fill_n(place.values + w * place.stride, place.dim, 0.0f);
			StepToken(plain, tokens.back(), nullptr, nullptr, error);
			StepToken(emptied, tokens.back(), nullptr, nullptr, error);
			std::vector<PiecePart> parts;
			ListParts(model, { ADDRESS_HEAD, l, h }, parts, error);
			std::set<uint32_t> named = { h };
			for (const PiecePart& part : parts)
				if (!IsLinearLayer(c, l) && std::string(part.role) == "value")
					named = std::set<uint32_t>(part.users.begin(), part.users.end());
			if (forgetful.count({ l, h }))
				named.clear();
			wrong += FindChanged(before, after) != named;
			tried++;
		}
	Report("the memory of each head", wrong == 0, Tell(tried) + " emptied, wrong " + Tell(wrong));
}

static void TestPredict(const Model& model, Storage storage, const std::vector<int32_t>& tokens, const std::string& folder)
{
	std::string error;
	std::mt19937 random(5);
	std::vector<int32_t> prompt;
	while (prompt.size() < 90) // Long enough to be kept.
		prompt.push_back(tokens[prompt.size() % tokens.size()]);
	Sockets sockets = DrawPlugs(model.config, random, 40, 90);
	auto predict = [&](const Sockets* plugged, ReadingStore* store, bool guess, PredictResult& result)
	{
		RunState run;
		StartRun(run, model, storage, 400);
		run.sockets = plugged;
		Guesser guesser;
		auto propose = [&](int32_t& token, float& chance) { token = (int32_t)(random() % model.config.vocab); chance = 0.9f; };
		guesser.start = [&](const int32_t*, const float*, uint32_t, int32_t& token, float& chance) { propose(token, chance); };
		guesser.follow = [&](int32_t, int32_t& token, float& chance) { propose(token, chance); };
		PredictOptions options;
		options.generate = 24;
		options.most = 4;
		options.check = options.ask = 0.1;
		options.readings = store;
		if (!RunPredict(run, prompt, options, guess ? &guesser : nullptr, result, error))
			printf("predict: %s\n", error.c_str()), exit(2);
	};
	PredictResult plain, plugged, guessed, kept, reread, clean;
	predict(nullptr, nullptr, false, plain);
	predict(&sockets, nullptr, false, plugged);
	predict(&sockets, nullptr, true, guessed);
	Report("answer with guesses", plugged.marks == guessed.marks && plugged.marks != plain.marks, Tell(plugged.tokens.size()) + " tokens");

	std::filesystem::remove_all(folder);
	std::filesystem::create_directories(folder);
	ReadingStore store;
	store.folder = folder;
	store.key = 77;
	auto countFiles = [&] { return (size_t)std::distance(std::filesystem::directory_iterator(folder), std::filesystem::directory_iterator()); };
	predict(&sockets, &store, false, kept);
	size_t made = countFiles();
	predict(nullptr, &store, false, clean);
	size_t after = countFiles();
	store.reused = 0;
	predict(&sockets, &store, false, reread);
	uint32_t wrongReuse = store.reused;
	predict(nullptr, &store, false, clean);
	Report("kept readings stay clean", made == 0 && after > 0 && countFiles() == after && wrongReuse == 0 && store.reused > 0 && kept.marks == plugged.marks && reread.marks == plugged.marks && clean.marks == plain.marks,
		"files made plugged " + Tell(made) + ", untouched " + Tell(after) + ", tokens reused untouched " + Tell(store.reused));
	std::filesystem::remove_all(folder);
}

static void TestRefused(const Model& model, Storage storage, const std::vector<int32_t>& tokens)
{
	const ModelConfig& c = model.config;
	std::string error;
	Plug good, layer, head, value, number;
	layer.layer = c.layers;
	head.index = CountPieces(c, ADDRESS_HEAD, 0);
	value.action = PLUG_REPLACE;
	value.value.resize(GetHeadDim(c, 0) + 1);
	number.scale = NAN;
	Report("bad plugs", CheckPlug(c, good, error) && !CheckPlug(c, layer, error) && !CheckPlug(c, head, error) && !CheckPlug(c, value, error) && !CheckPlug(c, number, error), "refused");
	Sockets sockets;
	sockets.plugs.push_back(good);
	RunState run;
	StartRun(run, model, storage, 100);
	run.sockets = &sockets;
	std::vector<Branch> branches(1);
	branches[0].run = &run;
	branches[0].tokens = tokens.data();
	branches[0].count = 1;
	BlockWork work;
	std::vector<float> logits;
	Report("branches", !RunBranches(branches, work, logits, error), error);
}

int main(int argc, char** argv)
{
	if (argc < 5)
		return 2;
	std::vector<int32_t> tokens;
	std::ifstream list(argv[2]);
	for (int32_t token; list >> token && tokens.size() < 48;)
		tokens.push_back(token);
	Storage storage = std::string(argv[3]) == "decode" ? STORAGE_DECODE : STORAGE_FLOAT32;
	std::string error;
	Model model;
	if (!OpenModel(argv[1], true, model, error, true)) // Writable: the changes stay in memory, never in the file.
		return printf("open: %s\n", error.c_str()), 2;
	g_fastMatVec = false;
	std::vector<int32_t> few(tokens.begin(), tokens.begin() + std::min<size_t>(tokens.size(), 14));
	TestIdle(model, storage, tokens);
	TestChanged(model, storage, tokens);
	TestSurgery(model, storage, few);
	TestExperts(model, storage, few);
	TestMap(model, storage, few);
	TestCover(model);
	TestState(model, storage, few);
	TestPredict(model, storage, tokens, argv[4]);
	TestRefused(model, storage, tokens);
	TestText(model);
	TestRecord(model, storage, few);
	return g_failures ? 1 : 0;
}
