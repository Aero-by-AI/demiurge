// The gufo plugin with memories (src/PluginMemory.h). plugin_gufo_agents.cpp comes inside, unchanged.
//
// The change of a memory is a request adapter of gufo (a text LoRA), which lives in one session. gufo starts a session
// again when its adapter changes, so the plan is put in and out here, straight in the session.

#include "plugin_gufo_agents.cpp"

#include <cmath>
#include <cstdio>
#include <fstream>

#include <unistd.h>

#include "PluginMemory.h"

namespace hidden
{
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
	REVEAL(Adapters, &engine::Model::lora_model_)
	REVEAL(Scores, &engine::Session::logits_)
	REVEAL(Plan, &rocm::Session::lora_)
	REVEAL(PlanBefore, &rocm::Session::retired_lora_)
	REVEAL(LastWords, &rocm::Session::ngram_)
	REVEAL(YarnFactor, &rocm::Session::yarn_factor_)
#pragma GCC diagnostic pop
}

struct GufoRows // The attention of one layer at the symbols, in 16 bits.
{
	uint32_t kind, layer;
	uint64_t rowBytes;
	std::vector<_Float16> values;
};

struct GufoMemory
{
	std::vector<int32_t> symbols;
	std::shared_ptr<const gufo::ext::TextLoraSelection> change;
	std::vector<GufoRows> rows; // As left in an empty conversation: at the places 0, 1, 2...
};

static std::map<void*, std::map<uint32_t, GufoMemory>> g_memories;
static uint32_t g_memoryNext = 1;

// The functions of the state door work on the session of the work: for a while it is this one.
struct Lend
{
	GufoWork& work;
	std::unique_ptr<engine::Session>& session;
	Lend(GufoWork& w, std::unique_ptr<engine::Session>& s) : work(w), session(s) { std::swap(work.session, session); }
	~Lend() { std::swap(work.session, session); }
};

inline void PutChange(GufoWork& work, std::shared_ptr<const gufo::ext::TextLoraSelection> change)
{
	GufoInside in = LookInside(work);
	gufo::hip::DeviceLoraPlan::Install(in.session.*Reach(hidden::Plan{}), in.session.*Reach(hidden::PlanBefore{}), *((*work.model).*Reach(hidden::Adapters{})), in.executor.config().num_layers * hidden::rocm::Executor::kLoraSlots, std::move(change));
}

struct WithChange // In the session of the work while this lives.
{
	GufoWork& work;
	WithChange(GufoWork& w, const GufoMemory& memory) : work(w) { PutChange(work, memory.change); }
	~WithChange() { PutChange(work, nullptr); }
};

inline void WriteAdapter(const std::string& path, const MemoryWire* wires, uint32_t count)
{
	std::string head, body;
	auto number = [&](auto value) { head.append((const char*)&value, sizeof(value)); };
	auto word = [&](const std::string& text) { number((uint64_t)text.size()); head += text; };
	head = "GGUF";
	number((uint32_t)3);
	number((uint64_t)count * 2);
	number((uint64_t)3);
	for (auto [key, value] : { std::pair("general.type", "adapter"), std::pair("general.architecture", "qwen4exp"), std::pair("adapter.type", "lora") })
	{
		word(key);
		number((uint32_t)8);
		word(value);
	}
	auto tensor = [&](uint32_t layer, const char* half, uint64_t first, uint64_t second, const std::vector<float>& values)
	{
		word("blk." + std::to_string(layer) + ".ffn_down_shexp.weight." + half);
		number((uint32_t)2);
		number(first);
		number(second);
		number((uint32_t)0); // 32 bits.
		number((uint64_t)body.size());
		body.append((const char*)values.data(), values.size() * sizeof(float));
		body.resize((body.size() + 31) / 32 * 32);
	};
	for (uint32_t i = 0; i < count; i++)
	{
		const MemoryWire& w = wires[i];
		std::vector<float> turned((size_t)w.rank * w.hidden);
		for (uint32_t r = 0; r < w.rank; r++)
			for (uint32_t h = 0; h < w.hidden; h++)
				turned[(size_t)h * w.rank + r] = w.up[(size_t)r * w.hidden + h];
		tensor(w.layer, "lora_a", w.width, w.rank, std::vector<float>(w.read, w.read + (size_t)w.rank * w.width));
		tensor(w.layer, "lora_b", w.rank, w.hidden, turned);
	}
	head.resize((head.size() + 31) / 32 * 32);
	std::ofstream file(path, std::ios::binary);
	file << head << body;
	file.close();
	if (!file)
		throw std::runtime_error("cannot write " + path);
}

inline std::shared_ptr<const gufo::ext::TextLoraSelection> TakeChange(GufoWork& work, const MemoryWire* wires, uint32_t count)
{
	std::string path = "/tmp/demiurge-memory-" + std::to_string(getpid()) + ".gguf";
	gufo::ext::TextLoraRegistration taken;
	try
	{
		WriteAdapter(path, wires, count);
		taken = work.model->RegisterLora(path);
	}
	catch (...)
	{
		unlink(path.c_str());
		throw;
	}
	unlink(path.c_str());
	auto change = std::make_shared<gufo::ext::TextLoraSelection>();
	change->push_back(gufo::ext::TextLoraTerm{ taken.handle, 1.0f, std::vector<float>(taken.ranks.size(), 1.0f) });
	return change;
}

// Reads tokens after what the session of the work holds.
inline bool ReadMore(GufoWork& work, const std::vector<int32_t>& more, PluginText* error)
{
	std::string why;
	auto held = work.session->Tokens();
	std::vector<int32_t> all(held.begin(), held.end());
	all.insert(all.end(), more.begin(), more.end());
	return work.session->Sync(all, &why) || FailPlugin(error, why.empty() ? "gufo did not read the tokens" : why.c_str());
}

// What the symbols left in the attention, from row `first`.
inline bool TakeRows(GufoWork& work, uint32_t first, uint32_t count, std::vector<GufoRows>& rows, PluginText* error)
{
	if (!SettleGufo(work, error))
		return false;
	std::vector<GufoPiece> pieces;
	ListGufoPieces(work, pieces);
	for (const GufoPiece& piece : pieces)
		if (piece.facts.kind == STATE_KEY || piece.facts.kind == STATE_VALUE)
		{
			GufoRows& one = rows.emplace_back(GufoRows{ piece.facts.kind, piece.facts.layer, piece.facts.rowBytes, {} });
			one.values.resize(count * piece.facts.rowBytes / sizeof(_Float16));
			if (hipMemcpy(one.values.data(), piece.device + first * piece.facts.rowBytes, count * piece.facts.rowBytes, hipMemcpyDeviceToHost) != hipSuccess)
				return FailPlugin(error, "the card did not give the attention");
		}
	return true;
}

// Keys are kept already turned to their place. From row t to row t + move.
inline void TurnKeys(std::vector<_Float16>& keys, const gufo::models::qwen4exp::Config& c, uint32_t move)
{
	uint32_t half = c.rotary_dim / 2;
	for (size_t head = 0; head + c.head_dim <= keys.size(); head += c.head_dim)
		for (uint32_t i = 0; i < half; i++)
		{
			double angle = move * std::pow((double)c.rope_theta, -2.0 * i / c.rotary_dim), a = keys[head + i], b = keys[head + i + half];
			keys[head + i] = (_Float16)(a * std::cos(angle) - b * std::sin(angle));
			keys[head + i + half] = (_Float16)(a * std::sin(angle) + b * std::cos(angle));
		}
}

inline bool SaveFlow(GufoWork& work, std::vector<std::pair<StatePiece, std::vector<uint8_t>>>& flow, PluginText* error)
{
	if (!SettleGufo(work, error))
		return false;
	std::vector<GufoPiece> pieces;
	ListGufoPieces(work, pieces);
	for (const GufoPiece& piece : pieces)
		if (piece.facts.kind == STATE_SSM || piece.facts.kind == STATE_CONV || piece.facts.kind == STATE_WORDS)
		{
			auto& [facts, bytes] = flow.emplace_back(piece.facts, std::vector<uint8_t>(piece.facts.rows * piece.facts.rowBytes));
			if (hipMemcpy(bytes.data(), piece.device, bytes.size(), hipMemcpyDeviceToHost) != hipSuccess)
				return FailPlugin(error, "the card did not give the state");
		}
	return true;
}

bool LearnGufo(void* data, const MemoryWire* wires, uint32_t count, const int32_t* symbols, uint32_t symbolCount, uint32_t* id, uint32_t* born, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		GufoMemory memory;
		if (!count || !symbolCount)
			return FailPlugin(error, "the memory is empty");
		memory.symbols.assign(symbols, symbols + symbolCount);
		memory.change = TakeChange(work, wires, count);
		auto empty = work.model->CreateSession(work.model->HasMtp() ? gufo::core::SessionMode::kSpeculative : gufo::core::SessionMode::kAutoregressive, work.session->ContextSize(), &why);
		if (!empty)
			return FailPlugin(error, why.empty() ? "gufo has no room for the memory" : why.c_str());
		uint32_t tokens = 0;
		uint64_t bytes = 0;
		Lend lend(work, empty);
		{
			WithChange on(work, memory);
			if (!ReadMore(work, memory.symbols, error) || !TakeRows(work, 0, symbolCount, memory.rows, error))
				return false;
		}
		if (!KeepGufo(data, born, &tokens, &bytes, error))
			return false;
		// `born` borrows from this session: gufo gives it its own copy when the session goes.
		*id = g_memoryNext++;
		g_memories[data][*id] = std::move(memory);
		return true;
	});
}

bool NoteGufo(void* data, const int32_t* tokens, const int32_t* host, uint32_t count, uint32_t, uint32_t* id, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		GufoMemory memory;
		if (!count || host)
			return FailPlugin(error, count ? "this engine does not take a host" : "the text is empty");
		memory.symbols.assign(tokens, tokens + count);
		auto empty = work.model->CreateSession(gufo::core::SessionMode::kAutoregressive, work.session->ContextSize(), &why);
		if (!empty)
			return FailPlugin(error, why.empty() ? "gufo has no room for the text" : why.c_str());
		Lend lend(work, empty);
		if (!ReadMore(work, memory.symbols, error) || !TakeRows(work, 0, count, memory.rows, error))
			return false;
		*id = g_memoryNext++;
		g_memories[data][*id] = std::move(memory);
		return true;
	});
}

bool ForgetGufo(void* data, uint32_t id, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork&) { return g_memories[data].erase(id) == 1 || FailPlugin(error, "gufo has no such memory"); });
}

bool InsertGufo(void* data, uint32_t at, uint32_t id, uint32_t way, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		auto& agents = g_agents[data];
		auto found = g_memories[data].find(id);
		if (at >= agents.size() || found == g_memories[data].end())
			return FailPlugin(error, "gufo has no such agent or memory");
		if (way == MEMORY_PLACE && !found->second.change)
			return FailPlugin(error, "a memory made from a text only goes in aside");
		const GufoMemory& memory = found->second;
		Lend lend(work, agents[at].session);
		GufoInside in = LookInside(work);
		uint32_t place = in.session.position(), count = (uint32_t)memory.symbols.size();
		if (in.session.*Reach(hidden::YarnFactor{}) != 1.0f)
			return FailPlugin(error, "this conversation is past the context the memory knows");
		if (place + count >= work.session->ContextSize())
			return FailPlugin(error, "the memory does not fit in the context");
		std::vector<std::pair<StatePiece, std::vector<uint8_t>>> flow;
		if (!SaveFlow(work, flow, error))
			return false;
		auto words = in.session.*Reach(hidden::LastWords{});
		std::vector<float> scores = (*work.session).*Reach(hidden::Scores{});
		bool good = true;
		if (way == MEMORY_PLACE)
		{
			WithChange on(work, memory);
			good = ReadMore(work, memory.symbols, error) && SettleGufo(work, error);
		}
		else
			good = ReadMore(work, memory.symbols, error);
		for (size_t i = 0; good && way == MEMORY_ASIDE && i < memory.rows.size(); i++)
		{
			const GufoRows& rows = memory.rows[i];
			std::vector<_Float16> values = rows.values;
			if (rows.kind == STATE_KEY)
				TurnKeys(values, in.executor.config(), place);
			good = WriteGufo(data, rows.kind, rows.layer, place * rows.rowBytes, count * rows.rowBytes, values.data(), error);
		}
		for (size_t i = 0; good && i < flow.size(); i++)
			good = WriteGufo(data, flow[i].first.kind, flow[i].first.layer, 0, flow[i].second.size(), flow[i].second.data(), error);
		if (!good)
		{
			work.session->Reset(); // Half a memory is worse than none: who asked has to start this agent again.
			return false;
		}
		in.session.*Reach(hidden::LastWords{}) = words;
		(*work.session).*Reach(hidden::Scores{}) = scores;
		return true;
	});
}

bool ExtendGufo(void* data, uint32_t at, const int32_t* tokens, uint32_t count, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		auto& agents = g_agents[data];
		if (at >= agents.size())
			return FailPlugin(error, "gufo has no such agent");
		Lend lend(work, agents[at].session);
		return ReadMore(work, std::vector<int32_t>(tokens, tokens + count), error);
	});
}

bool KeepGufoAgent(void* data, uint32_t at, uint32_t* id, int32_t* tokens, uint32_t most, uint32_t* held, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		uint64_t bytes = 0;
		auto& agents = g_agents[data];
		if (at >= agents.size())
			return FailPlugin(error, "gufo has no such agent");
		Lend lend(work, agents[at].session);
		auto now = work.session->Tokens();
		std::copy(now.begin(), now.begin() + std::min<size_t>(most, now.size()), tokens);
		return KeepGufo(data, id, held, &bytes, error);
	});
}

bool StepGufoTalks(void* data, const uint32_t* agents, const uint32_t* most, uint32_t count, int32_t* tokens, uint32_t room, uint32_t* made, uint32_t* ended, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork&)
	{
		std::string why;
		std::vector<GufoAgent>& all = g_agents[data];
		std::vector<engine::Session::DecodeResult> results(count);
		std::vector<engine::Session::BatchOutcome> outcomes(count);
		std::vector<engine::Session::DecodeRequest> requests;
		for (uint32_t i = 0; i < count; i++)
		{
			if (agents[i] >= all.size() || !most[i] || most[i] > room)
				return FailPlugin(error, "gufo has no such agent or room");
			requests.push_back({ all[agents[i]].session.get(), most[i], &all[agents[i]].highest, &results[i], true, &outcomes[i] });
		}
		if (!engine::Session::DecodeBatch(requests, &why))
			return FailPlugin(error, why.empty() ? "gufo did not make the pass" : why.c_str());
		for (uint32_t i = 0; i < count; i++)
		{
			if (!outcomes[i].completed || results[i].tokens.size() > most[i])
				return FailPlugin(error, outcomes[i].error.empty() ? "an agent did not finish the pass" : outcomes[i].error.c_str());
			std::copy(results[i].tokens.begin(), results[i].tokens.end(), tokens + (size_t)i * room);
			made[i] = (uint32_t)results[i].tokens.size();
			ended[i] = results[i].stop;
		}
		return true;
	});
}

extern "C" __attribute__((visibility("default"))) const MemoryTable* DescribeDemiurgeMemory()
{
	static const MemoryTable table = { DEMIURGE_MEMORY_VERSION, sizeof(MemoryTable), LearnGufo, ForgetGufo, InsertGufo, ExtendGufo, KeepGufoAgent, StepGufoTalks, NoteGufo };
	return &table;
}
