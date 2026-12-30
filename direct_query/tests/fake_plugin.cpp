// An engine for dq_crew with no model and no card, for test_crew.py. g++ -std=c++20 -shared -fPIC fake_plugin.cpp -o fake_plugin.so
//
// Each agent writes its last token + 1. A memory adds 1000 to what comes next and takes as many places as it has tokens.
// As gufo: a pass with one agent past the context fails for all, and so does a memory it does not know.
//   extra "refuse"          does not open, and says why with quotes
//   a memory starting at 7  fails in the middle, and the conversation is lost

#include <string>
#include <vector>
#include <map>

#include "../src/PluginAgents.h"
#include "../src/PluginMemory.h"
#include "../src/PluginState.h"

struct FakeTalk
{
	std::vector<int32_t> tokens;
	uint32_t places = 0;
	int32_t next = 0;
};

struct FakeWork
{
	uint32_t context = 0;
	std::vector<FakeTalk> talks;
	std::map<uint32_t, std::vector<int32_t>> memories;
	std::map<uint32_t, uint32_t> states; // How many places each one holds.
	uint32_t count = 0;
};

static FakeWork g_fake;

static void* OpenFake(const PluginOrder* order, PluginFacts* facts, PluginText* error)
{
	if (std::string(order->extra) == "refuse")
		return FailPlugin(error, "the \"card\" is at C:\\nowhere\nand said no"), nullptr;
	g_fake.context = order->context;
	*facts = { 1000000, order->context, 0 };
	return &g_fake;
}

static void CloseFake(void*) {}
static bool ClearFake(void*, PluginText*) { return true; }
static bool FeedFake(void*, const int32_t*, uint32_t, float*, PluginText*) { return true; }

static bool OpenTalks(void*, uint32_t agents, PluginText*)
{
	g_fake.talks.resize(agents);
	return true;
}

static bool ReadFake(FakeTalk& talk, const int32_t* tokens, uint32_t count, PluginText* error)
{
	if (talk.places + count > g_fake.context)
		return FailPlugin(error, "past the context");
	talk.tokens.insert(talk.tokens.end(), tokens, tokens + count);
	talk.places += count;
	talk.next = talk.tokens.back();
	return true;
}

static bool StartFake(void*, uint32_t agent, uint32_t id, const int32_t* tokens, uint32_t count, PluginText* error)
{
	if (id && !g_fake.states.count(id))
		return FailPlugin(error, "no such state");
	g_fake.talks[agent] = FakeTalk{};
	return ReadFake(g_fake.talks[agent], tokens, count, error);
}

static bool StepAll(void*, const uint32_t* agents, const uint32_t* most, uint32_t count, int32_t* tokens, uint32_t room, uint32_t* made, uint32_t* ended, PluginText* error)
{
	for (uint32_t i = 0; i < count; i++)
	{
		FakeTalk& talk = g_fake.talks[agents[i]];
		if (talk.places + 1 > g_fake.context || !most[i] || talk.tokens.empty())
			return FailPlugin(error, "an agent is past the \"context\"");
		tokens[i * room] = ++talk.next;
		talk.tokens.push_back(talk.next);
		talk.places++;
		made[i] = 1;
		ended[i] = 0;
	}
	return true;
}

static bool StepAgents(void* work, const uint32_t* agents, const uint32_t* most, uint32_t count, int32_t* tokens, uint32_t room, uint32_t* made, PluginText* error)
{
	std::vector<uint32_t> ended(count);
	return StepAll(work, agents, most, count, tokens, room, made, ended.data(), error);
}

static bool LearnFake(void*, const MemoryWire*, uint32_t, const int32_t* symbols, uint32_t count, uint32_t* id, uint32_t* born, PluginText*)
{
	*id = ++g_fake.count;
	g_fake.memories[*id].assign(symbols, symbols + count);
	*born = ++g_fake.count;
	g_fake.states[*born] = count;
	return true;
}

static bool NoteFake(void*, const int32_t* tokens, const int32_t*, uint32_t count, uint32_t, uint32_t* id, PluginText*)
{
	*id = ++g_fake.count;
	g_fake.memories[*id].assign(tokens, tokens + count);
	return true;
}

static bool ForgetFake(void*, uint32_t id, PluginText* error) { return g_fake.memories.erase(id) == 1 || FailPlugin(error, "no such memory"); }

static bool InsertFake(void*, uint32_t agent, uint32_t id, uint32_t, PluginText* error)
{
	FakeTalk& talk = g_fake.talks[agent];
	if (!g_fake.memories.count(id))
		return FailPlugin(error, "no such memory");
	const std::vector<int32_t>& memory = g_fake.memories[id];
	if (memory[0] == 7)
	{
		talk = FakeTalk{};
		return FailPlugin(error, "the \"card\" stopped");
	}
	talk.places += (uint32_t)memory.size();
	talk.next += 1000;
	return true;
}

static bool ExtendFake(void*, uint32_t agent, const int32_t* tokens, uint32_t count, PluginText* error) { return ReadFake(g_fake.talks[agent], tokens, count, error); }

static bool KeepAgent(void*, uint32_t agent, uint32_t* id, int32_t* tokens, uint32_t most, uint32_t* held, PluginText*)
{
	const FakeTalk& talk = g_fake.talks[agent];
	*held = (uint32_t)talk.tokens.size();
	for (uint32_t i = 0; i < *held && i < most; i++)
		tokens[i] = talk.tokens[i];
	*id = ++g_fake.count;
	g_fake.states[*id] = *held;
	return true;
}

static bool KeepState(void*, uint32_t*, uint32_t*, uint64_t*, PluginText*) { return true; }
static bool BackState(void*, uint32_t, uint32_t*, PluginText*) { return true; }
static bool DropState(void*, uint32_t id, PluginText* error) { return g_fake.states.erase(id) == 1 || FailPlugin(error, "no such state"); }
static bool ListState(void*, StatePiece*, uint32_t, uint32_t*, PluginText*) { return true; }
static bool ReadState(void*, uint32_t, uint32_t, uint64_t, uint64_t, void*, PluginText*) { return true; }
static bool WriteState(void*, uint32_t, uint32_t, uint64_t, uint64_t, const void*, PluginText*) { return true; }
static uint32_t StepState(void*) { return 1; }
static bool FeedState(void*, const int32_t*, uint32_t, const uint32_t*, uint32_t, float*, uint32_t*, uint64_t*, PluginText*) { return true; }

extern "C" const PluginTable* DescribeDemiurgePlugin()
{
	static const PluginTable table = { DEMIURGE_PLUGIN_VERSION, sizeof(PluginTable), "fake", OpenFake, CloseFake, ClearFake, FeedFake, nullptr, nullptr, nullptr, nullptr };
	return &table;
}

extern "C" const StateTable* DescribeDemiurgeState()
{
	static const StateTable table = { DEMIURGE_STATE_VERSION, sizeof(StateTable), KeepState, BackState, DropState, ListState, ReadState, WriteState, StepState, FeedState };
	return &table;
}

extern "C" const AgentsTable* DescribeDemiurgeAgents()
{
	static const AgentsTable table = { DEMIURGE_AGENTS_VERSION, sizeof(AgentsTable), OpenTalks, CloseFake, StartFake, StepAgents };
	return &table;
}

extern "C" const MemoryTable* DescribeDemiurgeMemory()
{
	static const MemoryTable table = { DEMIURGE_MEMORY_VERSION, sizeof(MemoryTable), LearnFake, ForgetFake, InsertFake, ExtendFake, KeepAgent, StepAll, NoteFake };
	return &table;
}
