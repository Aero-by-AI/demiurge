// Several agents at once in an engine that runs inside the Demiurge, each with its own pace. Between two passes the
// Demiurge does what was asked: opens and ends agents, puts a memory in one of them, or stops for a weight to be changed.
//
// dq_crew MODEL PLUGIN.so EXTRA CONTEXT AGENTS   one order per line, one JSON object per line back
// demiurge serve --port N --model FILE --context N --engine gufo --agents N --plugin gufo=PLUGIN.so,EXTRA   the same, with the words by which live-weights knows it
//   memory NAME FILE.fire          learns a memory made by `kindle`
//   note NAME ids=..               a memory made now from a text: it is read aside, nothing is trained
//   forget NAME                    the memory or note; who already has it keeps it
//   open AGENT [from=NAME] ids=..  the agent reads these; from=NAME: after a kept state or a memory in an empty talk
//   go AGENT generate=N            writes up to N tokens, along with whoever is writing
//   say AGENT ids=..               reads more, after what it holds
//   insert AGENT NAME [way=aside|place] [at=N]   the memory enters its conversation; at=N: when it has made N tokens
//   keep AGENT NAME                its whole state, to open others from
//   stop AGENT
//   hold | resume                  no pass is made in between: the moment to change a weight
//   quit

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

#include "../../pulse_language/src/Pulse.h"
#include "../src/Lines.h"
#include "../src/PluginAgents.h"
#include "../src/PluginMemory.h"
#include "../src/PluginState.h"

#define ROOM 512u

struct Insertion
{
	std::string memory;
	uint32_t way = MEMORY_ASIDE;
	uint32_t at = 0;
};

struct Words
{
	std::string model;
	std::string plugin;
	std::string extra;
	uint32_t context = 0;
	uint32_t agents = 0;
};

struct Talk
{
	uint32_t seat = 0;
	uint32_t left = 0; // Tokens still to be made. 0: it waits.
	uint32_t made = 0; // Since the last go.
	uint32_t held = 0; // Places of the context in use: what it read, wrote and got from memories.
	std::vector<Insertion> insertions;
};

struct Memory
{
	uint32_t id = 0;
	uint32_t size = 0; // Places of the context it takes.
};

struct Start
{
	uint32_t id = 0;
	std::vector<int32_t> tokens;
};

struct Crew
{
	PluginSlot slot;
	StateDoor door;
	const AgentsTable* agents = nullptr;
	const MemoryTable* memory = nullptr;
	uint32_t most = 0;
	std::map<std::string, Talk> talks;
	std::map<std::string, Start> starts;
	std::map<std::string, Memory> memories;
	bool held = false;
};

struct Orders // What came in while a pass was being made.
{
	std::mutex lock;
	std::condition_variable came;
	std::deque<std::string> lines;
	bool over = false;
};

static Orders g_orders;

inline double GetNow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline void Say(const std::string& text) { std::cout << text << std::endl; }

inline void SayError(const std::string& more, const std::string& error) { Say("{\"event\":\"error\"," + more + "\"error\":\"" + EscapeJson(error) + "\"}"); }

inline uint32_t GetRoom(const Crew& crew, const Talk& talk) { return crew.slot.facts.context > talk.held ? crew.slot.facts.context - talk.held : 0; }

inline bool Fail(std::string& error, const PluginSay& say) { error = say.room; return false; }

template<typename Table, typename Describe>
inline const Table* FindTable(const PluginSlot& slot, const char* entry, uint32_t version, const char* what, std::string& error)
{
	Describe describe = (Describe)dlsym(slot.library, entry);
	const Table* table = describe ? describe() : nullptr;
	if (!table || table->version != version || table->size != sizeof(Table))
		error = std::string("this engine has no ") + what;
	return error.empty() ? table : nullptr;
}

inline bool ReadWords(int argc, char** argv, Words& words)
{
	if (argc == 6 && std::string(argv[1]) != "serve")
	{
		words = { argv[1], argv[2], argv[3], (uint32_t)atoi(argv[4]), (uint32_t)atoi(argv[5]) };
		return words.context && words.agents;
	}
	if (argc < 2 || std::string(argv[1]) != "serve")
		return false;
	std::map<std::string, std::string> said;
	for (int i = 2; i + 1 < argc; i += 2)
		said[argv[i]] = argv[i + 1];
	std::string plugin = said["--plugin"];
	size_t name = plugin.find('='), extra = plugin.find(',');
	if (said["--engine"] != "gufo" || name == std::string::npos || plugin.substr(0, name) != "gufo")
		return false;
	words = { said["--model"], plugin.substr(name + 1, extra == std::string::npos ? extra : extra - name - 1), extra == std::string::npos ? "" : plugin.substr(extra + 1), (uint32_t)atoi(said["--context"].c_str()), (uint32_t)atoi(said["--agents"].c_str()) };
	return !words.model.empty() && words.context && words.agents;
}

inline bool OpenCrew(Crew& crew, const Words& words, std::string& error)
{
	PluginOrder order{ words.model.c_str(), "", words.context, 8, -1, false, [] { return false; } };
	PluginSay say;
	crew.most = words.agents;
	crew.slot.name = "gufo";
	crew.slot.path = words.plugin;
	crew.slot.extra = words.extra;
	if (!OpenPlugin(crew.slot, order, error) || !OpenDoor(crew.slot, crew.door, error))
		return false;
	crew.agents = FindTable<AgentsTable, DescribeAgents>(crew.slot, DEMIURGE_AGENTS_ENTRY, DEMIURGE_AGENTS_VERSION, "agents", error);
	crew.memory = FindTable<MemoryTable, DescribeMemory>(crew.slot, DEMIURGE_MEMORY_ENTRY, DEMIURGE_MEMORY_VERSION, "memories", error);
	return error.empty() && (crew.agents->open(crew.slot.work, crew.most, &say.text) || Fail(error, say));
}

inline bool ReadIds(const std::string& text, uint32_t vocab, std::vector<int32_t>& ids)
{
	std::istringstream numbers(text);
	for (std::string one; std::getline(numbers, one, ',');)
	{
		ids.push_back(atoi(one.c_str()));
		if (ids.back() < 0 || (uint32_t)ids.back() >= vocab)
			return false;
	}
	return !ids.empty();
}

inline bool LearnMemory(Crew& crew, const std::string& name, const std::string& path, std::string& error)
{
	PluginSay say;
	std::ifstream file(path);
	std::vector<Pulse::Circuit> circuits;
	uint32_t slots = 0;
	int32_t symbol = 0;
	for (std::string line; std::getline(file, line) && line[0] != 'c';) // "# fires SLOTS SYMBOL", before the circuit.
		if (line.rfind("# fires ", 0) == 0)
			std::istringstream(line.substr(8)) >> slots >> symbol;
	file.clear();
	file.seekg(0);
	if (!slots || !Pulse::ReadCircuits(file, circuits, error) || circuits.size() != 1)
	{
		error = path + " is not one memory" + (error.empty() ? "" : ": " + error);
		return false;
	}
	std::vector<int32_t> symbols(slots);
	std::iota(symbols.begin(), symbols.end(), symbol);
	std::vector<MemoryWire> wires;
	for (const Pulse::Distortion& d : circuits[0].distortions)
	{
		if (d.matrix != Pulse::MATRIX_SHARED || d.read.empty() || d.strength != 1)
		{
			error = "this circuit is not one that fires once";
			return false;
		}
		wires.push_back({ d.layer, d.rank, (uint32_t)(d.up.size() / d.rank), (uint32_t)(d.read.size() / d.rank), d.up.data(), d.read.data() });
	}
	uint32_t id = 0, born = 0;
	if (!crew.memory->learn(crew.slot.work, wires.data(), (uint32_t)wires.size(), symbols.data(), slots, &id, &born, &say.text))
		return Fail(error, say);
	crew.memories[name] = { id, slots };
	crew.starts[name] = { born, symbols };
	return true;
}

inline bool OpenTalk(Crew& crew, const std::string& name, const std::string& from, const std::vector<int32_t>& ids, std::string& error)
{
	PluginSay say;
	Start start;
	if (!from.empty() && !crew.starts.count(from))
		error = "nothing is kept as " + from;
	else if (!crew.talks.count(name) && crew.talks.size() >= crew.most)
		error = "every seat is taken";
	if (!error.empty())
		return false;
	if (!from.empty())
		start = crew.starts[from];
	if (!crew.talks.count(name))
	{
		uint32_t seat = 0;
		while (std::any_of(crew.talks.begin(), crew.talks.end(), [&](const auto& t) { return t.second.seat == seat; }))
			seat++;
		crew.talks[name].seat = seat;
	}
	std::vector<int32_t> all = start.tokens;
	all.insert(all.end(), ids.begin(), ids.end());
	if (all.size() >= crew.slot.facts.context)
		error = "the text does not fit in the context";
	else if (crew.agents->start(crew.slot.work, crew.talks[name].seat, start.id, all.data(), (uint32_t)all.size(), &say.text) || Fail(error, say))
		crew.talks[name].held = (uint32_t)all.size();
	if (!error.empty())
		crew.talks.erase(name);
	return error.empty();
}

inline bool KeepTalk(Crew& crew, const std::string& name, const std::string& as, std::string& error)
{
	PluginSay say;
	Start start;
	uint32_t held = 0;
	start.tokens.resize(crew.slot.facts.context);
	if (crew.starts.count(as) || crew.memories.count(as))
		error = as + " is already kept";
	if (!error.empty() || (!crew.memory->keep(crew.slot.work, crew.talks[name].seat, &start.id, start.tokens.data(), (uint32_t)start.tokens.size(), &held, &say.text) && !Fail(error, say)))
		return false;
	start.tokens.resize(held);
	crew.starts[as] = start;
	return true;
}

// Puts a memory in one conversation. When it does not go in, only this agent feels it: it goes on without the memory, or, if the engine
// failed in the middle and emptied its conversation, it stops. The others write on.
inline bool InsertMemory(Crew& crew, const std::string& name, Talk& talk, const Insertion& one, std::string& error)
{
	PluginSay say;
	double begin = GetNow();
	auto found = crew.memories.find(one.memory);
	if (found == crew.memories.end())
		error = one.memory + " was forgotten";
	else if (GetRoom(crew, talk) <= found->second.size)
		error = one.memory + " does not fit in the context of " + name;
	if (!error.empty())
		return false;
	if (!crew.memory->insert(crew.slot.work, talk.seat, found->second.id, one.way, &say.text))
	{
		talk.left = 0;
		SayError("\"agent\":\"" + EscapeJson(name) + "\",", say.room);
		return Fail(error, say);
	}
	talk.held += found->second.size;
	talk.left = std::min(talk.left, GetRoom(crew, talk));
	Say("{\"event\":\"inserted\",\"agent\":\"" + EscapeJson(name) + "\",\"memory\":\"" + EscapeJson(one.memory) + "\",\"made\":" + std::to_string(talk.made) + ",\"ms\":" + std::to_string(1000 * (GetNow() - begin)) + "}");
	return true;
}

inline void DoInsertions(Crew& crew, const std::string& name, Talk& talk)
{
	for (size_t i = 0; i < talk.insertions.size();)
	{
		const Insertion one = talk.insertions[i];
		if (talk.made < one.at)
		{
			i++;
			continue;
		}
		talk.insertions.erase(talk.insertions.begin() + i);
		std::string error;
		if (!InsertMemory(crew, name, talk, one, error))
			Say("{\"event\":\"dropped\",\"agent\":\"" + EscapeJson(name) + "\",\"memory\":\"" + EscapeJson(one.memory) + "\",\"error\":\"" + EscapeJson(error) + "\"}");
	}
}

inline bool Obey(Crew& crew, const std::string& line, std::string& error)
{
	std::istringstream words(line);
	std::string what, name, second;
	std::map<std::string, std::string> said;
	words >> what;
	for (std::string word; words >> word;)
		if (size_t at = word.find('='); at != std::string::npos)
			said[word.substr(0, at)] = word.substr(at + 1);
		else
			(name.empty() ? name : second) = word;
	std::vector<int32_t> ids;
	PluginSay say;
	double begin = GetNow();
	if (said.count("ids") && !ReadIds(said["ids"], crew.slot.facts.vocab, ids))
		error = "bad ids";
	else if (what == "hold" || what == "resume")
		crew.held = what == "hold";
	else if (what == "memory")
	{
		if (crew.memories.count(name) || crew.starts.count(name))
			error = name + " is already taken";
		else
			LearnMemory(crew, name, second, error);
	}
	else if (what == "forget" && crew.memories.count(name))
	{
		if (crew.memory->forget(crew.slot.work, crew.memories[name].id, &say.text) || Fail(error, say))
		{
			PluginSay ignored;
			if (crew.starts.count(name))
				crew.door.table->drop(crew.slot.work, crew.starts[name].id, &ignored.text);
			crew.starts.erase(name);
			crew.memories.erase(name);
		}
	}
	else if (what == "note" && !ids.empty())
	{
		uint32_t id = 0;
		if (crew.memories.count(name) || crew.starts.count(name))
			error = name + " is already taken";
		else if (crew.memory->note(crew.slot.work, ids.data(), nullptr, (uint32_t)ids.size(), 0, &id, &say.text) || Fail(error, say))
			crew.memories[name] = { id, (uint32_t)ids.size() };
	}
	else if (what == "open" && !ids.empty())
		OpenTalk(crew, name, said["from"], ids, error);
	else if (!crew.talks.count(name))
		error = "no such order or agent: " + what + " " + name;
	else if (what == "go")
	{
		Talk& talk = crew.talks[name];
		uint32_t asked = (uint32_t)std::max(0, atoi(said["generate"].c_str()));
		if (asked && !GetRoom(crew, talk))
			error = "the context of " + name + " is full";
		talk.left = std::min(asked, GetRoom(crew, talk));
		talk.made = 0;
	}
	else if (what == "say" && !ids.empty())
	{
		if (GetRoom(crew, crew.talks[name]) <= ids.size())
			error = "the text does not fit in the context of " + name;
		else if (crew.memory->extend(crew.slot.work, crew.talks[name].seat, ids.data(), (uint32_t)ids.size(), &say.text) || Fail(error, say))
			crew.talks[name].held += (uint32_t)ids.size();
	}
	else if (what == "insert" && crew.memories.count(second))
	{
		bool now = !said.count("at"); // Asked before said["at"], which would create it.
		Insertion one{ second, said["way"] == "place" ? MEMORY_PLACE : MEMORY_ASIDE, (uint32_t)std::max(0, atoi(said["at"].c_str())) };
		if (now)
			InsertMemory(crew, name, crew.talks[name], one, error);
		else
			crew.talks[name].insertions.push_back(one);
	}
	else if (what == "keep")
		KeepTalk(crew, name, second, error);
	else if (what == "stop")
		crew.talks.erase(name);
	else
		error = "not an order: " + what;
	if (error.empty())
		Say("{\"event\":\"" + what + "\",\"name\":\"" + EscapeJson(name) + "\",\"seconds\":" + std::to_string(GetNow() - begin) + "}");
	return error.empty();
}

inline bool MakePass(Crew& crew, std::string& error)
{
	PluginSay say;
	std::vector<std::string> names;
	std::vector<uint32_t> seats, most;
	for (auto& [name, talk] : crew.talks)
	{
		if (talk.left)
			DoInsertions(crew, name, talk);
		if (!talk.left)
			continue;
		names.push_back(name);
		seats.push_back(talk.seat);
		most.push_back(std::min(ROOM, talk.left));
	}
	uint32_t count = (uint32_t)names.size();
	if (!count)
		return true;
	std::vector<uint32_t> made(count), ended(count);
	std::vector<int32_t> tokens((size_t)count * ROOM);
	if (!crew.memory->step(crew.slot.work, seats.data(), most.data(), count, tokens.data(), ROOM, made.data(), ended.data(), &say.text))
		return Fail(error, say);
	for (uint32_t i = 0; i < count; i++)
	{
		Talk& talk = crew.talks[names[i]];
		std::string ids;
		for (uint32_t t = 0; t < made[i]; t++)
			ids += (t ? "," : "") + std::to_string(tokens[(size_t)i * ROOM + t]);
		talk.made += made[i];
		talk.held += made[i];
		talk.left = ended[i] ? 0 : talk.left - made[i];
		Say("{\"event\":\"made\",\"agent\":\"" + EscapeJson(names[i]) + "\",\"ids\":[" + ids + "]" + (talk.left ? "" : ended[i] ? ",\"end\":\"stop\"" : ",\"end\":\"length\"") + "}");
	}
	return true;
}

inline bool IsAnyWriting(const Crew& crew)
{
	return !crew.held && std::any_of(crew.talks.begin(), crew.talks.end(), [](const auto& t) { return t.second.left > 0; });
}

inline void ReadOrders()
{
	for (std::string line; std::getline(std::cin, line);)
	{
		std::lock_guard<std::mutex> guard(g_orders.lock);
		g_orders.lines.push_back(line);
		g_orders.came.notify_one();
	}
	std::lock_guard<std::mutex> guard(g_orders.lock);
	g_orders.over = true;
	g_orders.came.notify_one();
}

int main(int argc, char** argv)
{
	Crew crew;
	std::string error;
	Words words;
	if (!ReadWords(argc, argv, words))
		error = "usage: dq_crew MODEL PLUGIN.so EXTRA CONTEXT AGENTS";
	if (!error.empty() || !OpenCrew(crew, words, error))
	{
		SayError("", error);
		return 1;
	}
	Say("{\"event\":\"ready\"}");
	std::thread(ReadOrders).detach();
	for (bool open = true; open;)
	{
		std::deque<std::string> lines;
		{
			std::unique_lock<std::mutex> guard(g_orders.lock);
			if (!IsAnyWriting(crew))
				g_orders.came.wait(guard, [] { return g_orders.over || !g_orders.lines.empty(); });
			lines.swap(g_orders.lines);
			open = !g_orders.over || !lines.empty();
		}
		for (const std::string& line : lines)
		{
			error.clear();
			if (line == "quit")
				open = false;
			else if (!Obey(crew, line, error))
				SayError("\"order\":\"" + EscapeJson(line.substr(0, line.find("ids=")).substr(0, 80)) + "\",", error);
		}
		error.clear();
		if (open && IsAnyWriting(crew) && !MakePass(crew, error))
		{
			SayError("", error);
			for (auto& [name, talk] : crew.talks)
				talk.left = 0;
		}
	}
	PluginSay ignored;
	for (const auto& [name, memory] : crew.memories)
		crew.memory->forget(crew.slot.work, memory.id, &ignored.text);
	crew.agents->close(crew.slot.work);
	ClosePlugin(crew.slot);
	Say("{\"event\":\"closed\"}");
	std::_Exit(0); // The thread that reads the orders may be stopped in stdin, and a common exit would wait for it.
}
