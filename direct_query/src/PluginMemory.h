#pragma once
// Memories in an engine that runs inside the Demiurge: context that enters a conversation without a word written in it.
// Apart from PluginAgents.h so that an engine made before it still opens: the library may export DescribeDemiurgeMemory.
//
// A memory is a change of low rank in the shared experts, made to act only while a few fixed symbols pass (FireOnce.h).
// The symbols leave in the attention what the conversation would have left; the change goes out. The weights of the other
// agents never see it.

#include "Plugin.h"

#define DEMIURGE_MEMORY_VERSION 2u
#define DEMIURGE_MEMORY_ENTRY "DescribeDemiurgeMemory"

enum MemoryWay : uint32_t
{
	MEMORY_ASIDE = 0, // It fires in an empty conversation; what it left in the attention goes to the agent.
	MEMORY_PLACE = 1, // It fires in the conversation of the agent.
};

struct MemoryWire // change of ffn_down of the shared expert = sum over the rank of up * read^T
{
	uint32_t layer;
	uint32_t rank;
	uint32_t hidden;
	uint32_t width;
	const float* up;   // [rank][hidden]
	const float* read; // [rank][width]
};

struct MemoryTable
{
	uint32_t version;
	uint32_t size; // sizeof(MemoryTable) of who compiled the plugin.
	// `born`: the kept state of a conversation that holds only this memory (AgentsTable::start takes it).
	bool (*learn)(void* work, const MemoryWire* wires, uint32_t count, const int32_t* symbols, uint32_t symbolCount, uint32_t* id, uint32_t* born, PluginText* error);
	bool (*forget)(void* work, uint32_t id, PluginText* error);
	// Between two passes. The agent goes on from the same word: only what its attention can read has changed.
	bool (*insert)(void* work, uint32_t agent, uint32_t id, uint32_t way, PluginText* error);
	// The agent reads tokens after what it holds.
	bool (*extend)(void* work, uint32_t agent, const int32_t* tokens, uint32_t count, PluginText* error);
	// The whole state of an agent, for AgentsTable::start. `tokens` gets up to `most` of what it holds, `held` how many.
	bool (*keep)(void* work, uint32_t agent, uint32_t* id, int32_t* tokens, uint32_t most, uint32_t* held, PluginText* error);
	// As AgentsTable::step, ending an agent (`ended`) at the word that ends an answer, which is neither given nor held.
	bool (*step)(void* work, const uint32_t* agents, const uint32_t* most, uint32_t count, int32_t* tokens, uint32_t room, uint32_t* made, uint32_t* ended, PluginText* error);
	// A memory made now, from a text: nothing is trained. It is read in an empty conversation and what it leaves in the attention
	// is kept. `host` null; `layer` is not used. Only `insert` with MEMORY_ASIDE takes it.
	bool (*note)(void* work, const int32_t* tokens, const int32_t* host, uint32_t count, uint32_t layer, uint32_t* id, PluginText* error);
};

typedef const MemoryTable* (*DescribeMemory)();
