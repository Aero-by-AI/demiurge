#pragma once
// Several agents in an engine that runs inside the Demiurge. Apart from Plugin.h and PluginState.h so that an engine made
// before it still opens: the library may export a third function, DescribeDemiurgeAgents.
//
// Every agent leaves from a state kept by the door (PluginState.h) and has its own conversation from there on. The
// Demiurge says who goes in each pass; the engine computes them together.

#include "Plugin.h"

#define DEMIURGE_AGENTS_VERSION 1u
#define DEMIURGE_AGENTS_ENTRY "DescribeDemiurgeAgents"

struct AgentsTable
{
	uint32_t version;
	uint32_t size; // sizeof(AgentsTable) of who compiled the plugin.
	bool (*open)(void* work, uint32_t agents, PluginText* error);
	void (*close)(void* work); // Before the engine is closed.
	// The agent goes to the kept state `id` and reads what its tokens have past it. `tokens` is the whole conversation.
	// `id` 0: from nothing.
	bool (*start)(void* work, uint32_t agent, uint32_t id, const int32_t* tokens, uint32_t count, PluginText* error);
	// One pass for `count` agents. Agent i gets up to most[i] tokens, each the highest score of its place, at
	// tokens[i * room]; made[i] says how many.
	bool (*step)(void* work, const uint32_t* agents, const uint32_t* most, uint32_t count, int32_t* tokens, uint32_t room, uint32_t* made, PluginText* error);
};

typedef const AgentsTable* (*DescribeAgents)();
