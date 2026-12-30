#pragma once
// The contract between the Demiurge and an engine that runs inside it.
//
// The Demiurge is the owner: it reads the question, keeps the conversation, picks every token and edits the weights.
// The engine only computes: it takes tokens and gives back the scores of the next one. It never sees the question as
// text, never samples and never decides when to stop.
//
// An engine is a shared library that exports one function, DescribeDemiurgePlugin, returning this table. Only plain C
// types cross the border, so the library may come from another compiler. No exception may leave it.

#include <cstddef>
#include <cstdint>

#define DEMIURGE_PLUGIN_VERSION 1u
#define DEMIURGE_PLUGIN_ENTRY "DescribeDemiurgePlugin"

enum PluginPower : uint32_t
{
	POWER_WEIGHTS = 1, // Reads and writes the weights in its memory, in the bytes of the GGUF.
	POWER_GUESS = 2,   // Can run ahead of the Demiurge when the pick is always the highest score.
};

struct PluginOrder
{
	const char* model;
	const char* extra; // Words of this engine only, as name=value separated by commas.
	uint32_t context;
	uint32_t threads;
	int32_t cardLayers; // 0 keeps everything out of the card, -1 puts all in it.
	bool edit;          // The weights will be written: the engine must own a private copy.
	bool (*stopped)();  // The Demiurge wants it to stop.
};

struct PluginFacts
{
	uint32_t vocab;
	uint32_t context;
	uint32_t powers;
};

struct PluginText
{
	char* text;
	size_t size;
};

struct PluginTable
{
	uint32_t version;
	uint32_t size; // sizeof(PluginTable) of who compiled the plugin.
	const char* name;
	void* (*open)(const PluginOrder* order, PluginFacts* facts, PluginText* error);
	void (*close)(void* work);
	// Forgets the conversation.
	bool (*clear)(void* work, PluginText* error);
	// Adds tokens to the conversation. `scores` gets the scores after the last one, or is null.
	bool (*feed)(void* work, const int32_t* tokens, uint32_t count, float* scores, PluginText* error);
	// POWER_GUESS: adds up to `most` tokens, each the highest score of its place, and gives the scores after the last.
	// `made` 0 is not an error: the Demiurge goes one by one.
	bool (*guess)(void* work, uint32_t most, int32_t* tokens, uint32_t* made, float* scores, PluginText* error);
	// POWER_WEIGHTS. Size in bytes, 0 when the engine does not have it.
	uint64_t (*measureWeight)(void* work, const char* tensor);
	bool (*readWeight)(void* work, const char* tensor, uint64_t at, uint64_t bytes, void* out, PluginText* error);
	bool (*writeWeight)(void* work, const char* tensor, uint64_t at, uint64_t bytes, const void* in, PluginText* error);
};

typedef const PluginTable* (*DescribePlugin)();

inline bool FailPlugin(PluginText* error, const char* text)
{
	size_t i = 0;
	if (error && error->size)
	{
		for (; text[i] && i + 1 < error->size; i++)
			error->text[i] = text[i];
		error->text[i] = 0;
	}
	return false;
}
