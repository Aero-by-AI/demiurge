#pragma once
// The door to the state of an engine that runs inside the Demiurge: what it holds of the conversation, not its weights.
//
// It is apart from Plugin.h so that an engine made before it still opens: the library may export a second function,
// DescribeDemiurgeState, and one that does not simply has no door.
//
// Two ways through it:
//   keep / back / drop   the whole state, left where the engine works. Coming back reads no token again.
//   list / read / write  one piece of the live state. `write` changes what the next token sees; the scores of the last
//                        one are old from then on, so the Demiurge always feeds at least one token after it.

#include "PluginHost.h"

#define DEMIURGE_STATE_VERSION 2u
#define DEMIURGE_STATE_ENTRY "DescribeDemiurgeState"

enum StateKind : uint32_t
{
	STATE_SSM = 0,   // The recurrent memory. One row.
	STATE_CONV = 1,  // The last inputs of the short convolution. One row.
	STATE_WORDS = 2, // The history of the table of words. One row.
	STATE_KEY = 3,   // Attention: a row per token, already turned to its position.
	STATE_VALUE = 4, // Attention: a row per token.
	STATE_BLOCK = 5, // The indexer: a row per closed block of tokens.
	STATE_KINDS = 6,
};

struct StatePiece
{
	uint32_t kind;
	uint32_t layer;
	uint32_t bits; // Of each number: 32 or 16, floating point.
	uint32_t rows; // How many the engine holds now.
	uint64_t rowBytes;
};

struct StateTable
{
	uint32_t version;
	uint32_t size; // sizeof(StateTable) of who compiled the plugin.
	// `tokens`: how many tokens that state has read.
	bool (*keep)(void* work, uint32_t* id, uint32_t* tokens, uint64_t* bytes, PluginText* error);
	bool (*back)(void* work, uint32_t id, uint32_t* tokens, PluginText* error);
	bool (*drop)(void* work, uint32_t id, PluginText* error);
	// Fills up to `most` pieces and says in `count` how many there are.
	bool (*list)(void* work, StatePiece* pieces, uint32_t most, uint32_t* count, PluginText* error);
	bool (*read)(void* work, uint32_t kind, uint32_t layer, uint64_t at, uint64_t bytes, void* out, PluginText* error);
	bool (*write)(void* work, uint32_t kind, uint32_t layer, uint64_t at, uint64_t bytes, const void* in, PluginText* error);
	// Since version 2. `step`: the engine may cut a reading at any multiple of it and still give the same words.
	uint32_t (*step)(void* work);
	// As PluginTable::feed, keeping the state at each of `cuts` (places counted from the first token, going up, past what
	// is held) on the way. All of them or none.
	bool (*feed)(void* work, const int32_t* tokens, uint32_t count, const uint32_t* cuts, uint32_t cutCount, float* scores, uint32_t* ids, uint64_t* bytes, PluginText* error);
};

typedef const StateTable* (*DescribeState)();

struct StateDoor
{
	const StateTable* table = nullptr;
	void* work = nullptr; // The opening these belong to: another one starts empty.
};

inline bool OpenDoor(PluginSlot& slot, StateDoor& door, std::string& error)
{
	if (door.work != slot.work)
		door = StateDoor{};
	if (door.table)
		return true;
	DescribeState describe = (DescribeState)dlsym(slot.library, DEMIURGE_STATE_ENTRY);
	const StateTable* table = describe ? describe() : nullptr;
	if (!table)
		error = "the engine " + slot.name + " has no door to its state";
	else if (table->version != DEMIURGE_STATE_VERSION || table->size != sizeof(StateTable))
		error = "the state door of " + slot.name + " was made for another version of the Demiurge";
	else if (!table->keep || !table->back || !table->drop || !table->list || !table->read || !table->write || !table->step || !table->feed)
		error = "the state door of " + slot.name + " has a hole";
	if (!error.empty())
		return false;
	door.table = table;
	door.work = slot.work;
	return true;
}
