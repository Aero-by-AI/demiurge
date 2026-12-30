#pragma once
// Opens an engine as a plugin (Plugin.h). Linux only.

#include <string>
#include <vector>

#include <dlfcn.h>

#include "Plugin.h"

struct PluginSlot
{
	std::string name;
	std::string path;
	std::string extra;
	void* library = nullptr;
	const PluginTable* table = nullptr;
	void* work = nullptr;
	PluginFacts facts{};
};

struct PluginSay
{
	char room[512] = {};
	PluginText text{ room, sizeof(room) };
};

inline bool CheckTable(const PluginTable* table, std::string& error)
{
	if (!table || table->version != DEMIURGE_PLUGIN_VERSION || table->size != sizeof(PluginTable))
		error = "it was made for another version of the Demiurge";
	else if (!table->name || !table->open || !table->close || !table->clear || !table->feed)
		error = "its table has a hole";
	return error.empty();
}

inline bool CheckPowers(const PluginTable* table, const PluginFacts& facts, std::string& error)
{
	bool weights = table->measureWeight && table->readWeight && table->writeWeight;
	if (!facts.vocab || !facts.context)
		error = "it does not say its vocabulary and context";
	else if (((facts.powers & POWER_GUESS) && !table->guess) || ((facts.powers & POWER_WEIGHTS) && !weights))
		error = "it promises what its table does not have";
	return error.empty();
}

inline void ClosePlugin(PluginSlot& slot)
{
	if (slot.work)
		slot.table->close(slot.work);
	slot.work = nullptr;
	// The library stays: engines do not survive dlclose.
}

inline bool OpenPlugin(PluginSlot& slot, PluginOrder order, std::string& error)
{
	std::string wrong;
	if (!slot.library)
		slot.library = dlopen(slot.path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!slot.library)
	{
		const char* why = dlerror();
		error = "cannot open the engine " + slot.name + ": " + (why ? why : "?");
		return false;
	}
	DescribePlugin describe = (DescribePlugin)dlsym(slot.library, DEMIURGE_PLUGIN_ENTRY);
	slot.table = describe ? describe() : nullptr;
	if (CheckTable(slot.table, wrong))
	{
		PluginSay say;
		order.extra = slot.extra.c_str();
		slot.facts = PluginFacts{};
		slot.work = slot.table->open(&order, &slot.facts, &say.text);
		if (!slot.work)
			wrong = say.room[0] ? say.room : "it did not open the model";
		else if (!CheckPowers(slot.table, slot.facts, wrong))
			ClosePlugin(slot);
	}
	if (!wrong.empty())
		error = "engine " + slot.name + ": " + wrong;
	return wrong.empty();
}
