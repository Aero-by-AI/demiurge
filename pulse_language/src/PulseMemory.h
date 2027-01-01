#pragma once
// The circuit of a memory, beside the ones that stay. The compiled program only says how to make it, because its weights come from a conversation:
//	pulse 1 / circuit Talk / remember 32 / end
// At the sleep the engine solves it (FireOnce.h) under that name; when she wakes it goes in, fires once and goes out.
// The circuits that stay leave the weights while a memory is made or fired, and come back in the same order.

#include "../../direct_query/src/FireOnce.h"
#include "PulseChat.h"

namespace Pulse
{
	struct Recipe
	{
		std::string name;
		uint32_t slots = 0; // 0: the file is not of a memory.
	};

	// False only if the file cannot be read or says it wrong. A file of other circuits gives an empty recipe.
	inline bool ReadRecipe(const std::string& path, Recipe& recipe, std::string& error)
	{
		recipe = Recipe{};
		std::ifstream in(path);
		if (!in)
		{
			error = "cannot open " + path;
			return false;
		}
		Recipe read;
		bool found = false, good = true;
		uint32_t circuits = 0, others = 0;
		for (std::string line; std::getline(in, line);)
		{
			std::istringstream words(line.substr(0, line.find('#')));
			std::string what, rest;
			if (!(words >> what) || what == "pulse" || what == "end")
				continue;
			if (what == "circuit")
			{
				circuits++;
				good = good && (bool)(words >> read.name);
			}
			else if (what == "remember")
			{
				good = good && !found && words >> read.slots && read.slots > 0 && !(words >> rest);
				found = true;
			}
			else
				others++;
		}
		if (!found)
			return true;
		if (!good || circuits != 1 || others)
		{
			error = path + " is not of a compiled memory";
			return false;
		}
		recipe = read;
		return true;
	}

	// A finished memory, or the recipe of one: neither stays in, so `InjectFile` is not their way.
	inline bool IsMemoryFile(const std::string& path)
	{
		std::ifstream in(path);
		std::string line;
		for (int i = 0; i < 4 && std::getline(in, line); i++)
			if (line.rfind("# fires ", 0) == 0 || line.rfind("remember ", 0) == 0)
				return true;
		return false;
	}

	// Writes in a finished file that it is good for this model too. The rest of the file stays as it was. added: false if it already said so.
	inline bool StampFile(const std::string& path, const ModelMark& mark, bool& added, std::string& error)
	{
		added = false;
		error.clear();
		std::ifstream in(path, std::ios::binary);
		std::stringstream all;
		all << in.rdbuf();
		std::string text = all.str(), note, told;
		size_t check = text.rfind("pulse 1\n# check ", 0) == 0 ? 8 : std::string::npos; // A memory: the check counts the mark too.
		Recipe recipe;
		Circuit memory;
		std::vector<RuledCircuit> circuits;
		if (!in)
			error = "cannot open " + path;
		else if (check == std::string::npos && (!ReadRecipe(path, recipe, error) || recipe.slots))
			error = error.empty() ? path + " is the recipe of a memory: it has no weights, and is of no model" : error;
		else if (check != std::string::npos)
			ReadMemory(path, nullptr, memory, note, told, error);
		else
			ReadRuledCircuits(all, circuits, error);
		if (!error.empty())
			return false;
		std::istringstream lines(text);
		if (FindMatch(ReadMarks(lines), mark) == MARK_SAME)
			return true;
		size_t first = text.find("\ncircuit ");
		if (first == std::string::npos)
		{
			error = path + " is not as the compiler writes it: no line begins with its circuit";
			return false;
		}
		text.insert(first + 1, WriteMark(mark));
		if (check != std::string::npos)
		{
			size_t begin = text.find('\n', check) + 1;
			text = "pulse 1\n# check " + std::to_string(HashText(text.substr(begin))) + "\n" + text.substr(begin);
		}
		std::string part = path + ".part";
		std::ofstream out(part, std::ios::binary);
		out << text;
		out.close();
		if (!out || rename(part.c_str(), path.c_str()) != 0)
		{
			error = "cannot write " + path;
			return false;
		}
		added = true;
		return true;
	}

	// All that stays in goes out, and is kept in `out` in the order it came in.
	inline void TakeOutAll(ChatCircuits& chat, std::vector<RuledCircuit>& out)
	{
		out.clear();
		for (const std::string& name : chat.names)
		{
			RuledCircuit found;
			for (const Circuit& circuit : chat.live.circuits)
				if (circuit.name == name)
					found.circuit = circuit;
			for (const RuledCircuit& ruled : chat.rules.circuits)
				if (ruled.circuit.name == name)
					found = ruled;
			out.push_back(found);
		}
		for (const std::string& name : chat.names)
			EjectRuled(chat.live, chat.rules, name);
		chat.names.clear();
	}

	inline bool PutBackAll(ChatCircuits& chat, const std::vector<RuledCircuit>& out, std::string& error)
	{
		for (const RuledCircuit& ruled : out)
		{
			if (!InjectRuled(chat.live, chat.rules, ruled, error))
				return false;
			chat.names.push_back(ruled.circuit.name);
		}
		return true;
	}

	// KindleCircuit and FireCircuit of an engine that may have other circuits in.
	template <class Work>
	inline bool RunAlone(ChatCircuits& chat, const Sockets& base, std::string& error, Work work)
	{
		std::vector<RuledCircuit> out;
		TakeOutAll(chat, out);
		chat.sockets = base;
		bool good = work();
		std::string why;
		if (PutBackAll(chat, out, why))
			return good;
		error = (good ? "" : error + "; ") + "a circuit did not come back: " + why;
		return false;
	}
}
