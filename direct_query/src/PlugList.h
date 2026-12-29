#pragma once
// Plugs written as text, for a file or for a line of the chat. One per line, # starts a comment:
//
//   head LAYER INDEX STRENGTH [FROM [TO]]
//   expert LAYER INDEX STRENGTH [FROM [TO]]
//   shared LAYER STRENGTH [FROM [TO]]
//
// STRENGTH: 1 as it is, 0 off, -1 turned against itself. FROM and TO are positions of the text.

#include <fstream>
#include <sstream>

#include "PieceMap.h"

inline const char* GetKindName(AddressKind kind)
{
	return kind == ADDRESS_HEAD ? "head" : kind == ADDRESS_EXPERT ? "expert" : "shared";
}

inline bool ParsePlug(const ModelConfig& c, const std::string& text, Plug& plug, std::string& error)
{
	std::istringstream words(text);
	std::string kind, rest;
	plug = Plug{};
	plug.action = PLUG_SCALE;
	words >> kind >> plug.layer;
	plug.kind = kind == "expert" ? ADDRESS_EXPERT : kind == "shared" ? ADDRESS_SHARED : ADDRESS_HEAD;
	if (kind != "shared")
		words >> plug.index;
	words >> plug.scale;
	if (kind != GetKindName(plug.kind) || !words)
	{
		error = "not a plug: " + text;
		return false;
	}
	if (words >> plug.from)
		words >> plug.to;
	words.clear();
	if (words >> rest)
	{
		error = "not a plug: " + text;
		return false;
	}
	return CheckPlug(c, plug, error);
}

inline bool ReadPlugs(const ModelConfig& c, std::istream& in, std::vector<Plug>& plugs, std::string& error)
{
	std::vector<Plug> read;
	for (std::string line; std::getline(in, line);)
	{
		line = line.substr(0, line.find('#'));
		if (line.find_first_not_of(" \t\r") == std::string::npos)
			continue;
		read.emplace_back();
		if (!ParsePlug(c, line, read.back(), error))
			return false;
	}
	plugs = std::move(read);
	return true;
}

inline bool ReadPlugFile(const ModelConfig& c, const std::string& path, std::vector<Plug>& plugs, std::string& error)
{
	std::ifstream in(path);
	if (!in)
	{
		error = "no file " + path;
		return false;
	}
	return ReadPlugs(c, in, plugs, error);
}

inline std::string WritePlug(const Plug& plug)
{
	std::ostringstream out;
	out << GetKindName(plug.kind) << ' ' << plug.layer;
	if (plug.kind != ADDRESS_SHARED)
		out << ' ' << plug.index;
	out.precision(9);
	out << ' ' << plug.scale;
	if (plug.from || plug.to != UINT32_MAX)
		out << ' ' << plug.from;
	if (plug.to != UINT32_MAX)
		out << ' ' << plug.to;
	return out.str();
}
