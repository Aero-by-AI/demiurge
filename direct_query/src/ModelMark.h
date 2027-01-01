#pragma once
// Which model a circuit or a memory was made for. A file of another model of the same size fits all the pieces and does something else, with no
// error. The line, that who does not know it skips as a comment:
//     # model MODEL FILE name of the model
// MODEL: the name, the names and sizes of the pieces, and what is in 32 bits. The same for every compression of a model, however its file is split.
// FILE: the types and a sample of the compressed pieces. Two compressions of one model differ here, and so does a fine tune.
// A fine tune may leave all that is in 32 bits as it was: then only the name keeps it apart from the original, so another FILE is always told.
// A file may have several of these lines, one for each model where it was proved (`stamp`).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ModelBind.h"

struct ModelMark
{
	uint64_t model = 0;
	uint64_t file = 0;
	std::string name;
};

enum MarkMatch
{
	MARK_NONE,
	MARK_OTHER,      // Of another model.
	MARK_OTHER_FILE, // The same model by its name and by what is in 32 bits, in another file.
	MARK_SAME,
};

// Its own and not one of the engine: these numbers stay in files.
inline uint64_t HashMark(uint64_t hash, const void* data, size_t size)
{
	for (size_t i = 0; i < size; i++)
		hash = (hash ^ ((const uint8_t*)data)[i]) * 1099511628211ull;
	return hash;
}

// Reads some MB of the files, not of the memory: a weight edited while it runs does not make another model.
inline bool MakeModelMark(const Model& model, ModelMark& mark, std::string& error)
{
	const uint64_t start = 14695981039346656037ull, piece = 4096, whole = 65536;
	std::vector<const GgufTensor*> tensors;
	for (const GgufTensor& tensor : model.file.tensors)
	{
		unsigned layer = 0;
		if (sscanf(tensor.name.c_str(), "blk.%u.", &layer) != 1 || layer < model.config.layers) // The draft block may be in this file or in another.
			tensors.push_back(&tensor);
	}
	std::sort(tensors.begin(), tensors.end(), [](const GgufTensor* a, const GgufTensor* b) { return a->name < b->name; });
	std::vector<std::ifstream> shards;
	for (const MappedFile& shard : model.file.shards)
		shards.emplace_back(shard.path, std::ios::binary);
	std::vector<char> bytes(whole);
	mark.model = mark.file = start;
	for (const GgufTensor* tensor : tensors)
	{
		std::string name = tensor->name + "\n";
		mark.model = HashMark(HashMark(mark.model, name.data(), name.size()), tensor->dims.data(), tensor->dims.size() * 8);
		bool plain = tensor->type == TYPE_F32, last = name.size() > 7 && name.compare(name.size() - 7, 7, ".ssm_a\n") == 0;
		uint64_t& hash = plain && !last ? mark.model : mark.file; // ssm_a is calculated when the file is made: its last digit depends on who made it.
		uint64_t size = tensor->bytes, pieces = plain && size > whole ? 16 : 1, take = size > whole ? piece : size;
		if (!plain)
			mark.file = HashMark(HashMark(mark.file, name.data(), name.size()), &tensor->type, 4), take = std::min(size, piece);
		for (uint64_t i = 0; i < pieces; i++)
		{
			uint64_t at = plain ? size / pieces * i / 4 * 4 : (size - take) / 2;
			std::ifstream& shard = shards[tensor->shard];
			if (!shard.seekg((std::streamoff)(tensor->fileOffset + at)) || !shard.read(bytes.data(), (std::streamsize)take))
			{
				error = "cannot read " + tensor->name + " of the model";
				return false;
			}
			hash = HashMark(hash, bytes.data(), take);
		}
	}
	std::string name(GetText(FindValue(model.file, "general.name")));
	mark.model = HashMark(mark.model, name.data(), name.size());
	mark.name.clear();
	size_t length = std::min<size_t>(name.size(), 80);
	while (length < name.size() && length > 0 && ((uint8_t)name[length] & 0xC0) == 0x80) // Not in the middle of a letter.
		length--;
	for (char c : name.substr(0, length))
		mark.name += (uint8_t)c < 32 || c == '"' || c == '\\' ? ' ' : c;
	if (mark.name.find_first_not_of(' ') == std::string::npos)
		mark.name = "unnamed";
	return true;
}

inline std::string WriteMark(const ModelMark& mark)
{
	char numbers[64];
	snprintf(numbers, sizeof(numbers), "# model %016llx %016llx ", (unsigned long long)mark.model, (unsigned long long)mark.file);
	return numbers + mark.name + "\n";
}

// Only the head of the file, before its first circuit.
inline std::vector<ModelMark> ReadMarks(std::istream& in)
{
	std::vector<ModelMark> marks;
	for (std::string line; std::getline(in, line) && line.rfind("circuit", 0) != 0;)
	{
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		unsigned long long model = 0, file = 0;
		int end = 0;
		if (sscanf(line.c_str(), "# model %16llx %16llx %n", &model, &file, &end) == 2 && end > 0)
			marks.push_back({ model, file, line.substr((size_t)end) });
	}
	return marks;
}

inline MarkMatch FindMatch(const std::vector<ModelMark>& marks, const ModelMark& mine)
{
	MarkMatch best = MARK_NONE;
	for (const ModelMark& mark : marks)
		best = std::max(best, mark.model != mine.model ? MARK_OTHER : mark.file != mine.file ? MARK_OTHER_FILE : MARK_SAME);
	return best;
}

// mine: null, and any file is good: the person wrote so in the order. note: what is worth telling of a file that goes in, or empty.
inline bool CheckMark(std::istream& in, const std::string& path, const ModelMark* mine, std::string& note, std::string& error)
{
	note.clear();
	if (!mine)
		return true;
	std::vector<ModelMark> marks = ReadMarks(in);
	MarkMatch match = FindMatch(marks, *mine);
	if (match == MARK_NONE)
		error = path + " does not say which model it was made for, and in another one it would do something else. If it is of this one (" + mine->name + "): `stamp " + path + "`. To use it once: model=any";
	else if (match == MARK_OTHER)
		error = path + " was made for another model: " + marks[0].name + ". This one is " + mine->name + (marks[0].name == mine->name ? ", the same name with other weights" : "") + ". To use it anyway: model=any. If it was proved in this one: `stamp " + path + "`";
	else if (match == MARK_OTHER_FILE)
		note = "made in another file of " + mine->name + ": another compression, or a fine tune with the same name";
	return match >= MARK_OTHER_FILE;
}

// Takes " model=any" out of the end of an order.
inline bool TakeAnyModel(std::string& text)
{
	const std::string any = " model=any";
	if (text.size() <= any.size() || text.compare(text.size() - any.size(), any.size(), any) != 0)
		return false;
	text.resize(text.size() - any.size());
	return true;
}
