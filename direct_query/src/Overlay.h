#pragma once
// Applies an edit to a model opened with writable = true, without touching the
// file. The edit is a flat file of byte pieces:
//
//   magic      8 bytes "DQOVLY01"
//   kind       u32, 1 = XOR over the file
//   count      u64, number of pieces
//   per piece  u32 length of the name, the name (no terminator)
//              u64 offset of the first byte inside the tensor
//              u64 length
//              the bytes
//
// All numbers are little-endian. The bytes are XOR (edited ^ file), as in the
// saved edits of the panel: a zero byte changes nothing. Pieces of one tensor
// may come in any order but never overlap. The whole file is checked before the
// first byte is written, so a refused overlay leaves the model as it was.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "GgufRead.h"

struct OverlayPiece
{
	uint8_t* target = nullptr;
	const uint8_t* bytes = nullptr;
	uint64_t length = 0;
};

struct OverlayReport
{
	uint64_t pieces = 0;
	uint64_t tensors = 0;
	uint64_t bytes = 0;   // Carried by the overlay file.
	uint64_t changed = 0; // Really different from the file.
};

inline bool ReadOverlayPiece(const GgufFile& model, ByteReader& reader, OverlayPiece& piece, size_t& tensorIndex, std::string& error)
{
	uint32_t nameLength = ReadScalar<uint32_t>(reader);
	if (reader.failed || reader.size - reader.at < nameLength)
	{
		error = "the overlay is truncated";
		return false;
	}
	std::string name((const char*)reader.data + reader.at, nameLength);
	reader.at += nameLength;
	uint64_t offset = ReadScalar<uint64_t>(reader);
	piece.length = ReadScalar<uint64_t>(reader);
	if (reader.failed || reader.size - reader.at < piece.length)
	{
		error = "the overlay is truncated";
		return false;
	}
	auto found = model.tensorIndex.find(name);
	if (found == model.tensorIndex.end())
	{
		error = "the overlay names a tensor this model does not have: " + name;
		return false;
	}
	tensorIndex = found->second;
	const GgufTensor& tensor = model.tensors[tensorIndex];
	if (offset > tensor.bytes || piece.length > tensor.bytes - offset)
	{
		error = "the overlay runs past the end of tensor " + name;
		return false;
	}
	piece.target = const_cast<uint8_t*>(tensor.data) + offset;
	piece.bytes = reader.data + reader.at;
	reader.at += piece.length;
	return true;
}

inline bool ReadOverlayPieces(const GgufFile& model, const MappedFile& overlay, std::vector<OverlayPiece>& pieces, std::vector<size_t>& edited, OverlayReport& report, std::string& error)
{
	ByteReader reader{ overlay.data, overlay.size, 8, false };
	if (overlay.size < 8 || memcmp(overlay.data, "DQOVLY01", 8) != 0)
	{
		error = overlay.path + " is not an overlay file";
		return false;
	}
	uint32_t kind = ReadScalar<uint32_t>(reader);
	uint64_t count = ReadScalar<uint64_t>(reader);
	if (reader.failed || kind != 1)
	{
		error = reader.failed ? "the overlay is truncated" : "the overlay has an unknown kind";
		return false;
	}
	std::vector<bool> touched(model.tensors.size(), false);
	for (uint64_t i = 0; i < count; i++)
	{
		OverlayPiece piece;
		size_t tensorIndex = 0;
		if (!ReadOverlayPiece(model, reader, piece, tensorIndex, error))
			return false;
		report.tensors += !touched[tensorIndex];
		touched[tensorIndex] = true;
		edited.push_back(tensorIndex);
		report.bytes += piece.length;
		if (piece.length > 0)
			pieces.push_back(piece);
	}
	report.pieces = count;
	if (reader.at != reader.size)
	{
		error = "the overlay has bytes after its last piece";
		return false;
	}
	return true;
}

inline bool ApplyOverlay(GgufFile& model, const std::string& overlayPath, OverlayReport& report, std::string& error)
{
	report = OverlayReport{};
	for (const MappedFile& shard : model.shards)
	{
		if (!shard.writable)
		{
			error = "the model is open read-only";
			return false;
		}
	}
	MappedFile overlay;
	if (!OpenMappedFile(overlayPath, overlay, error))
		return false;
	std::vector<OverlayPiece> pieces;
	std::vector<size_t> edited;
	bool ok = ReadOverlayPieces(model, overlay, pieces, edited, report, error);
	std::sort(pieces.begin(), pieces.end(), [](const OverlayPiece& a, const OverlayPiece& b) { return a.target < b.target; });
	for (size_t i = 1; ok && i < pieces.size(); i++)
	{
		if (pieces[i - 1].target + pieces[i - 1].length > pieces[i].target)
		{
			error = "two pieces of the overlay cover the same bytes";
			ok = false;
		}
	}
	for (size_t i = 0; ok && i < pieces.size(); i++)
	{
		const OverlayPiece& piece = pieces[i];
		for (uint64_t b = 0; b < piece.length; b++)
		{
			if (piece.bytes[b] == 0) // Do not copy a page that stays equal.
				continue;
			piece.target[b] ^= piece.bytes[b];
			report.changed++;
		}
	}
	for (size_t i = 0; ok && i < edited.size(); i++)
		model.tensors[edited[i]].edited = true;
	CloseMappedFile(overlay);
	if (!ok)
		report = OverlayReport{};
	return ok;
}
