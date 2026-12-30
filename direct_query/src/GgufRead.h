#pragma once
// Reads GGUF headers (one file or a split set) and maps the payload read-only.
// Nothing of the payload is touched here. With writable = true the mapping is
// private: bytes written into it stay in this process and never reach the file.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "Dequant.h"

struct MappedFile
{
	const uint8_t* data = nullptr;
	uint64_t size = 0;
	std::string path;
	bool writable = false; // Private copy on write; the file stays as it is.
	int direct = -1;       // Linux: reads the file without leaving a copy in memory.
};

inline bool OpenMappedFile(const std::string& path, MappedFile& file, std::string& error, bool writable = false)
{
	file = MappedFile{};
	file.path = path;
	file.writable = writable;
#ifdef _WIN32
	int wideLength = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
	std::wstring widePath((size_t)(wideLength > 0 ? wideLength : 1), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, widePath.data(), wideLength);
	HANDLE handle = CreateFileW(widePath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
	if (handle == INVALID_HANDLE_VALUE)
	{
		error = "cannot open " + path;
		return false;
	}
	LARGE_INTEGER size{};
	GetFileSizeEx(handle, &size);
	HANDLE mapping = CreateFileMappingW(handle, nullptr, writable ? PAGE_WRITECOPY : PAGE_READONLY, 0, 0, nullptr);
	if (mapping)
	{
		// The view keeps the file alive after both handles are closed.
		file.data = (const uint8_t*)MapViewOfFile(mapping, writable ? FILE_MAP_COPY : FILE_MAP_READ, 0, 0, 0);
		CloseHandle(mapping);
	}
	CloseHandle(handle);
	file.size = (uint64_t)size.QuadPart;
#else
	int handle = open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (handle < 0)
	{
		error = "cannot open " + path;
		return false;
	}
	struct stat info;
	if (fstat(handle, &info) == 0 && info.st_size > 0)
	{
		// NORESERVE: a private mapping larger than the RAM is fine, few pages are written.
		int access = writable ? PROT_READ | PROT_WRITE : PROT_READ;
		int sharing = writable ? MAP_PRIVATE | MAP_NORESERVE : MAP_SHARED;
		void* view = mmap(nullptr, (size_t)info.st_size, access, sharing, handle, 0);
		if (view != MAP_FAILED)
			file.data = (const uint8_t*)view;
		file.size = (uint64_t)info.st_size;
	}
	close(handle);
	if (file.data)
		file.direct = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
#endif
	if (!file.data)
	{
		error = "cannot map " + path;
		return false;
	}
	return true;
}

inline void CloseMappedFile(MappedFile& file)
{
	if (file.data)
	{
#ifdef _WIN32
		UnmapViewOfFile(file.data);
#else
		munmap((void*)file.data, (size_t)file.size);
		if (file.direct >= 0)
			close(file.direct);
#endif
	}
	file = MappedFile{};
}

enum GgufValueType : uint32_t
{
	GGUF_U8 = 0,
	GGUF_I8 = 1,
	GGUF_U16 = 2,
	GGUF_I16 = 3,
	GGUF_U32 = 4,
	GGUF_I32 = 5,
	GGUF_F32 = 6,
	GGUF_BOOL = 7,
	GGUF_STRING = 8,
	GGUF_ARRAY = 9,
	GGUF_U64 = 10,
	GGUF_I64 = 11,
	GGUF_F64 = 12
};

// A scalar is a list of one item. Only the list that matches itemType is used.
struct GgufValue
{
	bool isArray = false;
	uint32_t itemType = GGUF_U32;
	std::vector<uint64_t> unsignedItems;
	std::vector<int64_t> signedItems;
	std::vector<double> realItems;
	std::vector<std::string_view> textItems; // Points into the mapped file.
};

struct GgufTensor
{
	std::string name;
	uint32_t type = 0;
	std::vector<uint64_t> dims;
	uint32_t shard = 0;
	uint64_t fileOffset = 0; // From the start of its shard.
	uint64_t bytes = 0;      // 0 when Dequant.h does not know the format.
	const uint8_t* data = nullptr;
	bool edited = false;     // An overlay changed it in memory.
};

struct GgufFile
{
	uint32_t version = 0;
	std::vector<MappedFile> shards;
	std::unordered_map<std::string, GgufValue> metadata; // Of the first shard.
	std::vector<GgufTensor> tensors;                     // Shard order, then table order.
	std::unordered_map<std::string, size_t> tensorIndex;
};

struct ByteReader
{
	const uint8_t* data;
	uint64_t size;
	uint64_t at;
	bool failed;
};

template <typename T>
inline T ReadScalar(ByteReader& reader)
{
	T value{};
	if (reader.failed || reader.size - reader.at < sizeof(T))
	{
		reader.failed = true;
		return value;
	}
	memcpy(&value, reader.data + reader.at, sizeof(T));
	reader.at += sizeof(T);
	return value;
}

inline std::string_view ReadText(ByteReader& reader)
{
	uint64_t length = ReadScalar<uint64_t>(reader);
	if (reader.failed || reader.size - reader.at < length)
	{
		reader.failed = true;
		return {};
	}
	std::string_view text((const char*)reader.data + reader.at, (size_t)length);
	reader.at += length;
	return text;
}

inline void ReadValueItem(ByteReader& reader, GgufValue& value)
{
	switch (value.itemType)
	{
	case GGUF_U8: value.unsignedItems.push_back(ReadScalar<uint8_t>(reader)); break;
	case GGUF_U16: value.unsignedItems.push_back(ReadScalar<uint16_t>(reader)); break;
	case GGUF_U32: value.unsignedItems.push_back(ReadScalar<uint32_t>(reader)); break;
	case GGUF_U64: value.unsignedItems.push_back(ReadScalar<uint64_t>(reader)); break;
	case GGUF_BOOL: value.unsignedItems.push_back(ReadScalar<uint8_t>(reader)); break;
	case GGUF_I8: value.signedItems.push_back(ReadScalar<int8_t>(reader)); break;
	case GGUF_I16: value.signedItems.push_back(ReadScalar<int16_t>(reader)); break;
	case GGUF_I32: value.signedItems.push_back(ReadScalar<int32_t>(reader)); break;
	case GGUF_I64: value.signedItems.push_back(ReadScalar<int64_t>(reader)); break;
	case GGUF_F32: value.realItems.push_back(ReadScalar<float>(reader)); break;
	case GGUF_F64: value.realItems.push_back(ReadScalar<double>(reader)); break;
	case GGUF_STRING: value.textItems.push_back(ReadText(reader)); break;
	default: reader.failed = true; // Nested arrays included: no known writer makes them.
	}
}

inline GgufValue ReadValue(ByteReader& reader)
{
	GgufValue value;
	uint64_t count = 1;
	value.itemType = ReadScalar<uint32_t>(reader);
	if (value.itemType == GGUF_ARRAY)
	{
		value.isArray = true;
		value.itemType = ReadScalar<uint32_t>(reader);
		count = ReadScalar<uint64_t>(reader);
	}
	for (uint64_t i = 0; i < count && !reader.failed; i++)
		ReadValueItem(reader, value);
	return value;
}

inline const GgufValue* FindValue(const GgufFile& file, const std::string& key)
{
	auto found = file.metadata.find(key);
	return found == file.metadata.end() ? nullptr : &found->second;
}

inline const GgufTensor* FindTensor(const GgufFile& file, const std::string& name)
{
	auto found = file.tensorIndex.find(name);
	return found == file.tensorIndex.end() ? nullptr : &file.tensors[found->second];
}

// Any integer width, never negative. False when absent, of another kind, or too big.
inline bool GetUint(const GgufValue* value, uint64_t limit, uint64_t& out)
{
	if (!value || value->isArray || value->itemType == GGUF_BOOL)
		return false;
	if (!value->unsignedItems.empty())
		out = value->unsignedItems[0];
	else if (!value->signedItems.empty() && value->signedItems[0] >= 0)
		out = (uint64_t)value->signedItems[0];
	else
		return false;
	return out <= limit;
}

inline std::string_view GetText(const GgufValue* value)
{
	if (!value || value->isArray || value->textItems.empty())
		return {};
	return value->textItems[0];
}

// Parses one mapped file and appends its tensors.
inline bool ReadShardHeader(GgufFile& file, uint32_t shard, std::unordered_map<std::string, GgufValue>& metadata, uint32_t& version, std::string& error)
{
	const MappedFile& mapped = file.shards[shard];
	ByteReader reader{ mapped.data, mapped.size, 0, false };
	if (ReadScalar<uint32_t>(reader) != 0x46554747u) // "GGUF"
	{
		error = mapped.path + " is not a GGUF file";
		return false;
	}
	version = ReadScalar<uint32_t>(reader);
	if (version != 2 && version != 3)
	{
		error = mapped.path + " has an unsupported GGUF version";
		return false;
	}
	uint64_t tensorCount = ReadScalar<uint64_t>(reader);
	uint64_t valueCount = ReadScalar<uint64_t>(reader);
	for (uint64_t i = 0; i < valueCount && !reader.failed; i++)
	{
		std::string key(ReadText(reader));
		metadata[key] = ReadValue(reader);
	}
	size_t firstTensor = file.tensors.size();
	for (uint64_t i = 0; i < tensorCount && !reader.failed; i++)
	{
		GgufTensor tensor;
		tensor.name = std::string(ReadText(reader));
		uint32_t dimCount = ReadScalar<uint32_t>(reader);
		if (dimCount > 4)
			reader.failed = true;
		for (uint32_t d = 0; d < dimCount && !reader.failed; d++)
			tensor.dims.push_back(ReadScalar<uint64_t>(reader));
		tensor.type = ReadScalar<uint32_t>(reader);
		tensor.fileOffset = ReadScalar<uint64_t>(reader); // Relative until the header ends.
		tensor.shard = shard;
		file.tensors.push_back(tensor);
	}
	if (reader.failed)
	{
		error = mapped.path + " has a truncated or malformed header";
		return false;
	}

	uint64_t alignment = 32;
	auto custom = metadata.find("general.alignment");
	if (custom != metadata.end() && (!GetUint(&custom->second, UINT32_MAX, alignment) || alignment == 0))
	{
		error = mapped.path + " has an invalid alignment";
		return false;
	}
	uint64_t payload = (reader.at + alignment - 1) / alignment * alignment;
	for (size_t i = firstTensor; i < file.tensors.size(); i++)
	{
		GgufTensor& tensor = file.tensors[i];
		uint64_t cols = tensor.dims.empty() ? 1 : tensor.dims[0];
		bool fits = cols / 8 <= mapped.size && tensor.fileOffset <= mapped.size; // Before the sums, which would go around.
		tensor.bytes = fits ? GetRowBytes(tensor.type, cols) : 0;
		for (size_t d = 1; fits && d < tensor.dims.size(); d++)
		{
			fits = tensor.dims[d] == 0 || tensor.bytes <= mapped.size / tensor.dims[d];
			tensor.bytes *= tensor.dims[d];
		}
		tensor.fileOffset += payload;
		if (!fits || tensor.fileOffset > mapped.size || tensor.bytes > mapped.size - tensor.fileOffset)
		{
			error = "tensor " + tensor.name + " runs past the end of " + mapped.path;
			return false;
		}
		tensor.data = mapped.data + tensor.fileOffset;
		if (!file.tensorIndex.emplace(tensor.name, i).second)
		{
			error = "tensor " + tensor.name + " appears twice";
			return false;
		}
	}
	return true;
}

inline void CloseGguf(GgufFile& file)
{
	for (MappedFile& shard : file.shards)
		CloseMappedFile(shard);
	file = GgufFile{};
}

// "name-00001-of-00003.gguf" -> the path of another shard, same digit widths.
inline bool MakeShardPath(const std::string& path, uint32_t shard, std::string& out)
{
	size_t dot = path.rfind(".gguf");
	size_t of = path.rfind("-of-");
	if (dot == std::string::npos || dot + 5 != path.size() || of == std::string::npos || of == 0)
		return false;
	size_t dash = path.rfind('-', of - 1);
	if (dash == std::string::npos || dash + 1 == of)
		return false;
	std::string number = std::to_string(shard + 1);
	size_t width = of - dash - 1;
	if (number.size() < width)
		number.insert(0, width - number.size(), '0');
	out = path.substr(0, dash + 1) + number + path.substr(of);
	return true;
}

// `path` is the first shard of a split set, or the only file.
inline bool ReadGguf(const std::string& path, GgufFile& file, std::string& error, bool writable = false)
{
	file = GgufFile{};
	file.shards.resize(1);
	if (!OpenMappedFile(path, file.shards[0], error, writable) || !ReadShardHeader(file, 0, file.metadata, file.version, error))
	{
		CloseGguf(file);
		return false;
	}
	const GgufValue* splitCount = FindValue(file, "split.count");
	uint64_t shardCount = 1;
	bool ok = !splitCount || GetUint(splitCount, 65535, shardCount);
	if (ok && shardCount <= 1)
		return true;

	uint64_t shardNumber = 0;
	uint64_t tensorCount = 0;
	ok = ok && GetUint(FindValue(file, "split.no"), 65535, shardNumber) && shardNumber == 0;
	ok = ok && GetUint(FindValue(file, "split.tensors.count"), UINT64_MAX, tensorCount);
	if (!ok)
	{
		error = path + " has invalid split metadata, or is not the first shard";
		CloseGguf(file);
		return false;
	}
	for (uint32_t shard = 1; shard < shardCount; shard++)
	{
		std::string shardPath;
		std::unordered_map<std::string, GgufValue> metadata;
		uint32_t version = 0;
		uint64_t declaredCount = 0;
		file.shards.emplace_back();
		if (!MakeShardPath(path, shard, shardPath))
		{
			error = path + " does not follow <name>-00001-of-0000N.gguf";
			ok = false;
		}
		ok = ok && OpenMappedFile(shardPath, file.shards[shard], error, writable) && ReadShardHeader(file, shard, metadata, version, error);
		if (!ok)
		{
			CloseGguf(file);
			return false;
		}
		auto number = metadata.find("split.no");
		auto count = metadata.find("split.count");
		ok = number != metadata.end() && GetUint(&number->second, 65535, shardNumber) && shardNumber == shard;
		ok = ok && count != metadata.end() && GetUint(&count->second, 65535, declaredCount) && declaredCount == shardCount;
		ok = ok && version == file.version;
		if (!ok)
		{
			error = shardPath + " does not belong to this split set";
			CloseGguf(file);
			return false;
		}
	}
	if (file.tensors.size() != tensorCount)
	{
		error = "the shards hold " + std::to_string(file.tensors.size()) + " tensors, the header says " + std::to_string(tensorCount);
		CloseGguf(file);
		return false;
	}
	return true;
}
