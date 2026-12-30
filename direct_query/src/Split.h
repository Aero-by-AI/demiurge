#pragma once
// The routed experts cut in two: weight = 16 * high + low, for the 8 bits of each Q8_0 weight.
//   NAME.base  scale and high 4 bits (4.5 bits per weight), kept in memory
//   NAME.rest  low 4 bits (4 bits per weight), read from the disk when the expert is needed
// JoinRows gives back the bytes of the file, so everything after ReadPiece stays as it was.
// Off until OpenSplit. A block of the base has the layout of Q4_0, with the scale of the whole weight.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "ModelBind.h"

constexpr uint64_t SPLIT_PAGE = 4096;
constexpr char SPLIT_MAGIC[8] = { 'D', 'Q', 'S', 'P', 'L', 'I', 'T', '2' }; // 1 did not say which model it was cut from.
constexpr uint64_t SPLIT_HEAD = 24;    // Magic, how many tensors, key of the model. The table comes after.
constexpr uint32_t SPLIT_Q8 = 8;       // The type of the tensors that are cut.
constexpr uint32_t SPLIT_SAMPLES = 64; // Rows compared with the model when it opens.

struct SplitTensor
{
	uint64_t cols = 0, rows = 0, experts = 0;
	uint64_t source = 0;             // Offset in its shard: another file gives another place.
	uint64_t base = 0, rest = 0;     // Where it starts in each file.
	uint64_t baseBytes = 0, restBytes = 0; // Of one expert; the rest fills whole pages.
};

struct SplitStore
{
	const uint8_t* base = nullptr;
	uint64_t baseSize = 0;
	int rest = -1;
	std::unordered_map<const uint8_t*, SplitTensor> tensors; // By the address of the tensor in the model.
	uint64_t held = 0;               // Bytes of the base in use.
	std::atomic<uint64_t> pieces = 0, bytes = 0, failed = 0; // Read from the rest.
};

inline SplitStore& GetSplit()
{
	static SplitStore* store = new SplitStore; // Its readers may live until the program ends.
	return *store;
}

inline uint64_t RoundPage(uint64_t bytes)
{
	return (bytes + SPLIT_PAGE - 1) / SPLIT_PAGE * SPLIT_PAGE;
}

// Name, size and time of each file of the model. The high bits of another model with the same shape would give wrong weights.
inline uint64_t GetSplitKey(const Model& model)
{
	uint64_t key = 14695981039346656037ull;
	auto add = [&](const void* data, size_t size)
	{
		for (size_t i = 0; i < size; i++)
			key = (key ^ ((const uint8_t*)data)[i]) * 1099511628211ull;
	};
	for (const MappedFile& shard : model.file.shards)
	{
		std::error_code failed;
		std::string name = std::filesystem::path(shard.path).filename().string();
		uint64_t size = std::filesystem::file_size(shard.path, failed);
		int64_t time = std::filesystem::last_write_time(shard.path, failed).time_since_epoch().count();
		add(name.data(), name.size());
		add(&size, 8);
		add(&time, 8);
	}
	return key;
}

inline SplitTensor MeasureSplit(const WeightView& w)
{
	SplitTensor t;
	t.cols = w.cols;
	t.rows = w.rows;
	t.experts = w.experts;
	t.source = w.fileOffset;
	t.baseBytes = w.rows * w.cols / 32 * 18;
	t.restBytes = RoundPage(w.rows * w.cols / 32 * 16);
	return t;
}

inline void CutRows(const uint8_t* whole, uint64_t blocks, uint8_t* base, uint8_t* rest)
{
	for (uint64_t b = 0; b < blocks; b++, whole += 34, base += 18, rest += 16)
	{
		memcpy(base, whole, 2);
		const uint8_t* w = whole + 2;
		for (int i = 0; i < 16; i++)
		{
			base[2 + i] = (uint8_t)(((w[i] ^ 0x80) >> 4) | ((w[i + 16] ^ 0x80) & 0xf0));
			rest[i] = (uint8_t)((w[i] & 15) | (w[i + 16] << 4));
		}
	}
}

inline void JoinRows(const uint8_t* __restrict base, const uint8_t* __restrict rest, uint64_t blocks, uint8_t* __restrict whole)
{
	for (uint64_t b = 0; b < blocks; b++, whole += 34, base += 18, rest += 16)
	{
		memcpy(whole, base, 2);
		uint8_t* w = whole + 2;
		for (int i = 0; i < 16; i++)
			w[i] = (uint8_t)(((uint8_t)(base[2 + i] << 4) ^ 0x80) | (rest[i] & 15));
		for (int i = 0; i < 16; i++)
			w[i + 16] = (uint8_t)(((base[2 + i] & 0xf0) ^ 0x80) | (rest[i] >> 4));
	}
}

inline std::vector<const WeightView*> ListSplitViews(const Model& model)
{
	std::vector<const WeightView*> list;
	for (const LayerWeights& layer : model.layers)
		for (const WeightView* w : { &layer.expertGate, &layer.expertUp, &layer.expertDown })
			if (w->data && w->type == SPLIT_Q8 && w->experts > 1 && w->cols % 32 == 0 && w->rowBytes == w->cols / 32 * 34)
				list.push_back(w);
	return list;
}

#ifdef __linux__
inline bool ReadWhole(int file, uint8_t* buffer, uint64_t bytes, uint64_t offset)
{
	for (uint64_t got = 0; got < bytes;)
	{
		ssize_t part = pread(file, buffer + got, bytes - got, (off_t)(offset + got));
		if (part <= 0 || (part % SPLIT_PAGE != 0 && got + part < bytes))
			return false;
		got += (uint64_t)part;
	}
	return true;
}

// The bytes of one expert as the model file has them. False: this tensor is not cut, or the disk failed.
inline bool ReadSplit(const WeightView& w, uint32_t expert, uint8_t* buffer)
{
	SplitStore& s = GetSplit();
	if (!s.base)
		return false;
	auto found = s.tensors.find(w.data);
	if (found == s.tensors.end() || expert >= found->second.experts)
		return false;
	const SplitTensor& t = found->second;
	struct Page
	{
		uint8_t* data = nullptr;
		uint64_t size = 0;
		~Page() { free(data); }
	};
	thread_local Page page;
	if (page.size < t.restBytes)
	{
		free(page.data);
		page.data = (uint8_t*)aligned_alloc(SPLIT_PAGE, t.restBytes);
		page.size = page.data ? t.restBytes : 0;
	}
	if (!page.data || !ReadWhole(s.rest, page.data, t.restBytes, t.rest + expert * t.restBytes))
	{
		s.failed++;
		return false;
	}
	JoinRows(s.base + t.base + expert * t.baseBytes, page.data, t.rows * t.cols / 32, buffer);
	s.pieces++;
	s.bytes += t.restBytes;
	return true;
}

inline void CloseSplit()
{
	SplitStore& s = GetSplit();
	if (s.base)
		munmap((void*)s.base, s.baseSize);
	if (s.rest >= 0)
		close(s.rest);
	s.base = nullptr;
	s.rest = -1;
	s.tensors.clear();
	s.held = s.baseSize = 0;
	s.pieces = s.bytes = s.failed = 0;
}

// Writes both files. Every expert is joined again and compared before the files get their names.
inline bool WriteSplit(const Model& model, const std::string& name, std::string& error)
{
	std::vector<const WeightView*> views = ListSplitViews(model);
	if (views.empty())
		return error = "no Q8_0 experts to cut", false;
	std::vector<SplitTensor> table;
	uint64_t head = RoundPage(SPLIT_HEAD + views.size() * sizeof(SplitTensor)), base = head, rest = 0;
	for (const WeightView* w : views)
	{
		SplitTensor t = MeasureSplit(*w);
		t.base = base;
		t.rest = rest;
		base += t.baseBytes * t.experts;
		rest += t.restBytes * t.experts;
		table.push_back(t);
	}
	std::string names[2] = { name + ".base", name + ".rest" };
	FILE* files[2] = { fopen((names[0] + ".part").c_str(), "wb"), fopen((names[1] + ".part").c_str(), "wb") };
	bool good = files[0] && files[1];
	if (good)
	{
		std::vector<uint8_t> first(head, 0);
		uint64_t count = table.size(), key = GetSplitKey(model);
		memcpy(first.data(), SPLIT_MAGIC, 8);
		memcpy(first.data() + 8, &count, 8);
		memcpy(first.data() + 16, &key, 8);
		memcpy(first.data() + SPLIT_HEAD, table.data(), count * sizeof(SplitTensor));
		good = fwrite(first.data(), 1, head, files[0]) == head;
	}
	for (size_t i = 0; good && i < views.size(); i++)
	{
		const WeightView& w = *views[i];
		uint64_t bytes = w.rows * w.rowBytes, blocks = w.rows * w.cols / 32;
		std::vector<uint8_t> high(table[i].baseBytes), low(table[i].restBytes, 0), again(bytes);
		for (uint32_t e = 0; good && e < w.experts; e++)
		{
			const uint8_t* whole = GetWeightRow(w, e, 0);
			CutRows(whole, blocks, high.data(), low.data());
			JoinRows(high.data(), low.data(), blocks, again.data());
			if (memcmp(again.data(), whole, bytes) != 0)
			{
				error = w.tensor + ": the way back is not exact";
				good = false;
				break;
			}
			good = fwrite(high.data(), 1, high.size(), files[0]) == high.size() && fwrite(low.data(), 1, low.size(), files[1]) == low.size();
		}
	}
	for (FILE* file : files)
		if (file && fclose(file) != 0)
			good = false;
	for (const std::string& file : names)
		if (good)
			good = rename((file + ".part").c_str(), file.c_str()) == 0;
		else
			remove((file + ".part").c_str());
	if (!good && error.empty())
		error = "cannot write " + name;
	return good;
}

// Uses the cut experts of the first layers that fit in `most` bytes of base (0: all). The other layers are read whole.
inline bool OpenSplit(const Model& model, const std::string& name, uint64_t most, std::string& error)
{
	CloseSplit();
	SplitStore& s = GetSplit();
	error.clear();
	int file = open((name + ".base").c_str(), O_RDONLY | O_CLOEXEC);
	struct stat info = {}, restInfo = {};
	uint8_t first[SPLIT_HEAD] = {};
	uint64_t count = 0, key = 0;
	std::vector<const WeightView*> views = ListSplitViews(model);
	bool good = file >= 0 && fstat(file, &info) == 0 && pread(file, first, SPLIT_HEAD, 0) == (ssize_t)SPLIT_HEAD && memcmp(first, SPLIT_MAGIC, 7) == 0;
	memcpy(&count, first + 8, 8);
	memcpy(&key, first + 16, 8);
	if (good && first[7] != SPLIT_MAGIC[7])
		error = name + " was made by another version of dq_split: cut the model again";
	else if (good && key != GetSplitKey(model))
		error = name + " was cut from another file (the name, the size or the time of the model changed): cut the model again";
	good = good && error.empty();
	std::vector<SplitTensor> table(views.size());
	good = good && count == views.size() && !views.empty() && pread(file, table.data(), count * sizeof(SplitTensor), SPLIT_HEAD) == (ssize_t)(count * sizeof(SplitTensor));
	s.rest = open((name + ".rest").c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
	if (s.rest < 0) // Some file systems do not read around the memory of the system.
		s.rest = open((name + ".rest").c_str(), O_RDONLY | O_CLOEXEC);
	good = good && s.rest >= 0 && fstat(s.rest, &restInfo) == 0;
	uint64_t use = 0, end = 0;
	for (size_t i = 0; good && i < views.size(); i++)
	{
		SplitTensor t = MeasureSplit(*views[i]);
		const SplitTensor& f = table[i];
		good = f.cols == t.cols && f.rows == t.rows && f.experts == t.experts && f.source == t.source && f.baseBytes == t.baseBytes && f.restBytes == t.restBytes
			&& f.base + f.baseBytes * f.experts <= (uint64_t)info.st_size && f.rest + f.restBytes * f.experts <= (uint64_t)restInfo.st_size;
	}
	for (const LayerWeights& layer : model.layers) // Whole layers only.
	{
		uint64_t mine = 0;
		std::vector<size_t> places;
		for (size_t i = 0; good && i < views.size(); i++)
			if (views[i] == &layer.expertGate || views[i] == &layer.expertUp || views[i] == &layer.expertDown)
			{
				places.push_back(i);
				mine += table[i].baseBytes * table[i].experts;
			}
		if (!good || (most && use + mine > most))
			break;
		use += mine;
		for (size_t i : places)
		{
			const GgufTensor* tensor = FindTensor(model.file, views[i]->tensor);
			if (tensor && !tensor->edited)
				s.tensors[views[i]->data] = table[i];
			end = std::max(end, table[i].base + table[i].baseBytes * table[i].experts);
		}
	}
	if (good && s.tensors.empty())
	{
		error = "no layer fits in the memory given";
		good = false;
	}
	if (good)
	{
		// Shared with other programs that use the same base. Read now, and kept if the system allows it.
		void* view = mmap(nullptr, end, PROT_READ, MAP_SHARED | MAP_POPULATE, file, 0);
		good = view != MAP_FAILED;
		if (good)
		{
			s.base = (const uint8_t*)view;
			s.baseSize = end;
			s.held = use;
			mlock(view, end);
		}
	}
	if (file >= 0)
		close(file);
	// Besides the key, some experts all over the model must come back as the file has them.
	std::vector<const WeightView*> cut;
	for (const WeightView* w : views)
		if (s.tensors.count(w->data))
			cut.push_back(w);
	for (uint32_t i = 0; good && i < SPLIT_SAMPLES; i++)
	{
		const WeightView& w = *cut[(size_t)i * cut.size() / SPLIT_SAMPLES];
		uint32_t expert = (uint32_t)((i * 2654435761u) % w.experts);
		uint64_t row = (i * 40503u) % w.rows;
		std::vector<uint8_t> whole(w.rows * w.rowBytes);
		if (!ReadSplit(w, expert, whole.data()) || memcmp(whole.data() + row * w.rowBytes, GetWeightRow(w, expert, row), w.rowBytes) != 0)
			good = false;
	}
	if (!good)
	{
		if (error.empty())
			error = name + " was not made from this model";
		CloseSplit();
		return false;
	}
	s.pieces = s.bytes = 0;
	return true;
}
#else
inline bool ReadSplit(const WeightView&, uint32_t, uint8_t*) { return false; }
#endif
