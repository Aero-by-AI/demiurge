#pragma once
// The routed experts of one layer, straight from the disk into a few buffers used again and
// again. The router says which experts the whole block needs before the first product, only
// those are multiplied, each one read once, and none stays in memory.
//
// GuessExperts goes ahead of the router: experts the layer will probably need are read while the
// layer before still works. SetRoute then drops the ones nobody asked for and adds the missing
// ones. A wrong guess costs disk, never the result.
//
// With little memory the stream works with fewer buffers, one expert at the least. With none OpenLayer says so, and the
// layer is read the other way (RunExpertsBlock).
//
// g_streamTake: another place that may have a piece, asked before the disk (ExpertPlan.h: the card).
// Empty, every piece comes from the disk, as before.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "ModelBind.h"
#include "Split.h"

inline uint32_t g_streamFrom = 64;      // Tokens in a block that make it read this way.
inline uint32_t g_streamSlots = 96;     // Experts in memory at a time, at most.
constexpr uint32_t STREAM_GROUP = 8;    // Experts multiplied together, at most.
inline uint32_t g_streamReaders = 16;   // Reads waiting for the disk at a time. More than 16 slow this SSD down.
constexpr uint64_t DISK_PAGE = 4096;
inline std::atomic<uint32_t> g_streamReading{ 0 }; // Pieces the streams are reading from the disk now, all of them. While there is one, who fills the homes of the experts leaves the disk alone (ExpertPlan.h).
// True: `buffer` has the bytes the file has for this piece of this expert, and the disk is not read. Never asked for a tensor edited in memory.
inline std::atomic<bool (*)(const WeightView& w, uint32_t layer, uint32_t expert, int piece, uint8_t* buffer)> g_streamTake{ nullptr };
inline std::atomic<void (*)(double ms)> g_streamTell{ nullptr }; // Hears how long the disk took with each piece.

struct StreamEntry
{
	uint32_t expert = 0;
	int32_t slot = -1;   // Its buffers.
	uint8_t started = 0; // Pieces: gate, up, down.
	uint8_t done = 0;
	bool wanted = true;
	bool taken = false;
	const uint8_t* data[3] = {};
};

struct ExpertStream
{
	const GgufFile* file = nullptr;
	const WeightView* views[3] = {}; // gate, up, down
	bool mapped[3] = {};             // Edited in memory: the file no longer has these bytes.
	std::deque<StreamEntry> entries; // Of this layer. A deque: the readers keep pointers.
	std::vector<uint8_t*> buffers;   // [slots * 3]
	std::vector<int32_t> free;       // Slots.
	uint64_t bufferBytes = 0;
	uint32_t busy = 0;               // Pieces being read.
	uint32_t layer = UINT32_MAX;     // Of the entries.
	uint64_t guessed = 0, right = 0; // Experts read ahead of the router, and the ones it asked for.
	bool stop = false;
	bool told = false;               // That the memory was little.
	std::mutex lock;
	std::condition_variable room, ready;
	std::vector<std::thread> readers;
};

// The bytes of one expert of one tensor, somewhere inside `buffer`.
inline const uint8_t* ReadPiece(const MappedFile& file, const WeightView& w, uint32_t expert, bool mapped, uint8_t* buffer)
{
	if (!mapped && ReadSplit(w, expert, buffer)) // High bits in memory, low bits from the disk.
		return buffer;
	uint64_t bytes = w.rows * w.rowBytes;
	const uint8_t* source = GetWeightRow(w, expert, 0);
#ifdef __linux__
	if (!mapped && file.direct >= 0)
	{
		uint64_t offset = (uint64_t)(source - file.data), skip = offset % DISK_PAGE;
		uint64_t first = offset - skip, wanted = skip + bytes, got = 0;
		while (got < wanted)
		{
			// Whole pages; only the end of the file gives less.
			ssize_t part = pread(file.direct, buffer + got, (wanted - got + DISK_PAGE - 1) / DISK_PAGE * DISK_PAGE, (off_t)(first + got));
			if (part <= 0 || (part % DISK_PAGE != 0 && got + part < wanted))
				break;
			got += (uint64_t)part;
		}
		if (got >= wanted)
			return buffer + skip;
	}
#endif
	memcpy(buffer, source, bytes);
	return buffer;
}

// The next piece to read, or nothing yet. Under the lock.
inline StreamEntry* FindPiece(ExpertStream& s)
{
	for (StreamEntry& entry : s.entries)
	{
		if (!entry.wanted || entry.started == 3)
			continue;
		if (entry.slot < 0)
		{
			if (s.free.empty())
				return nullptr;
			entry.slot = s.free.back();
			s.free.pop_back();
		}
		return &entry;
	}
	return nullptr;
}

inline void FreeEntry(ExpertStream& s, StreamEntry& entry)
{
	if (entry.slot >= 0)
		s.free.push_back(entry.slot);
	entry.slot = -1;
}

inline void RunReader(ExpertStream& s)
{
	std::unique_lock<std::mutex> hold(s.lock);
	for (;;)
	{
		StreamEntry* entry = nullptr;
		s.room.wait(hold, [&] { return s.stop || (entry = FindPiece(s)); });
		if (s.stop)
			return;
		int view = entry->started++;
		s.busy++;
		const WeightView& w = *s.views[view];
		uint8_t* buffer = s.buffers[(size_t)entry->slot * 3 + view];
		uint32_t expert = entry->expert;
		bool mapped = s.mapped[view];
		const MappedFile& file = s.file->shards[w.shard];
		uint32_t layer = s.layer;
		hold.unlock();
		const uint8_t* data = buffer;
		auto take = mapped ? nullptr : g_streamTake.load();
		if (!take || !take(w, layer, expert, view, buffer))
		{
			auto start = std::chrono::steady_clock::now();
			g_streamReading++;
			data = ReadPiece(file, w, expert, mapped, buffer);
			g_streamReading--;
			if (auto tell = mapped ? nullptr : g_streamTell.load())
				tell(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
		}
		hold.lock();
		s.busy--;
		entry->data[view] = data;
		entry->done++;
		if (!entry->wanted && entry->done == entry->started)
		{
			FreeEntry(s, *entry);
			s.room.notify_all();
		}
		s.ready.notify_all();
	}
}

inline void CloseStream(ExpertStream& s)
{
	{
		std::lock_guard<std::mutex> hold(s.lock);
		s.stop = true;
	}
	s.room.notify_all();
	for (std::thread& reader : s.readers)
		reader.join();
	s.readers.clear();
	for (uint8_t* buffer : s.buffers)
		free(buffer);
	s.buffers.clear();
	s.free.clear();
	s.entries.clear();
	s.bufferBytes = 0;
	s.layer = UINT32_MAX; // Opened again, it starts from nothing.
	s.stop = false;
}

// Under the lock, with no entry left: room for g_streamSlots experts of `bytes` a piece, or for as many as the memory gives.
// What there is stays while it is large enough, and only what lacks is asked for: with little memory every layer asks again.
// A slot is handed out only with its three buffers. False: not even one.
inline bool MakeStreamRoom(ExpertStream& s, uint64_t bytes)
{
	if (bytes > s.bufferBytes)
	{
		for (uint8_t* buffer : s.buffers)
			free(buffer);
		s.buffers.clear();
		s.free.clear();
		s.bufferBytes = bytes;
	}
	while (s.buffers.size() < (size_t)g_streamSlots * 3)
	{
		uint8_t* three[3] = {};
		bool good = true;
		for (uint8_t*& buffer : three)
			good = good && (buffer = (uint8_t*)aligned_alloc(DISK_PAGE, s.bufferBytes));
		if (!good)
		{
			for (uint8_t* buffer : three)
				free(buffer);
			break;
		}
		s.free.push_back((int32_t)(s.buffers.size() / 3));
		s.buffers.insert(s.buffers.end(), three, three + 3);
	}
	if (s.free.size() < g_streamSlots && !s.told)
		fprintf(stderr, "little memory: the question is read with room for %zu experts at a time, not %u\n", s.free.size(), g_streamSlots);
	s.told = s.told || s.free.size() < g_streamSlots;
	return !s.buffers.empty();
}

// Points the stream at a layer. The one before has nothing left to read. False: no memory for the buffers, and the stream is at no layer.
inline bool OpenLayer(ExpertStream& s, const GgufFile& file, uint32_t layer, const WeightView& gate, const WeightView& up, const WeightView& down)
{
	std::unique_lock<std::mutex> hold(s.lock);
	s.ready.wait(hold, [&] { return s.busy == 0; });
	for (StreamEntry& entry : s.entries)
		FreeEntry(s, entry);
	s.entries.clear();
	s.file = &file;
	s.layer = layer;
	s.views[0] = &gate;
	s.views[1] = &up;
	s.views[2] = &down;
	uint64_t most = 0;
	for (int v = 0; v < 3; v++)
	{
		const GgufTensor* tensor = FindTensor(file, s.views[v]->tensor);
		s.mapped[v] = !tensor || tensor->edited;
		most = std::max(most, s.views[v]->rows * s.views[v]->rowBytes);
	}
	most = (most / DISK_PAGE + 2) * DISK_PAGE;
	if ((most > s.bufferBytes || s.buffers.size() < (size_t)g_streamSlots * 3) && !MakeStreamRoom(s, most))
	{
		s.layer = UINT32_MAX;
		return false;
	}
	if (s.readers.empty())
		for (uint32_t i = 0; i < g_streamReaders; i++)
			s.readers.emplace_back([&s] { RunReader(s); });
	return true;
}

// Experts the open layer will probably need, the surest first. Never more than the buffers hold,
// and read in the order of the file.
inline void GuessExperts(ExpertStream& s, std::vector<uint32_t> experts)
{
	experts.resize(std::min<size_t>(experts.size(), s.buffers.size() / 3));
	std::sort(experts.begin(), experts.end());
	{
		std::lock_guard<std::mutex> hold(s.lock);
		for (uint32_t e : experts)
		{
			s.entries.emplace_back();
			s.entries.back().expert = e;
		}
	}
	s.room.notify_all();
}

// The experts the open layer really needs.
inline void SetRoute(ExpertStream& s, const std::vector<uint32_t>& needed, uint32_t experts)
{
	{
		std::lock_guard<std::mutex> hold(s.lock);
		std::vector<uint8_t> missing(experts, 0);
		for (uint32_t e : needed)
			missing[e] = 1;
		for (StreamEntry& entry : s.entries)
		{
			entry.wanted = missing[entry.expert] && entry.started > 0;
			s.guessed += entry.started > 0;
			s.right += entry.wanted;
			if (entry.wanted)
				missing[entry.expert] = 0;
			else if (entry.done == entry.started)
				FreeEntry(s, entry);
		}
		for (uint32_t e : needed)
			if (missing[e])
			{
				s.entries.emplace_back();
				s.entries.back().expert = e;
			}
	}
	s.room.notify_all();
}

// Waits for some of the experts of the route, in whatever order they came. Empty: all were given.
inline std::vector<StreamEntry*> TakeExperts(ExpertStream& s)
{
	std::vector<StreamEntry*> list;
	std::unique_lock<std::mutex> hold(s.lock);
	s.ready.wait(hold, [&]
	{
		bool left = false;
		for (StreamEntry& entry : s.entries)
		{
			if (!entry.wanted || entry.taken)
				continue;
			left = true;
			if (entry.done == 3 && list.size() < STREAM_GROUP)
			{
				entry.taken = true;
				list.push_back(&entry);
			}
		}
		return !left || !list.empty();
	});
	return list;
}

inline void ReleaseExperts(ExpertStream& s, const std::vector<StreamEntry*>& list)
{
	{
		std::lock_guard<std::mutex> hold(s.lock);
		for (StreamEntry* entry : list)
			FreeEntry(s, *entry);
	}
	s.room.notify_all();
}
