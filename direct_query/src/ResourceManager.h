#pragma once
// What the machine has for the engine, looked at while it runs. For now the memory alone: how large the cache of experts
// may be, so that the system keeps a reserve free. Another program opens and the cache gives memory back; it closes and
// the cache grows again. Nothing here changes a result: the cache only holds bytes of the file.
//
// Off until OpenResources. The rules are plain functions, with no machine in them: tests/test_resources.cpp.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "ExpertCache.h"

struct MachineMemory
{
	bool known = false;
	uint64_t available = 0; // Bytes a program can take without swap, by the system; less when the group of the process has a limit.
	uint64_t total = 0;
	bool stallKnown = false;
	uint64_t stalled = 0; // Microseconds, since the machine started, in which some task waited for memory.
};

inline bool ReadFileText(const char* name, std::string& text)
{
	text.clear();
	FILE* file = fopen(name, "r");
	if (!file)
		return false;
	char buffer[4096];
	for (size_t got; (got = fread(buffer, 1, sizeof buffer, file)) > 0;)
		text.append(buffer, got);
	fclose(file);
	return true;
}

// The number after `name` in a text of /proc; false when it is not there.
inline bool FindNumber(const std::string& text, const char* name, uint64_t& value)
{
	size_t at = text.find(name);
	if (at == std::string::npos)
		return false;
	at += strlen(name);
	while (at < text.size() && (text[at] == ' ' || text[at] == '\t'))
		at++;
	if (at >= text.size() || text[at] < '0' || text[at] > '9')
		return false;
	value = strtoull(text.c_str() + at, nullptr, 10);
	return true;
}

inline MachineMemory ReadMachineMemory()
{
	MachineMemory now;
#ifdef __linux__
	std::string text;
	uint64_t value = 0;
	if (ReadFileText("/proc/meminfo", text) && FindNumber(text, "MemAvailable:", value))
	{
		now.available = value << 10;
		now.known = true;
		if (FindNumber(text, "MemTotal:", value))
			now.total = value << 10;
	}
	// A box with a limit of its own (cgroup v2): what is left of it, when that is less.
	if (now.known && ReadFileText("/proc/self/cgroup", text) && text.rfind("0::", 0) == 0)
	{
		std::string group = "/sys/fs/cgroup" + text.substr(3, text.find('\n') - 3);
		uint64_t most = 0, used = 0;
		std::string one;
		if (ReadFileText((group + "/memory.max").c_str(), one) && FindNumber(one, "", most) && ReadFileText((group + "/memory.current").c_str(), one) && FindNumber(one, "", used))
		{
			// The pages of files the box holds count as used, and the system drops them when asked.
			uint64_t resting = 0, active = 0;
			if (ReadFileText((group + "/memory.stat").c_str(), one))
			{
				FindNumber(one, "inactive_file ", resting);
				FindNumber(one, "\nactive_file ", active);
			}
			used = used > resting + active ? used - resting - active : 0;
			now.available = std::min(now.available, most > used ? most - used : 0);
		}
	}
	if (ReadFileText("/proc/pressure/memory", text))
	{
		size_t some = text.find("some");
		if (some != std::string::npos && FindNumber(text.substr(some, text.find('\n', some) - some), "total=", value))
		{
			now.stalled = value;
			now.stallKnown = true;
		}
	}
#endif
	return now;
}

// Choices to start with, not measured: the reserve is near the least that was free in the long readings of the notebook
// (838 to 844 MiB); the others are of the design.
struct MemoryRules
{
	uint64_t reserve = 768ull << 20;   // Bytes the system keeps free.
	uint64_t step = 512ull << 20;      // Free bytes over the reserve before the cache grows.
	uint64_t start = 1600000000;       // Bytes left free when the cache is opened: the first question takes memory that is not there yet.
	double calm = 10;                  // Seconds with room to spare before it grows.
	double stall = 0.05;               // Share of the time waited for memory that makes it shrink.
};

// Bytes of cache to open with: what is free, less the weights still to be held and the spare of the start.
inline uint64_t PlanCacheStart(uint64_t available, uint64_t toHold, uint64_t most, const MemoryRules& rules)
{
	uint64_t taken = toHold + rules.start;
	return std::min(most, available > taken ? available - taken : 0);
}

// One look at the memory: the rooms the cache should have. `open` and `filled`: rooms open and written now; `calm`: seconds
// with room to spare, kept between looks; `stall`: share of the time since the last look in which a task waited for memory.
inline uint32_t PlanCacheRooms(uint32_t open, uint32_t filled, uint32_t least, uint32_t most, uint64_t roomBytes, uint64_t available, double stall, double seconds, double& calm, const MemoryRules& rules)
{
	uint64_t promised = (uint64_t)(open > filled ? open - filled : 0) * roomBytes; // Open and not written: it will be taken.
	uint64_t free = available > promised ? available - promised : 0;
	if (free < rules.reserve)
	{
		calm = 0;
		uint64_t close = (rules.reserve - free + roomBytes - 1) / roomBytes;
		return (uint32_t)std::max<uint64_t>(least, open > close ? open - close : 0);
	}
	if (stall > rules.stall)
	{
		calm = 0;
		uint32_t close = std::max<uint32_t>(1, open / 16);
		return std::max(least, open > close ? open - close : 0);
	}
	calm += seconds;
	if (open >= most || calm < rules.calm || free < rules.reserve + rules.step)
		return std::min(open, most);
	calm = 0;
	uint64_t grow = std::max<uint64_t>(1, (free - rules.reserve - rules.step / 2) / roomBytes / 2); // Half of what is over, in case others want it too.
	return (uint32_t)std::min<uint64_t>(most, open + grow);
}

struct Resources
{
	bool open = false;
	MemoryRules rules;
	double each = 0.5; // Seconds between looks.
	std::atomic<uint64_t> looks{ 0 }, available{ 0 }, lowest{ UINT64_MAX };
	std::atomic<uint32_t> wanted{ 0 };
};

// Never destroyed: its thread looks until the program ends.
inline Resources& GetResources()
{
	static Resources* resources = new Resources;
	return *resources;
}

inline void RunResources(Resources& s, ExpertCache& cache)
{
	double calm = 0;
	MachineMemory before = ReadMachineMemory();
	auto previous = std::chrono::steady_clock::now();
	for (;;)
	{
		std::this_thread::sleep_for(std::chrono::duration<double>(s.each));
		MachineMemory now = ReadMachineMemory();
		if (!now.known)
			continue;
		auto measured = std::chrono::steady_clock::now();
		double elapsed = std::chrono::duration<double>(measured - previous).count();
		double stall = elapsed > 0 && now.stallKnown && before.stallKnown && now.stalled >= before.stalled
			? (now.stalled - before.stalled) / (elapsed * 1e6) : 0;
		previous = measured;
		before = now;
		uint32_t open = 0, filled = 0;
		{
			std::lock_guard<std::mutex> hold(cache.lock);
			open = cache.open;
			filled = cache.filled;
		}
		uint32_t want = PlanCacheRooms(open, filled, cache.least, (uint32_t)cache.entries.size(), cache.slotBytes, now.available, stall, elapsed, calm, s.rules);
		if (want != open)
			FitExpertCache(cache, want);
		s.wanted = want;
		s.available = now.available;
		s.lowest = std::min(s.lowest.load(), now.available);
		s.looks++;
	}
}

// After OpenExpertCache with room to grow. False: the system does not tell its memory, and the cache stays as it is.
inline bool OpenResources(const MemoryRules& rules)
{
	Resources& s = GetResources();
	ExpertCache& cache = GetExpertCache();
	if (s.open || cache.entries.empty() || !ReadMachineMemory().known)
		return s.open;
	s.rules = rules;
	s.open = true;
	std::thread([&s, &cache] { RunResources(s, cache); }).detach();
	return true;
}

// For the panel: one JSON object.
inline std::string WriteResources()
{
	Resources& s = GetResources();
	ExpertCache& cache = GetExpertCache();
	uint32_t open = 0, filled = 0;
	uint64_t closes = 0, opens = 0;
	{
		std::lock_guard<std::mutex> hold(cache.lock);
		open = cache.open;
		filled = cache.filled;
		closes = cache.closes;
		opens = cache.opens;
	}
	auto gb = [](uint64_t bytes) { char text[32]; snprintf(text, sizeof text, "%.3f", bytes / 1e9); return std::string(text); };
	uint64_t lowest = s.lowest.load();
	return "{\"event\":\"resources\",\"cache_gb\":" + gb((uint64_t)open * cache.slotBytes) + ",\"cache_written_gb\":" + gb((uint64_t)filled * cache.slotBytes) + ",\"cache_most_gb\":" + gb(cache.entries.size() * cache.slotBytes)
		+ ",\"free_gb\":" + gb(s.available) + ",\"lowest_free_gb\":" + gb(lowest == UINT64_MAX ? 0 : lowest) + ",\"reserve_gb\":" + gb(s.rules.reserve)
		+ ",\"rooms_closed\":" + std::to_string(closes) + ",\"rooms_opened\":" + std::to_string(opens) + ",\"looks\":" + std::to_string(s.looks.load()) + "}";
}
