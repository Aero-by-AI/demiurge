// The memory rules of ResourceManager.h, with numbers worked out by hand, and the cache of experts while its rooms are
// closed and opened by another thread: every expert handed to the engine has to have the bytes of the file, and a room
// closed has to be empty and given back.
// test_resources        0: all good.
// test_resources 1      control: a room in use loses its memory now and then. It has to end with 1.
#include <cstdio>
#include <random>

#include "../src/ResourceManager.h"

static int g_bad = 0;

static void Check(bool good, const char* what)
{
	if (good)
		return;
	g_bad++;
	printf("WRONG: %s\n", what);
}

static void CheckRules()
{
	const uint64_t MB = 1ull << 20, ROOM = 2 * MB;
	MemoryRules rules; // Reserve 768 MiB, step 512 MiB, calm 10 s, stall 5%.
	double calm = 7;
	// 500 MiB free: 268 lack, 134 rooms of 2 MiB.
	Check(PlanCacheRooms(1000, 1000, 64, 1500, ROOM, 500 * MB, 0, 0.5, calm, rules) == 866 && calm == 0, "below the reserve it closes what lacks");
	// 100 rooms open and not written are 200 MiB already promised: 900 - 200 = 700 free, 68 lack, 34 rooms.
	Check(PlanCacheRooms(1000, 900, 64, 1500, ROOM, 900 * MB, 0, 0.5, calm, rules) == 966, "the rooms not written count as taken");
	Check(PlanCacheRooms(70, 70, 64, 1500, ROOM, 0, 0, 0.5, calm, rules) == 64, "never under the least");
	calm = 7;
	Check(PlanCacheRooms(1000, 1000, 64, 1500, ROOM, 2048 * MB, 0.1, 0.5, calm, rules) == 938 && calm == 0, "tasks waiting for memory: one part in 16 closes");
	calm = 0;
	Check(PlanCacheRooms(1000, 1000, 64, 1500, ROOM, 4096 * MB, 0, 0.5, calm, rules) == 1000 && calm == 0.5, "room to spare, not for long enough: it waits");
	calm = 9.6;
	// (4096 - 768 - 256) / 2 MiB / 2 = 768 rooms more, over the most.
	Check(PlanCacheRooms(1000, 1000, 64, 1500, ROOM, 4096 * MB, 0, 0.5, calm, rules) == 1500 && calm == 0, "after the calm it grows, to the most");
	calm = 9.6;
	// (2048 - 768 - 256) / 2 / 2 = 256.
	Check(PlanCacheRooms(1000, 1000, 64, 1500, ROOM, 2048 * MB, 0, 0.5, calm, rules) == 1256, "it grows by half of what is over");
	calm = 20;
	Check(PlanCacheRooms(1000, 1000, 64, 1500, ROOM, 1200 * MB, 0, 0.5, calm, rules) == 1000, "between the reserve and the step it stays");
	calm = 20;
	Check(PlanCacheRooms(1500, 1500, 64, 1500, ROOM, 8192 * MB, 0, 0.5, calm, rules) == 1500, "at the most it stays");
	// The notebook as measured: 9.713 GB free, 2.2 GB to hold, 5.5 GB at most.
	Check(PlanCacheStart(9713000000, 2200000000, 5500000000, rules) == 5500000000, "start: the most fits");
	Check(PlanCacheStart(5000000000, 2200000000, 5500000000, rules) == 1200000000, "start: what is left");
	Check(PlanCacheStart(3000000000, 2200000000, 5500000000, rules) == 0, "start: nothing is left");
#ifdef __linux__
	MachineMemory now = ReadMachineMemory();
	Check(now.known && now.available > 0 && now.available <= now.total, "the system tells its memory");
	printf("memory of this machine: %.2f GB free of %.2f, time waited for memory %s\n", now.available / 1e9, now.total / 1e9, now.stallKnown ? "told" : "not told");
#endif
}

int main(int argc, char** argv)
{
	bool control = argc > 1 && atoi(argv[1]) > 0;
	CheckRules();
	const uint32_t LAYERS = 6, EXPERTS = 40, USED = 4, ROOMS = 40, LEAST = 10, TOKENS = argc > 2 ? atoi(argv[2]) : 3000;
	const uint64_t ROWS = 8, ROW_BYTES = 544, PIECE = ROWS * ROW_BYTES;
	std::mt19937 draw(5);
	std::vector<std::vector<uint8_t>> bytes(LAYERS * 3, std::vector<uint8_t>(EXPERTS * PIECE));
	std::vector<WeightView> views(LAYERS * 3);
	GgufFile file;
	file.shards.resize(1);
	ExpertCache& s = GetExpertCache();
	for (uint32_t i = 0; i < LAYERS * 3; i++)
	{
		for (uint8_t& b : bytes[i])
			b = (uint8_t)(draw() | 1); // Never zero: a room given back reads as zeros.
		WeightView& w = views[i];
		w.data = bytes[i].data();
		w.type = TYPE_Q8_0;
		w.cols = 512;
		w.rows = ROWS;
		w.experts = EXPERTS;
		w.rowBytes = ROW_BYTES;
		w.shard = 0;
	}
	for (uint32_t l = 0; l < LAYERS; l++)
		s.views.push_back({ &views[l * 3], &views[l * 3 + 1], &views[l * 3 + 2] });
	s.file = &file;
	s.experts = EXPERTS;
	s.pieceBytes = (PIECE / DISK_PAGE + 2) * DISK_PAGE;
	s.entries.resize(ROOMS);
	s.closed.assign(ROOMS, 0);
	s.written.assign(ROOMS, 0);
	s.open = ROOMS;
	s.least = LEAST;
	s.slotBytes = 3 * s.pieceBytes;
	s.offsets.assign(LAYERS, { 0, s.pieceBytes, 2 * s.pieceBytes });
	s.memory = (uint8_t*)aligned_alloc(DISK_PAGE, ROOMS * s.slotBytes);
	s.place.assign(LAYERS * EXPERTS, -1);
	s.guesses = 6;
	for (int i = 0; i < 4; i++)
		std::thread([&s] { RunCacheReader(s); }).detach();

	// The one thread that changes the size, as the one of RunResources does.
	std::atomic<bool> stop{ false }, stopped{ false };
	std::atomic<uint64_t> fits{ 0 };
	std::thread([&]
	{
		std::mt19937 own(9);
		while (!stop)
		{
			FitExpertCache(s, LEAST + own() % (ROOMS - LEAST + 1), 1 + own() % 8);
			fits++;
			if (control && own() % 4 == 0)
			{
				uint32_t at = own() % ROOMS;
				memset(s.memory + (uint64_t)at * s.slotBytes, 0, s.slotBytes); // What giving back a room in use would do.
			}
			std::this_thread::sleep_for(std::chrono::microseconds(own() % 300));
		}
		stopped = true;
	}).detach();

	auto pick = [&](uint32_t count) // Some experts come back more than others.
	{
		std::vector<uint32_t> list;
		while (list.size() < count)
		{
			uint32_t e = std::min(draw() % EXPERTS, draw() % EXPERTS);
			if (std::find(list.begin(), list.end(), e) == list.end())
				list.push_back(e);
		}
		std::sort(list.begin(), list.end());
		return list;
	};
	uint64_t checked = 0, wrong = 0, inClosed = 0;
	std::vector<uint32_t> needed = pick(USED);
	auto run = [&](uint32_t tokens)
	{
		for (uint32_t t = 0; t < tokens; t++)
			for (uint32_t l = 0; l < LAYERS; l++)
			{
				std::vector<int32_t> places = AskExperts(s, l, needed);
				std::vector<uint32_t> left;
				for (uint32_t i = 0; i < needed.size(); i++)
					left.push_back(i);
				std::vector<uint32_t> next = pick(USED), guess = pick(6);
				guess[0] = next[0];
				std::sort(guess.begin(), guess.end());
				guess.erase(std::unique(guess.begin(), guess.end()), guess.end());
				if (l + 1 < LAYERS)
					GuessExperts(s, l + 1, guess, 1);
				while (!left.empty())
					for (uint32_t i : TakeCached(s, places, left))
					{
						for (int v = 0; v < 3; v++, checked++)
							wrong += memcmp(s.entries[places[i]].data[v], bytes[l * 3 + v].data() + needed[i] * PIECE, PIECE) != 0;
						std::lock_guard<std::mutex> hold(s.lock);
						inClosed += s.closed[places[i]];
					}
				needed = next;
			}
	};
	run(TOKENS);
	stop = true;
	while (!stopped)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	std::this_thread::sleep_for(std::chrono::milliseconds(300)); // The guesses still being read end.
	{
		std::lock_guard<std::mutex> hold(s.lock);
		s.ticket++; // Nothing is in use now.
	}
	uint32_t open = ROOMS;
	for (int i = 0; i < 100 && open > LEAST; i++)
		open = FitExpertCache(s, LEAST);
	uint64_t notEmpty = 0, notBack = 0, lost = 0, counted = 0, written = 0;
	{
		std::lock_guard<std::mutex> hold(s.lock);
		for (uint32_t i = 0; i < ROOMS; i++)
		{
			counted += !s.closed[i];
			written += s.written[i];
			if (!s.closed[i])
				continue;
			notEmpty += s.entries[i].key >= 0 || s.written[i];
#ifdef __linux__
			const uint8_t* room = s.memory + (uint64_t)i * s.slotBytes;
			notBack += std::any_of(room, room + s.slotBytes, [](uint8_t b) { return b != 0; });
#endif
		}
		for (size_t key = 0; key < s.place.size(); key++)
			lost += s.place[key] >= 0 && (s.entries[s.place[key]].key != (int32_t)key || s.closed[s.place[key]]);
		Check(open == LEAST && counted == LEAST && s.open == LEAST, "closed down to the least");
		Check(written == s.filled, "the count of rooms written");
	}
	uint64_t closes = s.closes, opens = s.opens;
	Check(FitExpertCache(s, ROOMS) == ROOMS, "all the rooms open again");
	run(200);
	printf("pieces checked %llu, wrong %llu, handed from a closed room %llu; sizes set %llu, rooms closed %llu, opened %llu; closed rooms not empty %llu, not given back %llu, experts out of place %llu; other checks wrong %d\n",
		(unsigned long long)checked, (unsigned long long)wrong, (unsigned long long)inClosed, (unsigned long long)fits.load(), (unsigned long long)closes, (unsigned long long)opens,
		(unsigned long long)notEmpty, (unsigned long long)notBack, (unsigned long long)lost, g_bad);
	fflush(stdout);
	_Exit(wrong || inClosed || notEmpty || notBack || lost || g_bad || !closes || !opens);
}
