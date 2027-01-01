// The experts that go to the card and come back, with a card made of common memory that is slow and fails now and then:
// every expert handed to the engine has to have the bytes of the file.
#include <cstdio>
#include <random>

#include "../src/ExpertCache.h"

static std::atomic<uint64_t> g_calls{ 0 };
static uint64_t g_failEach = 0;

static bool Fails()
{
	uint64_t n = ++g_calls;
	if (n % 7 == 0)
		std::this_thread::sleep_for(std::chrono::microseconds(n % 90));
	return g_failEach && n % g_failEach == 0;
}

int main(int argc, char** argv)
{
	g_failEach = argc > 1 ? atoi(argv[1]) : 0;
	const uint32_t LAYERS = 6, EXPERTS = 40, USED = 4, TOKENS = argc > 2 ? atoi(argv[2]) : 3000;
	const uint64_t ROWS = 8, ROW_BYTES = 544, PIECE = ROWS * ROW_BYTES;
	CardLink& link = GetCardLink();
	link.setContext = [](void*) { return 0; };
	link.allocate = [](CardAddress* to, size_t bytes) { *to = (CardAddress)(uintptr_t)malloc(bytes); return *to ? 0 : 2; };
	link.copyIn = [](CardAddress to, const void* from, size_t bytes) { if (Fails()) return 1; memcpy((void*)(uintptr_t)to, from, bytes); return 0; };
	link.copyOut = [](void* to, CardAddress from, size_t bytes) { if (Fails()) { memset(to, 0xee, bytes / 2); return 1; } memcpy(to, (const void*)(uintptr_t)from, bytes); return 0; };
	link.open = true;

	std::mt19937 draw(5);
	std::vector<std::vector<uint8_t>> bytes(LAYERS * 3, std::vector<uint8_t>(EXPERTS * PIECE));
	std::vector<WeightView> views(LAYERS * 3);
	GgufFile file;
	file.shards.resize(1);
	ExpertCache& s = GetExpertCache();
	for (uint32_t i = 0; i < LAYERS * 3; i++)
	{
		for (uint8_t& b : bytes[i])
			b = (uint8_t)draw();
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
	s.entries.resize(40);
	s.closed.assign(40, 0);
	s.written.assign(40, 0);
	s.open = 40;
	s.slotBytes = 3 * s.pieceBytes;
	s.offsets.assign(LAYERS, { 0, s.pieceBytes, 2 * s.pieceBytes });
	s.memory = (uint8_t*)aligned_alloc(DISK_PAGE, s.entries.size() * 3 * s.pieceBytes);
	s.place.assign(LAYERS * EXPERTS, -1);
	s.guesses = 6;
	s.countOnce = s.firstReady = s.inOrder = getenv("FIXED") != nullptr;
	if (!OpenCardStore(70 * 3 * PIECE, PIECE, s.place.size()))
		return puts("no store"), 1;
	for (int i = 0; i < 4; i++)
		std::thread([&s] { RunCacheReader(s); }).detach();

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
	uint64_t checked = 0, wrong = 0;
	std::vector<uint32_t> needed = pick(USED);
	for (uint32_t t = 0; t < TOKENS; t++)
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
					for (int v = 0; v < 3; v++, checked++)
						wrong += memcmp(s.entries[places[i]].data[v], bytes[l * 3 + v].data() + needed[i] * PIECE, PIECE) != 0;
			needed = next;
		}
	std::this_thread::sleep_for(std::chrono::milliseconds(300));
	std::lock_guard<std::mutex> hold(s.lock);
	CardStore& card = GetCardStore();
	uint64_t pins = 0, lost = 0;
	for (size_t i = 0; i < card.slots.size(); i++)
	{
		pins += card.slots[i].pins;
		lost += card.slots[i].key >= 0 && (card.place[card.slots[i].key] != (int32_t)i || card.slots[i].ended != 3);
	}
	printf("pieces checked %llu, wrong %llu; experts from the card %llu, copies in %llu, out %llu, failed %llu; left pinned %llu, slots out of place %llu\n", (unsigned long long)checked, (unsigned long long)wrong,
		(unsigned long long)s.fromCard, (unsigned long long)card.saves, (unsigned long long)card.loads, (unsigned long long)card.failures, (unsigned long long)pins, (unsigned long long)lost);
	fflush(stdout);
	_Exit(wrong || pins || lost || !s.fromCard);
}
