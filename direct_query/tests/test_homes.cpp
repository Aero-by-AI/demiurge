// Where the experts live (ExpertPlan.h): the rule with numbers worked out by hand, and the fillers at work with a card made
// of common memory while a made-up engine asks for experts. Every expert handed over has to have the bytes of the file,
// and in the end every expert has to be where the plan said. Between the answers a question is read as the engine reads
// it (ExpertStream.h): its pieces come from the card when the whole expert is there, and have the bytes of the file too.
// test_homes rules      the choice alone.
// test_homes card       all on the card: once every expert is there, no piece comes from the disk.
// test_homes part       a card with room for some: the store stops where the reserve of the card says.
// test_homes memory     all in memory: once every expert is there, no layer finds one missing.
// test_homes slow       a card that hands back late is left.
// test_homes fail       copies that fail now and then.
// test_homes card 1     control: the card changes a byte now and then on the way in. It has to end with 1.
#include <cstdio>
#include <functional>
#include <random>
#include <unordered_map>

#include "../src/ExpertPlan.h"

static int g_bad = 0;
static std::atomic<uint64_t> g_calls{ 0 }, g_taken{ 0 };
static uint64_t g_failEach = 0, g_total = 0;
static bool g_control = false, g_corrupt = false;
static int g_slowOut = 0; // Microseconds each copy out of the card takes.
static std::mutex g_sizesLock;
static std::unordered_map<CardAddress, size_t> g_sizes;

static void Check(bool good, const char* what)
{
	if (good)
		return;
	g_bad++;
	printf("WRONG: %s\n", what);
}

static void CheckRules()
{
	const uint64_t GB = 1000000000;
	// A Ryzen AI Max+ 395 as it was measured: a piece takes 1.36 ms from the disk, 0.15 ms from the card and
	// 0.03 ms to it; 10240 experts of 3342336 bytes, rooms of 3366912; 55.21 GB free on the card; a cache of 10 GB.
	Check(FindMiddle({}) == 0 && FindMiddle({9, 1, 5}) == 5 && FindMiddle({9, 1, 5, 3}) == 4, "median of probe samples");
	HomeTimes fast;
	fast.disk = fast.card = true;
	fast.diskMs = 1.36;
	fast.cardInMs = 0.03;
	fast.cardOutMs = 0.15;
	HomeRoom whole;
	whole.experts = 10240;
	whole.roomBytes = 3366912;
	whole.slotBytes = 3342336;
	whole.memoryBytes = 10 * GB;
	whole.cardFree = 55210000000;
	whole.cardReserve = 2 * GB;
	HomePlan plan = PlanExpertHomes(whole, fast);
	// 10e9 / 3366912 = 2970.08; (55.21 - 2) GB / 3342336 = 15920 slots, more than the experts.
	Check(plan.mode == HOME_ALL_CARD && plan.cardSlots == 10240 && plan.memoryRooms == 2970, "the machine as measured: all on the card");
	HomeRoom room = whole;
	room.cardFree = 30 * GB; // 28e9 / 3342336 = 8377.37.
	plan = PlanExpertHomes(room, fast);
	Check(plan.mode == HOME_PART && plan.cardSlots == 8377, "a card with less room: part");
	room = whole;
	room.cardMost = 8 * GB; // 8e9 / 3342336 = 2393.5.
	plan = PlanExpertHomes(room, fast);
	Check(plan.mode == HOME_PART && plan.cardSlots == 2393, "the most given for the card is kept");
	room.cardMost = 0;
	plan = PlanExpertHomes(room, fast);
	Check(plan.mode == HOME_PART && plan.cardSlots == 0, "nothing allowed on the card: none goes");
	room = whole;
	room.cardReserve = 56 * GB;
	plan = PlanExpertHomes(room, fast);
	Check(plan.mode == HOME_PART && plan.cardSlots == 0, "the free memory of the card is all reserve: none goes");
	room = whole;
	room.cardFree = 0;
	plan = PlanExpertHomes(room, fast);
	Check(plan.mode == HOME_PART && plan.cardSlots == 0 && plan.memoryRooms == 2970, "no card: memory and disk");
	HomeTimes slow = fast;
	slow.cardOutMs = 0.9; // 0.93 against half of 1.36.
	plan = PlanExpertHomes(whole, slow);
	Check(plan.mode == HOME_PART && plan.cardSlots == 0, "a card that does not win by half holds no expert");
	slow.diskMs = 1;
	slow.cardInMs = 0.2;
	slow.cardOutMs = 0.3;
	Check(PlanExpertHomes(whole, slow).cardSlots == 0, "exactly half the time of the disk is not enough");
	slow.cardOutMs = 0.29;
	Check(PlanExpertHomes(whole, slow).mode == HOME_ALL_CARD, "a little under half is enough");
	HomeTimes wrong = fast;
	wrong.card = false;
	plan = PlanExpertHomes(whole, wrong);
	Check(plan.mode == HOME_PART && plan.cardSlots == 0, "a card that gave back a wrong byte holds no expert");
	wrong = fast;
	wrong.disk = false;
	Check(PlanExpertHomes(whole, wrong).cardSlots == 0, "with the disk not timed there is nothing to compare the card with");
	room = whole;
	room.memoryBytes = 10240ull * 3366912;
	plan = PlanExpertHomes(room, slow);
	Check(plan.mode == HOME_ALL_MEMORY && plan.cardSlots == 0 && plan.memoryRooms == 10240, "all fit in memory: the card holds none, however fast");
	room.memoryBytes -= 1;
	Check(PlanExpertHomes(room, fast).mode == HOME_ALL_CARD, "one byte short of all in memory: the card");
	room.experts = 0;
	Check(PlanExpertHomes(room, fast).mode == HOME_PART && PlanExpertHomes(room, fast).cardSlots == 0, "no experts, no plan");
}

int main(int argc, char** argv)
{
	std::string mode = argc > 1 ? argv[1] : "rules";
	g_control = argc > 2 && atoi(argv[2]) > 0;
	if (mode == "rules")
	{
		CheckRules();
		printf("rules of the homes: wrong %d\n", g_bad);
		return g_bad != 0;
	}
	bool toMemory = mode == "memory", part = mode == "part", slow = mode == "slow";
	bool real = argc > 4 && std::string(argv[4]) == "real"; // The card of this machine in place of the one of this test, opened as the engine opens it (CARD_BACKEND).
	if ((!toMemory && !part && !slow && mode != "card" && mode != "fail") || (real && (mode != "card" || g_control)))
		return puts("test_homes rules|card|part|memory|slow|fail [1] [tokens] [real]; real: only with card, and with no control"), 2;
	const uint32_t LAYERS = 6, EXPERTS = 40, USED = 4, KEYS = LAYERS * EXPERTS, ROOMS = toMemory ? KEYS : 40, BLOCK = 32, TOKENS = argc > 3 ? atoi(argv[3]) : 1500;
	const uint64_t ROWS = 8, ROW_BYTES = 544, PIECE = ROWS * ROW_BYTES, SLOT = 3 * PIECE;
	CardLink& link = GetCardLink();
	link.setContext = [](void*) { return 0; };
	link.getFree = [](size_t* left, size_t* whole)
	{
		uint64_t taken = g_taken;
		*whole = g_total;
		*left = g_total > taken ? g_total - taken : 0;
		return 0;
	};
	link.allocate = [](CardAddress* to, size_t bytes)
	{
		*to = (CardAddress)(uintptr_t)malloc(bytes);
		if (!*to)
			return 2;
		std::lock_guard<std::mutex> hold(g_sizesLock);
		g_sizes[*to] = bytes;
		g_taken += bytes;
		return 0;
	};
	link.release = [](CardAddress at)
	{
		std::lock_guard<std::mutex> hold(g_sizesLock);
		g_taken -= g_sizes[at];
		g_sizes.erase(at);
		free((void*)(uintptr_t)at);
		return 0;
	};
	link.copyIn = [](CardAddress to, const void* from, size_t bytes)
	{
		uint64_t n = ++g_calls;
		if (g_failEach && n % g_failEach == 0)
			return 1;
		memcpy((void*)(uintptr_t)to, from, bytes);
		if (g_corrupt || (g_control && n % 5 == 0))
			((uint8_t*)(uintptr_t)to)[bytes / 2] ^= 0x40;
		return 0;
	};
	link.copyOut = [](void* to, CardAddress from, size_t bytes)
	{
		uint64_t n = ++g_calls;
		if (g_slowOut)
			std::this_thread::sleep_for(std::chrono::microseconds(g_slowOut));
		if (g_failEach && n % g_failEach == 0)
		{
			memset(to, 0xee, bytes / 2);
			return 1;
		}
		memcpy(to, (const void*)(uintptr_t)from, bytes);
		return 0;
	};
	link.open = true;
	if (real)
	{
		link = CardLink{};
		std::string error;
		if (!OpenCardLink("", error) || !EnterCard())
			return printf("no card: %s\n", error.c_str()), 3;
	}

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
		w.tensor = "tensor" + std::to_string(i); // In the table of the file: the stream reads as edited what it does not find there.
		file.tensors.emplace_back();
		file.tensors.back().name = w.tensor;
		file.tensorIndex[w.tensor] = i;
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
	s.slotBytes = 3 * s.pieceBytes;
	s.offsets.assign(LAYERS, { 0, s.pieceBytes, 2 * s.pieceBytes });
	s.memory = (uint8_t*)aligned_alloc(DISK_PAGE, s.entries.size() * 3 * s.pieceBytes);
	s.place.assign(KEYS, -1);
	s.guesses = 6;

	// The times of the card and of the disk, with the card of this test: right bytes, and then a byte changed on the way in.
	g_total = real ? GetCardFree() : 1ull << 30;
	if (mode == "card")
	{
		HomeTimes probed = ProbeExpertHomes(s, 12, 0.2);
		Check(probed.disk && probed.card && probed.diskMs >= 0 && probed.cardOutMs >= 0, "the probe times the disk and a card that gives the right bytes");
		if (real)
			printf("the card of this machine: free %.2f GB; a piece of %llu bytes goes in %.4f ms and comes back in %.4f ms\n", g_total / 1e9, (unsigned long long)PIECE, probed.cardInMs, probed.cardOutMs);
		else
		{
			g_corrupt = true;
			probed = ProbeExpertHomes(s, 12, 0);
			g_corrupt = false;
			Check(probed.disk && !probed.card, "the probe sees a card that gives back a wrong byte");
			Check(g_taken == 0, "the probe gives back the memory of the card");
		}
	}

	// The plan, with times made up: the card of this test and its disk are both common memory.
	HomeTimes times;
	times.disk = times.card = true;
	times.diskMs = 1;
	times.cardInMs = times.cardOutMs = 0.01;
	HomeRoom room;
	room.experts = KEYS;
	room.roomBytes = s.slotBytes;
	room.slotBytes = SLOT;
	room.memoryBytes = ROOMS * s.slotBytes;
	if (part)
	{
		// Room for 100 experts over a reserve of one block. The first block is taken at the open: 100 slots are left free.
		// The second and the third find 100 and 68 free, over the 64 of reserve and block; the fourth finds 36 and is not asked for.
		room.cardReserve = BLOCK * SLOT;
		g_total = room.cardReserve + 100 * SLOT;
	}
	room.cardFree = toMemory ? 0 : g_total;
	HomePlan plan = PlanExpertHomes(room, times);
	Check(plan.mode == (toMemory ? HOME_ALL_MEMORY : part ? HOME_PART : HOME_ALL_CARD) && plan.cardSlots == (toMemory ? 0u : part ? 100u : KEYS), "the plan of this test");
	if (plan.cardSlots)
		Check(OpenCardBlocks(PIECE, KEYS, plan.cardSlots, BLOCK, s.lock), "the store of the card opens");
	for (int i = 0; i < 4; i++)
		std::thread([&s] { RunCacheReader(s); }).detach();
	ExpertHomes& homes = GetExpertHomes();
	CardStore& card = GetCardStore();
	if (slow)
		g_slowOut = 300;
	else
		card.choice.cost = homes.question.cost = 0; // The two sides are common memory: their times here say nothing, and the card is never left.
	if (mode == "fail")
		g_failEach = 13;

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
	// A question: for each layer some experts guessed, then the route, and every piece handed over against the file.
	// `from`: the tensors the layers are read from; `right`: the bytes they have to give.
	ExpertStream stream;
	uint64_t asked = 0, askedWrong = 0;
	auto ask = [&](uint32_t rounds, uint32_t first, uint32_t last, const std::vector<WeightView>& from, const std::vector<std::vector<uint8_t>>& right)
	{
		for (uint32_t r = 0; r < rounds; r++)
			for (uint32_t l = first; l < last; l++)
			{
				OpenLayer(stream, file, l, from[l * 3], from[l * 3 + 1], from[l * 3 + 2]);
				GuessExperts(stream, pick(6));
				SetRoute(stream, pick(12), EXPERTS);
				for (std::vector<StreamEntry*> taken = TakeExperts(stream); !taken.empty(); taken = TakeExperts(stream))
				{
					for (StreamEntry* entry : taken)
						for (int v = 0; v < 3; v++, asked++)
							askedWrong += memcmp(entry->data[v], right[l * 3 + v].data() + entry->expert * PIECE, PIECE) != 0;
					ReleaseExperts(stream, taken);
				}
			}
	};
	// Pieces of the question so far: from the card, and from the disk.
	auto countQuestion = [&](uint64_t& fromCard, uint64_t& fromDisk)
	{
		std::lock_guard<std::mutex> hold(s.lock);
		fromCard = homes.questionCard;
		fromDisk = homes.questionDisk;
	};
	std::vector<uint32_t> needed = pick(USED);
	auto run = [&](uint32_t tokens)
	{
		for (uint32_t t = 0; t < tokens; t++)
		{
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
			if (t % 4 == 3) // The engine stops to think: the readers rest and the fillers work, and go on when it asks again.
				std::this_thread::sleep_for(std::chrono::microseconds(150));
		}
	};
	// Until `over` is true under the lock, for `ms` at most.
	auto settle = [&](const std::function<bool()>& over, int ms)
	{
		for (int i = 0; i < ms; i++)
		{
			{
				std::lock_guard<std::mutex> hold(s.lock);
				if (over())
					return true;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		return false;
	};
	// Pieces the readers took from the disk: all that the choice was told of, less the ones of the open and of the fillers.
	auto countReaderDisk = [&]
	{
		std::lock_guard<std::mutex> hold(s.lock);
		return card.choice.onProcessor - card.choice.window / 4 - 3 * (homes.filled + homes.failed);
	};

	// The homes open with the engine already asking: the fillers work in its pauses, and their experts are asked for meanwhile.
	// For the first quarter a question is being read from the disk (ExpertStream.h): no filler may start meanwhile.
	bool opened = false;
	g_streamReading = 1;
	std::thread opener([&]
	{
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		opened = OpenExpertHomes(plan, times, 3, room.cardReserve);
	});
	run(TOKENS / 4);
	opener.join();
	Check(opened, "the homes open");
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	{
		std::lock_guard<std::mutex> hold(s.lock);
		Check(homes.fillers == 3 && homes.filled + homes.failed == 0 && card.slots.size() <= BLOCK, "while the question is read from the disk no filler starts");
	}
	// The first question finds the card with one block at most, of what left the memory: most of it comes from the disk,
	// and the choice of the question learns how long the disk takes.
	uint64_t firstCard = 0, firstDisk = 0;
	ask(1, 0, LAYERS, views, bytes);
	countQuestion(firstCard, firstDisk);
	if (!toMemory)
		Check(firstDisk >= 3 * (12 * LAYERS - BLOCK), "the first question reads from the disk what the card does not have yet");
	{
		std::lock_guard<std::mutex> hold(s.lock);
		Check(homes.filled + homes.failed == 0, "no filler starts during the first question");
	}
	g_streamReading = 0;
	// Questions and answers take turns while the fillers work: a piece is taken from a slot while others are being written.
	for (uint32_t i = 0; i < 3; i++)
	{
		ask(1, 0, LAYERS, views, bytes);
		run((TOKENS - TOKENS / 4) / 3);
	}
	bool home = settle([&]
	{
		HomeCount count = CountExpertHomes(s, card);
		return toMemory ? count.memory == KEYS : part ? count.freeSlots == 0 && homes.full : mode == "fail" ? count.disk == 0 : count.card == KEYS;
	}, 10000);
	Check(home, toMemory ? "every expert came to memory" : part ? "the store of the card filled and stopped growing" : mode == "fail" ? "every expert has a home out of the disk" : "every expert came to the card");
	uint64_t fromDisk = toMemory ? 0 : countReaderDisk(), misses = 0, fromCard = 0;
	{
		std::lock_guard<std::mutex> hold(s.lock);
		misses = s.misses;
		fromCard = s.fromCard;
	}
	run(TOKENS / 3);
	std::this_thread::sleep_for(std::chrono::milliseconds(300)); // The guesses still being read end.
	if (toMemory)
		Check(s.misses == misses, "with all in memory no layer finds an expert missing");
	else if (mode == "card")
	{
		Check(countReaderDisk() == fromDisk, "with all on the card no piece comes from the disk");
		Check(s.fromCard > fromCard, "the experts come from the card");
	}

	// The question, with every expert at home.
	uint64_t cardBefore = 0, diskBefore = 0, cardNow = 0, diskNow = 0, askedBefore = asked;
	countQuestion(cardBefore, diskBefore);
	ask(slow ? 12 : 4, 0, LAYERS, views, bytes);
	countQuestion(cardNow, diskNow);
	if (toMemory)
		Check(!g_streamTake.load() && cardNow == 0 && diskNow == 0, "with no card the question reads the disk alone, and nobody hears of it");
	else if (mode == "card")
		Check(diskNow == diskBefore && cardNow - cardBefore >= asked - askedBefore, "with all on the card no piece of the question comes from the disk");
	else if (slow)
		Check(homes.question.leaves >= 1 && !homes.question.use && diskNow > diskBefore, "a card that hands back late is left by the question too");
	else
		Check(cardNow > cardBefore && diskNow > diskBefore, part ? "with part on the card the question takes from the card and from the disk" : "a copy that fails sends the question to the disk");
	if (mode == "fail")
		Check(homes.questionFailed > 0, "copies of the question failed");
	if (!toMemory && !slow)
	{
		// A tensor edited in memory: the card has the bytes of the file, so no piece of it comes from there.
		for (int v = 0; v < 3; v++)
			file.tensors[v].edited = true;
		countQuestion(cardBefore, diskBefore);
		askedBefore = asked;
		ask(2, 0, 1, views, bytes);
		countQuestion(cardNow, diskNow);
		Check(asked > askedBefore && cardNow == cardBefore && diskNow == diskBefore, "no piece of a tensor edited in memory comes from the card");
		for (int v = 0; v < 3; v++)
			file.tensors[v].edited = false;
		// The same layers and experts of another tensor, as another model would have: the card has none of its bytes.
		std::vector<std::vector<uint8_t>> otherBytes(LAYERS * 3, std::vector<uint8_t>(EXPERTS * PIECE));
		std::vector<WeightView> others = views;
		for (uint32_t i = 0; i < LAYERS * 3; i++)
		{
			for (uint8_t& b : otherBytes[i])
				b = (uint8_t)draw();
			others[i].data = otherBytes[i].data();
		}
		uint64_t cardAfter = 0, diskAfter = 0;
		askedBefore = asked;
		ask(2, 0, LAYERS, others, otherBytes);
		countQuestion(cardAfter, diskAfter);
		Check(asked > askedBefore && cardAfter == cardNow && diskAfter > diskNow, "no piece of another tensor comes from the card");
	}
	CloseStream(stream);
	CloseExpertHomes();
	Check(homes.fillers == 0, "the fillers stop when asked");

	std::lock_guard<std::mutex> hold(s.lock);
	uint64_t pins = 0, lost = 0, badBytes = 0, whole = 0;
	std::vector<uint8_t> back(PIECE);
	for (size_t i = 0; i < card.slots.size(); i++)
	{
		const CardSlot& slot = card.slots[i];
		pins += slot.pins;
		lost += slot.key >= 0 && (card.place[slot.key] != (int32_t)i || slot.ended != 3);
		if (slot.key < 0 || slot.saved != 3)
			continue;
		whole++;
		for (int v = 0; v < 3; v++) // What is on the card, byte by byte. The card of the machine is asked for it.
		{
			CardAddress at = GetCardPiece(card, (int32_t)i, v);
			bool brought = !real || (EnterCard() && link.copyOut(back.data(), at, PIECE) == 0);
			badBytes += !brought || memcmp(real ? back.data() : (const uint8_t*)(uintptr_t)at, bytes[slot.key / EXPERTS * 3 + v].data() + slot.key % EXPERTS * PIECE, PIECE) != 0;
		}
	}
	for (size_t key = 0; key < KEYS; key++)
	{
		int32_t at = s.place[key];
		lost += at >= 0 && s.entries[at].key != (int32_t)key;
		for (int v = 0; v < 3 && at >= 0 && s.entries[at].done == 3; v++)
			badBytes += memcmp(s.entries[at].data[v], bytes[key / EXPERTS * 3 + v].data() + key % EXPERTS * PIECE, PIECE) != 0;
	}
	HomeCount count = CountExpertHomes(s, card);
	if (part)
		Check(card.slots.size() == 3 * BLOCK && card.most == 100 && homes.full, "the store stopped at three blocks, where the reserve of the card says");
	if (mode == "card")
		Check(card.slots.size() == KEYS && whole == KEYS, "a slot for every expert, all whole");
	if (slow)
		Check(card.choice.leaves >= 1 && !card.choice.use, "a card that hands back late is left");
	if (mode == "fail")
		Check(homes.failed > 0 && homes.filled > 0 && card.failures > 0, "copies failed and the fillers went on");
	if (!toMemory && !slow)
		Check(homes.filled > 0 && s.fromCard > 0, "the fillers brought experts and the engine took them from the card");
	printf("%s%s: pieces checked %llu, wrong %llu; in memory %u, on the card %u, only on the disk %u; brought %llu, failed %llu; from the card %llu, card left %llu times; slots %zu, pinned %llu, out of place %llu, wrong bytes kept %llu; "
		"question: pieces checked %llu, wrong %llu, from the card %llu, from the disk %llu, copies failed %llu, card left %llu times; other checks wrong %d\n",
		mode.c_str(), real ? ", the card of this machine" : "", (unsigned long long)checked, (unsigned long long)wrong, count.memory, count.card, count.disk, (unsigned long long)homes.filled, (unsigned long long)homes.failed,
		(unsigned long long)s.fromCard, (unsigned long long)card.choice.leaves, card.slots.size(), (unsigned long long)pins, (unsigned long long)lost, (unsigned long long)badBytes,
		(unsigned long long)asked, (unsigned long long)askedWrong, (unsigned long long)homes.questionCard, (unsigned long long)homes.questionDisk, (unsigned long long)homes.questionFailed, (unsigned long long)homes.question.leaves, g_bad);
	fflush(stdout);
	_Exit(wrong || askedWrong || pins || lost || badBytes || g_bad ? 1 : 0);
}
