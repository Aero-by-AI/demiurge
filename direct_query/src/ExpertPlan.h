#pragma once
// Where the routed experts live while the engine runs alone, with no other engine inside: all of them in memory, all of
// them on the card, or part of them with the rest on the disk. Chosen when the engine opens, from the room of each place
// and from the time each one takes to hand a piece back, measured right there: a card that is slow, or that gives back a
// wrong byte, holds no expert.
//
// After the choice, fillers bring the experts that live only on the disk to the free slots of the card, or to the free
// rooms of the memory, while the readers of the cache have nothing to do. They never take the place of an expert that
// somebody used. While the engine runs the card goes on being timed against the disk, and is left when it loses
// (CardStore.h).
//
// The question takes from the card too: a reader of ExpertStream.h asks here for each piece before it goes to the disk,
// and gets it when the whole expert is on the card. The expert stays there: the question keeps nothing.
//
// Off until OpenExpertHomes. Only bytes of the file move: the result is the same with it or without.
// The rule is a plain function, with no machine in it: tests/test_homes.cpp.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ExpertCache.h"

enum HomeMode { HOME_PART = 0, HOME_ALL_MEMORY = 1, HOME_ALL_CARD = 2 };
constexpr const char* HOME_NAMES[] = { "part", "all_memory", "all_card" };
constexpr double HOME_MARGIN = 0.5;         // The card holds experts only if a piece goes there and comes back in half the time the disk takes to read it.
constexpr uint32_t HOME_BLOCK_SLOTS = 256;  // Experts in each block of memory asked of the card.

struct HomeTimes
{
	bool disk = false;    // The disk was timed.
	bool card = false;    // The card was timed, and every byte it gave back was the one sent.
	double diskMs = 0;    // A piece from the disk. Medians, in milliseconds.
	double cardInMs = 0;  // A piece to the card.
	double cardOutMs = 0; // A piece back: the slower of one right after the other, and one after the card rested.
};

struct HomeRoom
{
	uint32_t experts = 0;     // All of them: layers * experts.
	uint64_t roomBytes = 0;   // Of one expert in memory.
	uint64_t slotBytes = 0;   // Of one expert on the card.
	uint64_t memoryBytes = 0; // What the cache has to grow to.
	uint64_t cardFree = 0;    // Free on the card now. 0: no card.
	uint64_t cardReserve = 0; // Of that, what is left to the other programs.
	uint64_t cardMost = UINT64_MAX; // The most the experts may take of the card.
};

struct HomePlan
{
	HomeMode mode = HOME_PART;
	uint32_t memoryRooms = 0; // Experts that fit in memory.
	uint32_t cardSlots = 0;   // Experts that go to the card. 0: the card holds none.
	const char* why = "";
};

// The choice. Memory first: nothing is faster. Then the card, only when it was measured, gave the right bytes and wins
// from the disk by the margin. What fits in neither stays on the disk.
inline HomePlan PlanExpertHomes(const HomeRoom& room, const HomeTimes& times, double margin = HOME_MARGIN)
{
	HomePlan plan;
	if (!room.experts || !room.roomBytes)
	{
		plan.why = "no experts";
		return plan;
	}
	plan.memoryRooms = (uint32_t)std::min<uint64_t>(room.experts, room.memoryBytes / room.roomBytes);
	if (plan.memoryRooms >= room.experts)
	{
		plan.mode = HOME_ALL_MEMORY;
		plan.why = "all the experts fit in memory";
		return plan;
	}
	if (!room.cardFree || !room.slotBytes)
	{
		plan.why = "no card: memory and disk";
		return plan;
	}
	if (!times.disk || !times.card)
	{
		plan.why = "the card was not timed or gave back a wrong byte: memory and disk";
		return plan;
	}
	if (times.cardInMs + times.cardOutMs >= times.diskMs * margin)
	{
		plan.why = "the card does not win from the disk by enough: memory and disk";
		return plan;
	}
	uint64_t left = std::min(room.cardFree > room.cardReserve ? room.cardFree - room.cardReserve : 0, room.cardMost);
	plan.cardSlots = (uint32_t)std::min<uint64_t>(room.experts, left / room.slotBytes);
	if (plan.cardSlots >= room.experts)
	{
		plan.mode = HOME_ALL_CARD;
		plan.why = "all the experts fit on the card";
	}
	else
		plan.why = plan.cardSlots ? "part of the experts on the card, the rest on the disk" : "the card has no room to spare: memory and disk";
	return plan;
}

// Bytes of the room of one expert in the cache: as OpenExpertCache counts them.
inline uint64_t MeasureExpertRoom(const Model& model)
{
	uint64_t most = 0;
	for (uint32_t i = 0; i < model.config.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		uint64_t room = 0;
		for (const WeightView* view : { &layer.expertGate, &layer.expertUp, &layer.expertDown })
			room += (view->rows * view->rowBytes / DISK_PAGE + 2) * DISK_PAGE;
		most = std::max(most, room);
	}
	return most;
}

inline double CountHomeMs(std::chrono::steady_clock::time_point since)
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

inline double FindMiddle(std::vector<double> list)
{
	if (list.empty())
		return 0;
	std::sort(list.begin(), list.end());
	size_t middle = list.size() / 2;
	return list.size() % 2 ? list[middle] : (list[middle - 1] + list[middle]) / 2;
}

// Times `pieces` pieces spread over the layers: from the disk, to the card, back, and back again after the card rested for
// `restMs` each time, with this thread awake: a card that sleeps between tokens shows it here. Before the first question,
// with the cache open. A fraction of a second, and memory for the pieces on both sides, given back at the end.
inline HomeTimes ProbeExpertHomes(const ExpertCache& cache, uint32_t pieces = 24, double restMs = 20)
{
	HomeTimes times;
	if (cache.views.empty() || !cache.pieceBytes || !cache.experts || !pieces)
		return times;
	uint8_t* memory = (uint8_t*)aligned_alloc(DISK_PAGE, (uint64_t)(pieces + 1) * cache.pieceBytes);
	if (!memory)
		return times;
	uint8_t* back = memory + (uint64_t)pieces * cache.pieceBytes;
	std::vector<const uint8_t*> data(pieces);
	std::vector<uint64_t> bytes(pieces);
	std::vector<double> disk, in, out, rested;
	for (uint32_t i = 0; i < pieces; i++)
	{
		const WeightView& w = *cache.views[(size_t)i * cache.views.size() / pieces][i % 3];
		auto start = std::chrono::steady_clock::now();
		data[i] = ReadPiece(cache.file->shards[w.shard], w, (i * 37 + 11) % cache.experts, false, memory + (uint64_t)i * cache.pieceBytes);
		disk.push_back(CountHomeMs(start));
		bytes[i] = w.rows * w.rowBytes;
	}
	times.disk = true;
	times.diskMs = FindMiddle(disk);
	CardLink& link = GetCardLink();
	CardAddress there = 0;
	if (link.open && link.allocate && link.copyIn && link.copyOut && EnterCard() && link.allocate(&there, (uint64_t)pieces * cache.pieceBytes) == 0)
	{
		bool good = true;
		auto bring = [&](uint32_t i, std::vector<double>& list)
		{
			memset(back, 0, bytes[i]);
			auto start = std::chrono::steady_clock::now();
			good = link.copyOut(back, there + (uint64_t)i * cache.pieceBytes, bytes[i]) == 0 && good;
			list.push_back(CountHomeMs(start));
			good = memcmp(back, data[i], bytes[i]) == 0 && good;
		};
		for (uint32_t i = 0; i < pieces; i++)
		{
			auto start = std::chrono::steady_clock::now();
			good = link.copyIn(there + (uint64_t)i * cache.pieceBytes, data[i], bytes[i]) == 0 && good;
			in.push_back(CountHomeMs(start));
		}
		for (uint32_t i = 0; i < pieces; i++)
			bring(i, out);
		for (uint32_t i = 0; i < std::min(pieces, 8u) && restMs > 0; i++)
		{
			for (auto start = std::chrono::steady_clock::now(); CountHomeMs(start) < restMs;)
				;
			bring(i, rested);
		}
		if (link.release)
			link.release(there);
		times.card = good;
		times.cardInMs = FindMiddle(in);
		times.cardOutMs = std::max(FindMiddle(out), FindMiddle(rested));
	}
	free(memory);
	return times;
}

struct ExpertHomes
{
	bool open = false;
	HomePlan plan;
	HomeTimes times;
	uint64_t cardReserve = 0;
	// Under the lock of the cache:
	uint32_t next = 0;    // Where the search for the next expert to bring goes on.
	bool growing = false; // A filler is asking the card for a block.
	bool full = false;    // The last block asked for was not given: the card had none, or its free memory was at the reserve.
	std::chrono::steady_clock::time_point askAgain; // Not before this: the other programs may have given memory back.
	uint64_t filled = 0;  // Experts brought by the fillers.
	uint64_t failed = 0;  // Those whose copy failed.
	CardChoice question;  // The card against the disk for the pieces of the question. Its own: sixteen readers at a time are another kind of product (CardChoice.h).
	uint64_t questionCard = 0, questionDisk = 0, questionFailed = 0; // Pieces of the question: from the card, from the disk, and copies from the card that failed.
	std::atomic<bool> stop{ false };    // For the tests.
	std::atomic<uint32_t> fillers{ 0 }; // Running.
};

// Never destroyed: its fillers look for work until the program ends.
inline ExpertHomes& GetExpertHomes()
{
	static ExpertHomes* homes = new ExpertHomes;
	return *homes;
}

struct HomeCount
{
	uint32_t memory = 0, card = 0, disk = 0; // Experts whole in memory, whole on the card, and in neither. One may be in both.
	uint32_t freeSlots = 0;
};

// Under the lock of the cache.
inline HomeCount CountExpertHomes(const ExpertCache& cache, const CardStore& card)
{
	HomeCount count;
	for (size_t key = 0; key < cache.place.size(); key++)
	{
		bool inMemory = cache.place[key] >= 0 && cache.entries[cache.place[key]].done == 3;
		bool onCard = card.open && card.place[key] >= 0 && card.slots[card.place[key]].saved == 3;
		count.memory += inMemory;
		count.card += onCard;
		count.disk += !inMemory && !onCard;
	}
	for (const CardSlot& slot : card.slots)
		count.freeSlots += slot.key < 0;
	return count;
}

// Under the lock of the cache. The next expert to bring, going through every layer before the next expert of each, so that
// no layer is left for last. To the memory, or to a card with room for some: one with no home but the disk. To a card with
// room for all: one that is not on it, even if it is in memory now, so that in the end none has to be copied there when it
// leaves the memory, and none is lost on the way. -1: none.
inline int32_t FindDiskExpert(ExpertHomes& s, const ExpertCache& cache, const CardStore& card, bool toCard)
{
	uint32_t keys = (uint32_t)cache.place.size(), layers = keys / cache.experts;
	bool all = toCard && s.plan.mode == HOME_ALL_CARD;
	for (uint32_t tried = 0; tried < keys; tried++)
	{
		uint32_t i = s.next;
		s.next = s.next + 1 < keys ? s.next + 1 : 0;
		int32_t key = (int32_t)(i % layers * cache.experts + i / layers);
		if ((all || cache.place[key] < 0) && (!toCard || card.place[key] < 0))
			return key;
	}
	return -1;
}

// Under the lock of the cache. True: the store has less than a block of free slots and may still grow. So it is one block
// ahead of what it holds, and an expert that leaves the memory finds a free slot instead of taking the one of another.
inline bool WantsCardBlock(const ExpertHomes& s, const CardStore& card)
{
	if (s.growing || card.slots.size() >= card.most || (s.full && std::chrono::steady_clock::now() < s.askAgain))
		return false;
	uint32_t spare = 0;
	for (const CardSlot& slot : card.slots)
		spare += slot.key < 0;
	return spare < card.blockSlots;
}

enum HomeStep { HOME_NOTHING = 0, HOME_DONE = 1, HOME_SOON = 2 }; // Nothing to do for now; one expert tried; try again in a moment.

// From the disk to a free slot of the card. With the lock held; it is let go for the reads and the copies.
inline HomeStep FillCardExpert(ExpertHomes& s, ExpertCache& cache, CardStore& card, int32_t key, uint8_t* buffer, std::unique_lock<std::mutex>& hold)
{
	int32_t slot = BeginCardFill(card, key);
	if (slot < 0)
		return s.growing ? HOME_SOON : HOME_NOTHING; // No slot is free: one more block is on its way, or the card gives no more.
	uint32_t layer = (uint32_t)key / cache.experts, expert = (uint32_t)key % cache.experts;
	hold.unlock();
	bool good[3];
	double ms[3];
	for (int piece = 0; piece < 3; piece++)
	{
		const WeightView& w = *cache.views[layer][piece];
		auto start = std::chrono::steady_clock::now();
		const uint8_t* data = ReadPiece(cache.file->shards[w.shard], w, expert, false, buffer);
		ms[piece] = CountHomeMs(start);
		good[piece] = SaveCardPiece(card, slot, piece, data, w.rows * w.rowBytes);
	}
	hold.lock();
	for (int piece = 0; piece < 3; piece++)
	{
		EndCardSave(card, slot, good[piece]); // One piece that failed and the slot is free again.
		TellCard(card.choice, false, ms[piece]);
	}
	(good[0] && good[1] && good[2] ? s.filled : s.failed)++;
	return HOME_DONE;
}

// From the disk to a free room of the memory. With the lock held; it is let go for the reads. The three pieces at once: a
// layer that asks for this expert meanwhile waits for it here.
inline HomeStep FillMemoryExpert(ExpertHomes& s, ExpertCache& cache, int32_t key, std::unique_lock<std::mutex>& hold)
{
	int32_t at = -1;
	for (size_t i = 0; i < cache.entries.size() && at < 0; i++)
		if (!cache.closed[i] && cache.entries[i].key < 0)
			at = (int32_t)i;
	if (at < 0)
		return HOME_NOTHING;
	CachedExpert& entry = cache.entries[at];
	entry = CachedExpert{};
	entry.key = key;
	entry.started = 3; // In the hands of this filler: no reader has a task for it.
	entry.worth = (double)cache.tokens / cache.life - 3; // As a guess: nobody asked for it yet.
	entry.ticket = cache.ticket;
	cache.place[key] = at;
	cache.filled += !cache.written[at];
	cache.written[at] = 1;
	uint32_t layer = (uint32_t)key / cache.experts, expert = (uint32_t)key % cache.experts;
	hold.unlock();
	const uint8_t* data[3];
	for (int piece = 0; piece < 3; piece++)
	{
		const WeightView& w = *cache.views[layer][piece];
		data[piece] = ReadPiece(cache.file->shards[w.shard], w, expert, false, cache.memory + (uint64_t)at * cache.slotBytes + cache.offsets[layer][piece]);
	}
	hold.lock();
	std::copy_n(data, 3, entry.data);
	entry.done = 3;
	cache.ready.notify_all();
	s.filled++;
	return HOME_DONE;
}

inline void RunHomeFiller(ExpertHomes& s, ExpertCache& cache)
{
	CardStore& card = GetCardStore();
	uint8_t* buffer = (uint8_t*)aligned_alloc(DISK_PAGE, cache.pieceBytes);
	std::unique_lock<std::mutex> hold(cache.lock);
	s.fillers++;
	while (buffer && !s.stop)
	{
		// The disk belongs to who answers: a filler starts an expert only while no reader of the cache has work and no piece of
		// the question is being read (ExpertStream.h).
		if (!cache.tasks.empty() || cache.busy > 0 || g_streamReading > 0)
		{
			cache.idle.wait_for(hold, std::chrono::milliseconds(2));
			continue;
		}
		bool toCard = s.plan.cardSlots > 0;
		if (toCard && WantsCardBlock(s, card))
		{
			// One more block, while the card still has it over the reserve. Asked without the lock.
			s.growing = true;
			hold.unlock();
			bool grew = GetCardFree() >= s.cardReserve + (uint64_t)card.blockSlots * 3 * card.pieceBytes && GrowCardStore(card, cache.lock);
			hold.lock();
			s.growing = false;
			s.full = !grew;
			s.askAgain = std::chrono::steady_clock::now() + std::chrono::seconds(30);
			continue;
		}
		bool broken = s.failed > 32 && s.failed > s.filled; // A card that fails more than it works is asked no more.
		int32_t key = broken ? -1 : FindDiskExpert(s, cache, card, toCard);
		HomeStep step = key < 0 ? HOME_NOTHING : toCard ? FillCardExpert(s, cache, card, key, buffer, hold) : FillMemoryExpert(s, cache, key, hold);
		if (step == HOME_DONE)
			continue;
		hold.unlock();
		std::this_thread::sleep_for(std::chrono::milliseconds(step == HOME_SOON ? 2 : 250));
		hold.lock();
	}
	s.fillers--;
	free(buffer);
}

// A piece of the question, for a reader of ExpertStream.h, before it goes to the disk. True: the whole expert is on the
// card and `buffer` has the piece. Only for the tensor the cache knows by this layer: the card has the bytes of no other.
inline bool TakeStreamPiece(const WeightView& w, uint32_t layer, uint32_t expert, int piece, uint8_t* buffer)
{
	ExpertHomes& s = GetExpertHomes();
	ExpertCache& cache = GetExpertCache();
	CardStore& card = GetCardStore();
	uint64_t bytes = w.rows * w.rowBytes;
	int32_t slot = -1;
	{
		std::lock_guard<std::mutex> hold(cache.lock);
		if (layer >= cache.views.size() || expert >= cache.experts)
			return false;
		const WeightView& known = *cache.views[layer][piece];
		bool broken = s.questionFailed > 32 && s.questionFailed > s.questionCard; // A card that fails more than it works is asked no more.
		if (known.data != w.data || known.rows * known.rowBytes != bytes || broken || !WantsCard(s.question))
			return false;
		slot = BeginCardRead(card, (int32_t)(layer * cache.experts + expert));
	}
	if (slot < 0)
		return false;
	auto start = std::chrono::steady_clock::now();
	bool good = LoadCardPiece(card, slot, piece, buffer, bytes);
	double ms = CountHomeMs(start);
	std::lock_guard<std::mutex> hold(cache.lock);
	EndCardLoad(card, slot);
	if (good)
		TellCard(s.question, true, ms);
	(good ? s.questionCard : s.questionFailed)++;
	return good; // False: the reader goes to the disk, into the same buffer.
}

// The disk read a piece of the question.
inline void TellStreamDisk(double ms)
{
	ExpertHomes& s = GetExpertHomes();
	std::lock_guard<std::mutex> hold(GetExpertCache().lock);
	TellCard(s.question, false, ms);
	s.questionDisk++;
}

// After the cache is open and the card, if any, has its store (OpenCardBlocks). `fillers`: threads that bring experts.
// `question` false: the question reads the disk alone, as before.
inline bool OpenExpertHomes(HomePlan plan, const HomeTimes& times, uint32_t fillers, uint64_t cardReserve, bool question = true)
{
	ExpertHomes& s = GetExpertHomes();
	ExpertCache& cache = GetExpertCache();
	CardStore& card = GetCardStore();
	if (s.open || cache.entries.empty())
		return s.open;
	{
		std::lock_guard<std::mutex> hold(cache.lock);
		if (!card.open && plan.cardSlots)
		{
			plan.cardSlots = 0;
			plan.mode = HOME_PART;
			plan.why = "the card gave no memory: memory and disk";
		}
		s.plan = plan;
		s.times = times;
		s.cardReserve = cardReserve;
		if (card.open)
		{
			// From now on the card against the disk, by the time of each piece: once for the answer, once for the question. The
			// disk starts with the time measured here and is measured again by every read; it is not read on purpose only to be timed.
			for (CardChoice* choice : { &card.choice, &s.question })
			{
				choice->window = 64;
				choice->refresh = UINT32_MAX;
				choice->on = question || choice == &card.choice;
				for (uint32_t i = 0; i < choice->window / 4; i++)
					TellCard(*choice, false, times.diskMs);
			}
			if (question)
			{
				g_streamTake = TakeStreamPiece;
				g_streamTell = TellStreamDisk;
			}
		}
		s.open = true;
	}
	bool fill = plan.cardSlots > 0 || plan.mode == HOME_ALL_MEMORY;
	for (uint32_t i = 0; fill && i < fillers; i++)
		std::thread([&s, &cache] { RunHomeFiller(s, cache); }).detach();
	return true;
}

// Before the program ends: the fillers stop where they are, so that none is inside the driver of the card when it closes.
// No question is being read by then; the next one would find the disk alone.
inline void CloseExpertHomes()
{
	ExpertHomes& s = GetExpertHomes();
	g_streamTake = nullptr;
	g_streamTell = nullptr;
	s.stop = true;
	for (int i = 0; i < 2000 && s.fillers > 0; i++)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// For the panel: one JSON object.
inline std::string WriteExpertHomes()
{
	ExpertHomes& s = GetExpertHomes();
	ExpertCache& cache = GetExpertCache();
	CardStore& card = GetCardStore();
	HomeCount count;
	uint64_t filled = 0, failed = 0, slots = 0, questionCard = 0, questionDisk = 0, questionFailed = 0;
	CardChoice choice, question;
	{
		std::lock_guard<std::mutex> hold(cache.lock);
		count = CountExpertHomes(cache, card);
		filled = s.filled;
		failed = s.failed;
		slots = card.slots.size();
		choice = card.choice;
		question = s.question;
		questionCard = s.questionCard;
		questionDisk = s.questionDisk;
		questionFailed = s.questionFailed;
	}
	char text[1500];
	snprintf(text, sizeof text, "{\"event\":\"homes\",\"mode\":\"%s\",\"why\":\"%s\",\"experts\":%zu,\"in_memory\":%u,\"on_card\":%u,\"only_on_disk\":%u,\"memory_rooms\":%u,\"card_slots\":%llu,\"card_slots_most\":%u,"
		"\"card_gb\":%.3f,\"brought\":%llu,\"bring_failed\":%llu,\"probe_disk_ms\":%.3f,\"probe_card_out_ms\":%.3f,\"probe_card_in_ms\":%.3f,\"card_in_use\":%s,\"card_ms\":%.3f,\"disk_ms\":%.3f,\"card_left\":%llu,\"card_came_back\":%llu,"
		"\"question_from_card\":%llu,\"question_from_disk\":%llu,\"question_card_failed\":%llu,\"question_card_in_use\":%s,\"question_card_ms\":%.3f,\"question_disk_ms\":%.3f,\"question_card_left\":%llu,\"question_card_came_back\":%llu}",
		HOME_NAMES[s.plan.mode], s.plan.why, cache.place.size(), count.memory, count.card, count.disk, s.plan.memoryRooms, (unsigned long long)slots, s.plan.cardSlots,
		slots * 3 * card.pieceBytes / 1e9, (unsigned long long)filled, (unsigned long long)failed, s.times.diskMs, s.times.cardOutMs, s.times.cardInMs,
		card.open && choice.use ? "true" : "false", choice.cardMs, choice.processorMs, (unsigned long long)choice.leaves, (unsigned long long)choice.returns,
		(unsigned long long)questionCard, (unsigned long long)questionDisk, (unsigned long long)questionFailed, card.open && question.on && question.use ? "true" : "false", question.cardMs, question.processorMs,
		(unsigned long long)question.leaves, (unsigned long long)question.returns);
	return text;
}
