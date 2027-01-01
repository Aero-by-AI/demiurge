#pragma once
// A second place for the routed experts: what leaves the memory of ExpertCache.h goes to the card, and comes back from there
// instead of from the disk. Only bytes are kept, nothing is computed. All but the copies is under the lock of the cache.
//
// The memory of the card comes in blocks. OpenCardStore takes one block with every slot, as before. OpenCardBlocks takes the
// first of many and GrowCardStore the next ones while the store fills, so that the card is never asked for memory nobody
// uses yet (ExpertPlan.h).
//
// `choice`: off, an expert that is here always comes from here, as before. On, the card is left while its copies lose to the
// reads of the disk and tried again from time to time (CardChoice.h, where "processor" reads as "disk").

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

#include "CardChoice.h"
#include "CardLink.h"

struct CardSlot
{
	int32_t key = -1;
	uint8_t saved = 0;  // Pieces there: gate, up, down.
	uint8_t ended = 0;  // Pieces there, or that failed.
	uint32_t pins = 0;  // Entries being read from it.
	double worth = 0;   // As in the cache. An expert that went back to memory is worth nothing here.
};

struct CardStore
{
	bool open = false;
	uint64_t pieceBytes = 0;
	std::vector<CardAddress> blocks; // [blocks it may have] 0: not taken yet. Its size never changes after the open.
	uint32_t blockSlots = 0;         // Slots of a block. The last one may have less.
	uint32_t most = 0;               // Slots it may grow to.
	std::vector<CardSlot> slots;     // Those that have memory.
	std::vector<int32_t> place; // [layers * experts] its slot, or -1.
	CardChoice choice;          // The card against the disk, by the time of a piece.
	std::atomic<uint64_t> saves{ 0 }, loads{ 0 }, failures{ 0 }; // Pieces.
};

inline CardStore& GetCardStore()
{
	static CardStore* store = new CardStore;
	return *store;
}

inline bool OpenCardStore(uint64_t bytes, uint64_t pieceBytes, size_t keys)
{
	CardStore& s = GetCardStore();
	// One slot per distinct key is enough, even on a card with abundant free memory.
	uint64_t count = pieceBytes ? std::min<uint64_t>(keys, bytes / pieceBytes / 3) : 0;
	if (!count || !EnterCard())
		return false;
	// The free-memory snapshot may be stale. Try a smaller cache on pressure.
	CardAddress memory = 0;
	while (GetCardLink().allocate(&memory, count * 3 * pieceBytes) != 0)
		if ((count /= 2) == 0)
			return false;
	s.blocks.assign(1, memory);
	s.blockSlots = s.most = (uint32_t)count;
	s.pieceBytes = pieceBytes;
	s.slots.assign(count, CardSlot{});
	s.place.assign(keys, -1);
	s.open = true;
	return true;
}

// One more block, while the store may still grow. The card is asked without the lock; one thread at a time calls this.
// False: the store is at its most, or the card gave no memory.
inline bool GrowCardStore(CardStore& s, std::mutex& lock)
{
	uint32_t have = 0;
	{
		std::lock_guard<std::mutex> hold(lock);
		have = (uint32_t)s.slots.size();
	}
	if (!s.open || have >= s.most || !EnterCard())
		return false;
	uint32_t count = std::min(s.blockSlots, s.most - have);
	CardAddress memory = 0;
	if (GetCardLink().allocate(&memory, (uint64_t)count * 3 * s.pieceBytes) != 0)
		return false;
	std::lock_guard<std::mutex> hold(lock);
	s.blocks[have / s.blockSlots] = memory; // Before any of its slots is handed out, under the same lock.
	s.slots.resize(have + count);
	return true;
}

// The store that grows: room for `most` experts in the end, `blockSlots` at a time. Only the first block is taken here.
inline bool OpenCardBlocks(uint64_t pieceBytes, size_t keys, uint32_t most, uint32_t blockSlots, std::mutex& lock)
{
	CardStore& s = GetCardStore();
	most = (uint32_t)std::min<uint64_t>(most, keys);
	if (!pieceBytes || !most || !blockSlots || s.open)
		return false;
	{
		std::lock_guard<std::mutex> hold(lock);
		s.pieceBytes = pieceBytes;
		s.blockSlots = blockSlots;
		s.most = most;
		s.blocks.assign((most + blockSlots - 1) / blockSlots, 0);
		s.slots.reserve(most); // They never move: a slot is found by its number.
		s.place.assign(keys, -1);
		s.open = true;
	}
	if (GrowCardStore(s, lock))
		return true;
	std::lock_guard<std::mutex> hold(lock);
	s.open = false;
	s.most = 0;
	return false;
}

inline CardAddress GetCardPiece(const CardStore& s, int32_t slot, int piece)
{
	return s.blocks[(uint32_t)slot / s.blockSlots] + ((uint64_t)((uint32_t)slot % s.blockSlots) * 3 + piece) * s.pieceBytes;
}

// The slot that has the whole expert, which stays until EndCardLoad, for who only reads it: the expert goes on living
// here and is worth what it was. -1: not there.
inline int32_t BeginCardRead(CardStore& s, int32_t key)
{
	int32_t at = s.open ? s.place[key] : -1;
	if (at < 0 || s.slots[at].saved != 3)
		return -1;
	s.slots[at].pins++;
	return at;
}

// The same for an expert that goes back to memory. -1: not there, or the card is left for now.
inline int32_t BeginCardLoad(CardStore& s, int32_t key)
{
	int32_t at = s.open && WantsCard(s.choice) ? BeginCardRead(s, key) : -1;
	if (at >= 0)
		s.slots[at].worth = -std::numeric_limits<double>::infinity();
	return at;
}

inline void EndCardLoad(CardStore& s, int32_t slot)
{
	s.slots[slot].pins--;
}

inline void FreeCardSlot(CardStore& s, int32_t slot)
{
	if (s.slots[slot].key >= 0)
		s.place[s.slots[slot].key] = -1;
	s.slots[slot] = CardSlot{};
}

// Where an expert that leaves the memory goes. -1: it is there already, what is there is worth more, or the card is left for now.
inline int32_t BeginCardSave(CardStore& s, int32_t key, double worth)
{
	if (!s.open || !WantsCard(s.choice))
		return -1;
	if (s.place[key] >= 0)
	{
		s.slots[s.place[key]].worth = worth;
		return -1;
	}
	int32_t at = -1;
	for (size_t i = 0; i < s.slots.size(); i++)
	{
		const CardSlot& slot = s.slots[i];
		if (slot.key < 0)
		{
			at = (int32_t)i;
			break;
		}
		if (slot.pins == 0 && slot.ended == 3 && (at < 0 || slot.worth < s.slots[at].worth))
			at = (int32_t)i;
	}
	if (at < 0 || (s.slots[at].key >= 0 && s.slots[at].worth >= worth))
		return -1;
	FreeCardSlot(s, at);
	s.slots[at].key = key;
	s.slots[at].worth = worth;
	s.place[key] = at;
	return at;
}

// A free slot for an expert that comes from the disk to wait here before anybody asks for it (ExpertPlan.h). It never
// takes the slot of another, and it is the first to give its own. -1: the expert is here, or no slot is free.
inline int32_t BeginCardFill(CardStore& s, int32_t key)
{
	if (!s.open || s.place[key] >= 0)
		return -1;
	for (size_t i = 0; i < s.slots.size(); i++)
		if (s.slots[i].key < 0)
		{
			s.slots[i].key = key;
			s.slots[i].worth = -std::numeric_limits<double>::infinity();
			s.place[key] = (int32_t)i;
			return (int32_t)i;
		}
	return -1;
}

inline void EndCardSave(CardStore& s, int32_t slot, bool good)
{
	s.slots[slot].saved += good;
	if (++s.slots[slot].ended == 3 && s.slots[slot].saved < 3)
		FreeCardSlot(s, slot);
}

// The two copies, with no lock.
inline bool SaveCardPiece(CardStore& s, int32_t slot, int piece, const uint8_t* from, uint64_t bytes)
{
	bool good = bytes <= s.pieceBytes && EnterCard() && GetCardLink().copyIn(GetCardPiece(s, slot, piece), from, bytes) == 0;
	(good ? s.saves : s.failures)++;
	return good;
}

inline bool LoadCardPiece(CardStore& s, int32_t slot, int piece, uint8_t* to, uint64_t bytes)
{
	bool good = bytes <= s.pieceBytes && EnterCard() && GetCardLink().copyOut(to, GetCardPiece(s, slot, piece), bytes) == 0;
	(good ? s.loads : s.failures)++;
	return good;
}
