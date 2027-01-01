#pragma once
// The routed experts in memory of our own, for a computer that cannot hold the model: the ones
// used most and last stay, the others are read straight from the disk by a few threads while
// the ones at hand are multiplied. The system would drop its copies without knowing who is needed,
// and give them back page by page.
//
// Off until OpenExpertCache. Only the bytes of the file go in: the result is the same with it or without.
//
// Its size changes while the engine runs: FitExpertCache closes rooms, the ones worth least first, and gives their
// memory back to the system, or opens them again. The rooms never move: the memory of all of them is asked for at the
// start and only what is written is taken.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "CardStore.h"
#include "ExpertStream.h"

struct CachedExpert
{
	int32_t key = -1;    // layer * experts + expert.
    bool packed = false;
	uint8_t done = 0;    // Pieces read: gate, up, down.
	uint8_t started = 0; // Pieces a reader took.
	uint32_t ticket = 0; // The last layer run it is for: until then it stays.
	double worth = 0;    // Grows with each use and fades with the tokens: the lowest leaves first.
	const uint8_t* data[3] = {};
	int32_t saveTo = -1;   // Slot of the card for the expert that was here, whose bytes are at `old` until each piece is read.
	int32_t loadFrom = -1; // Slot of the card this one comes from, or -1: the disk.
	const uint8_t* old[3] = {};
};

struct ExpertCache
{
	const GgufFile* file = nullptr;
	std::vector<std::array<const WeightView*, 3>> views; // [layers]
	uint32_t experts = 0;
	uint8_t* memory = nullptr;
	uint64_t pieceBytes = 0; // The largest piece, in whole pages.
	uint64_t slotBytes = 0;  // Room of an expert: the layer whose three pieces take most.
	std::vector<std::array<uint64_t, 3>> offsets; // [layers] where each piece starts in the room. The layers may differ in format.
	std::vector<CachedExpert> entries;
	std::vector<uint8_t> closed; // [entries] 1: this room takes no expert, until FitExpertCache opens it.
	std::vector<uint8_t> written; // [entries] 1: its memory was taken from the system.
	std::atomic<uint32_t> open{ 0 }; // Rooms that are not closed.
	uint32_t least = 0;   // Rooms that are never closed.
	uint32_t filled = 0;  // Rooms written.
	uint64_t closes = 0, opens = 0; // Rooms closed and opened by FitExpertCache.
	std::vector<int32_t> place; // [layers * experts] its entry, or -1.
	std::deque<std::pair<int32_t, int>> tasks; // Entry and piece, the urgent ones in front.
	uint32_t busy = 0;    // Pieces a reader has in hand. With no task and none in hand, the disk is free for who fills (ExpertPlan.h).
	double life = 16;     // Tokens in which a use loses half its worth. 64 kept old experts too long in a long talk.
	uint32_t guesses = 0; // Experts of each layer ahead to read before its router speaks.
	uint32_t ahead = 1;   // Layers ahead.
	float learn = 0;      // Share of the error of the last token that corrects the next guess. 0: no correction.
	std::vector<std::vector<float>> guessed, shift; // [(ahead - 1) * layers + layer][experts] scores guessed last, and what they lacked.
	bool keep = true;     // The experts read for a question stay for the answer (KeepStreamed).
	bool countOnce = false;  // A use counts once. False: twice for an expert that is there, as before.
	bool firstReady = false; // A layer goes on with the first expert that arrives. False: when none is there it waits for all of them.
	bool inOrder = false;    // The experts a layer needs are read in the order they were asked, gate, up, down. False: backwards.
	uint32_t ticket = 0;
    uint64_t wholeLoads = 0;
	uint64_t kept = 0;    // By KeepStreamed.
	uint64_t tokens = 0, hits = 0, misses = 0, early = 0, fromCard = 0; // early: read ahead and then needed. fromCard: experts that came from the card, guesses too.
	std::mutex lock;
	std::condition_variable room, ready, idle; // idle: the readers have nothing left to do.
};

// Never destroyed: its readers wait for work until the program ends.
inline ExpertCache& GetExpertCache()
{
	static ExpertCache* cache = new ExpertCache;
	return *cache;
}

// A pinned card slot owns three consecutive pieces. When its packed contents fit, one
// transfer fills one host slot. The entry records the packed addresses of its three pieces.
inline bool CanReadWholeExpert(const ExpertCache& s, const CachedExpert& entry, uint32_t layer)
{
    if (entry.loadFrom < 0 || entry.saveTo >= 0)
        return false;
    const auto& offsets = s.offsets[layer];
    const auto stride = GetCardStore().pieceBytes;
    return offsets[0] == 0 && stride <= s.slotBytes / 3 && offsets[1] >= stride && offsets[2] >= 2 * stride;
}

inline void ReadWholeExpert(ExpertCache& s, CachedExpert& entry, int32_t at, std::unique_lock<std::mutex>& hold)
{
    auto& card = GetCardStore();
    const uint32_t layer = entry.key / s.experts, expert = entry.key % s.experts;
    const auto& views = s.views[layer];
    const auto& offsets = s.offsets[layer];
    auto* base = s.memory + uint64_t(at) * s.slotBytes;
    const auto stride = card.pieceBytes;
    const auto bytes = 2 * stride + views[2]->rows * views[2]->rowBytes;
    const auto address = GetCardPiece(card, entry.loadFrom, 0);
    entry.started = 3;
    hold.unlock();
    const auto start = std::chrono::steady_clock::now();
    const bool copied = bytes <= s.slotBytes && EnterCard() && GetCardLink().copyOut(base, address, bytes) == 0;
    const uint8_t* data[3];
    for (int i = 0; i < 3; ++i)
    {
        const auto& w = *views[i];
        auto* buffer = base + offsets[i];
        data[i] = copied ? base + i * stride : ReadPiece(s.file->shards[w.shard], w, expert, false, buffer);
    }
    const double pieceMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count() / 3;
    hold.lock();
    if (copied) { card.loads += 3; ++s.wholeLoads; } else ++card.failures;
    for (int i = 0; i < 3; ++i)
    {
        entry.data[i] = data[i];
        TellCard(card.choice, true, pieceMs);
    }
    EndCardLoad(card, entry.loadFrom);
    entry.packed = copied;
    entry.done = 3;
    if (--s.busy == 0 && s.tasks.empty())
        s.idle.notify_all();
    s.ready.notify_all();
}

inline void RunCacheReader(ExpertCache& s)
{
	std::unique_lock<std::mutex> hold(s.lock);
	for (;;)
	{
		s.room.wait(hold, [&] { return !s.tasks.empty(); });
		auto [at, piece] = s.tasks.front();
		s.tasks.pop_front();
		s.busy++;
		CachedExpert& entry = s.entries[at];
        if (piece == 3)
        {
            ReadWholeExpert(s, entry, at, hold);
            continue;
        }
		entry.started++;
		const WeightView& w = *s.views[entry.key / s.experts][piece];
		uint32_t expert = entry.key % s.experts;
		uint8_t* buffer = s.memory + (uint64_t)at * s.slotBytes + s.offsets[entry.key / s.experts][piece];
		CardStore& card = GetCardStore();
		int32_t save = entry.saveTo, load = entry.loadFrom;
		const uint8_t* old = entry.old[piece];
		uint64_t bytes = w.rows * w.rowBytes, oldBytes = 0;
		if (save >= 0)
		{
			const WeightView& before = *s.views[card.slots[save].key / s.experts][piece];
			oldBytes = before.rows * before.rowBytes;
		}
		hold.unlock();
		auto start = std::chrono::steady_clock::now();
		bool saved = save >= 0 && SaveCardPiece(card, save, piece, old, oldBytes); // Before the buffer is written.
		auto middle = save >= 0 ? std::chrono::steady_clock::now() : start;
		const uint8_t* data = load >= 0 && LoadCardPiece(card, load, piece, buffer, bytes) ? buffer : ReadPiece(s.file->shards[w.shard], w, expert, false, buffer);
		auto end = std::chrono::steady_clock::now();
		hold.lock();
		// For the choice between the card and the disk: a piece from the card pays for the copy that made its room too.
		TellCard(card.choice, load >= 0, std::chrono::duration<double, std::milli>(end - (load >= 0 ? start : middle)).count());
		if (--s.busy == 0 && s.tasks.empty())
			s.idle.notify_all();
		if (save >= 0)
			EndCardSave(card, save, saved);
		if (load >= 0 && entry.done == 2)
			EndCardLoad(card, load);
		entry.data[piece] = data;
		if (++entry.done == 3)
			s.ready.notify_all();
	}
}

// `upTo`: bytes it may grow to by FitExpertCache; 0: it stays with `bytes`.
inline bool OpenExpertCache(const Model& model, uint64_t bytes, uint32_t readers, uint64_t upTo = 0)
{
#ifdef __linux__
	ExpertCache& s = GetExpertCache();
	const ModelConfig& c = model.config;
	uint64_t most = 0;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		s.views.push_back({ &layer.expertGate, &layer.expertUp, &layer.expertDown });
		uint64_t room = 0;
		std::array<uint64_t, 3> offsets;
		for (int piece = 0; piece < 3; piece++)
		{
			const WeightView* view = s.views.back()[piece];
			const GgufTensor* tensor = FindTensor(model.file, view->tensor);
			if (!tensor || tensor->edited || model.file.shards[view->shard].direct < 0)
				return false;
			most = std::max(most, view->rows * view->rowBytes);
			offsets[piece] = room;
			room += (view->rows * view->rowBytes / DISK_PAGE + 2) * DISK_PAGE;
		}
		s.offsets.push_back(offsets);
		s.slotBytes = std::max(s.slotBytes, room);
	}
	s.file = &model.file;
	s.experts = c.experts;
	s.pieceBytes = (most / DISK_PAGE + 2) * DISK_PAGE;
	uint64_t now = bytes / s.slotBytes, count = std::max(now, upTo / s.slotBytes);
	if (count < 8 * c.expertsUsed)
		return false;
	s.least = 8 * c.expertsUsed;
	now = std::max<uint64_t>(now, s.least); // With `upTo` it may start with the least and grow.
	const uint64_t LARGE = 2 << 20;
	uint64_t whole = count * s.slotBytes + LARGE;
	void* memory = mmap(nullptr, whole, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (memory == MAP_FAILED)
		return false;
	s.memory = (uint8_t*)(((uintptr_t)memory + LARGE - 1) / LARGE * LARGE);
	madvise(s.memory, whole - LARGE, MADV_HUGEPAGE);
	s.place.assign((size_t)c.layers * c.experts, -1);
	s.entries.resize(count);
	s.closed.assign(count, 0);
	s.written.assign(count, 0);
	std::fill(s.closed.begin() + now, s.closed.end(), 1);
	s.open = (uint32_t)now;
	s.guessed.resize((size_t)s.ahead * c.layers);
	s.shift.resize((size_t)s.ahead * c.layers);
	for (uint32_t i = 0; i < readers; i++)
		std::thread([&s] { RunCacheReader(s); }).detach();
	return true;
#else
	return false;
#endif
}

// Holds in memory the weights that every token reads whole: all but the experts and the tables of rows by token.
// Returns the bytes held. `hold` false: only counts what it would hold.
inline uint64_t HoldSharedWeights(const Model& model, const std::string& but = "", bool hold = true)
{
	uint64_t held = 0;
#ifdef __linux__
	for (const GgufTensor& tensor : model.file.tensors)
	{
		if (!tensor.data || tensor.bytes == 0 || tensor.name == but || tensor.name.find("_exps") != std::string::npos || tensor.name.find("token_embd") != std::string::npos)
			continue;
		if (tensor.name.rfind("blk.", 0) == 0 && (uint32_t)atoi(tensor.name.c_str() + 4) >= model.config.layers) // The word guesser inside the same file.
			continue;
		uintptr_t first = (uintptr_t)tensor.data / DISK_PAGE * DISK_PAGE;
		if (!hold || mlock((void*)first, (uintptr_t)tensor.data + tensor.bytes - first) == 0)
			held += tensor.bytes;
	}
#endif
	return held;
}

// Under the lock. The entry of an expert, which starts to be read if it is not there; -1: no room for a guess.
inline int32_t AskExpert(ExpertCache& s, uint32_t layer, uint32_t expert, uint32_t ahead)
{
	int32_t key = (int32_t)(layer * s.experts + expert), at = s.place[key];
	double now = (double)s.tokens / s.life;
	bool urgent = ahead == 0;
	if (at >= 0)
	{
		CachedExpert& entry = s.entries[at];
		entry.ticket = std::max(entry.ticket, s.ticket + ahead);
		if (!urgent)
			return at;
		entry.worth = std::log2(std::exp2(entry.worth - now) + 1) + now;
		if (entry.done < 3) // A guess still in the queue: now it is first.
			std::stable_partition(s.tasks.begin(), s.tasks.end(), [&](const auto& task) { return task.first == at; });
		return at;
	}
	if (!urgent && s.tasks.size() > s.open / 4)
		return -1;
	for (size_t i = 0; i < s.entries.size(); i++)
	{
		const CachedExpert& entry = s.entries[i];
		if (s.closed[i])
			continue;
		if (entry.key < 0)
		{
			at = (int32_t)i;
			break;
		}
		if (entry.done == 3 && entry.ticket < s.ticket && (at < 0 || entry.worth < s.entries[at].worth))
			at = (int32_t)i;
	}
	if (at < 0)
		return -1;
	CachedExpert& entry = s.entries[at];
	CachedExpert leaving = entry;
	if (entry.key >= 0)
		s.place[entry.key] = -1;
	entry = CachedExpert{};
	entry.key = key;
	CardStore& card = GetCardStore();
	entry.loadFrom = BeginCardLoad(card, key); // First: its slot cannot be the one the other goes to.
	s.fromCard += entry.loadFrom >= 0;
	if (leaving.key >= 0)
		entry.saveTo = BeginCardSave(card, leaving.key, leaving.worth);
    // A device-packed entry can overlap the disk reader's padded destinations.
    // Restore its layout before any parallel save-and-overwrite tasks start.
    if (entry.saveTo >= 0 && leaving.key >= 0)
    {
        const uint32_t before = leaving.key / s.experts;
        auto* slot = s.memory + uint64_t(at) * s.slotBytes;
        for (int i = 2; i >= 0; --i)
        {
            auto* dst = slot + s.offsets[before][i];
            const auto& w = *s.views[before][i];
            if (leaving.packed && leaving.data[i] != dst)
            {
                std::memmove(dst, leaving.data[i], w.rows * w.rowBytes);
                leaving.data[i] = dst;
            }
        }
    }
	std::copy_n(leaving.data, 3, entry.old);
	entry.worth = urgent ? now : now - 3; // A wrong guess is among the first to leave.
	entry.ticket = s.ticket + ahead;
	s.place[key] = at;
	s.filled += !s.written[at];
	s.written[at] = 1;
    if (CanReadWholeExpert(s, entry, layer))
    {
        if (urgent && !s.inOrder)
            s.tasks.push_front({at, 3});
        else
            s.tasks.push_back({at, 3});
        return at;
    }
	for (int piece = 0; piece < 3; piece++)
		if (urgent && !s.inOrder)
			s.tasks.push_front({ at, piece });
		else
			s.tasks.push_back({ at, piece });
	return at;
}

// Starts a layer: the entries of the experts it needs, read or on the way.
inline std::vector<int32_t> AskExperts(ExpertCache& s, uint32_t layer, const std::vector<uint32_t>& needed)
{
	std::vector<int32_t> list;
	{
		std::lock_guard<std::mutex> hold(s.lock);
		s.tokens += layer == 0;
		s.ticket++;
		// Guesses that were wrong and that no reader took yet.
		std::erase_if(s.tasks, [&](const auto& task)
		{
			CachedExpert& entry = s.entries[task.first];
			if (entry.key >= 0 && (entry.started || entry.ticket >= s.ticket || (entry.key / s.experts == layer && std::find(needed.begin(), needed.end(), entry.key % s.experts) != needed.end())))
				return false;
			if (entry.key >= 0)
			{
				s.place[entry.key] = -1;
				if (entry.saveTo >= 0) // No piece of it was copied: the expert that was here is lost.
					FreeCardSlot(GetCardStore(), entry.saveTo);
				if (entry.loadFrom >= 0)
				{
					EndCardLoad(GetCardStore(), entry.loadFrom);
					GetCardStore().slots[entry.loadFrom].worth = (double)s.tokens / s.life - 3; // It is only there again.
				}
			}
			entry.key = -1;
			return true;
		});
		// Those at hand first, so that none of them leaves to make room for another.
		for (uint32_t e : needed)
		{
			int32_t at = s.place[(size_t)layer * s.experts + e];
			if (at < 0)
				continue;
			s.hits += s.entries[at].done == 3;
			s.early += s.entries[at].done < 3;
			if (s.countOnce) // Only held: the use is counted below.
				s.entries[at].ticket = std::max(s.entries[at].ticket, s.ticket);
			else
				AskExpert(s, layer, e, 0);
		}
		for (uint32_t e : needed)
		{
			s.misses += s.place[(size_t)layer * s.experts + e] < 0;
			list.push_back(AskExpert(s, layer, e, 0));
		}
		if (s.inOrder) // The guesses that were right and are in the queue, then the others, all before what is not of this layer.
			std::stable_partition(s.tasks.begin(), s.tasks.end(), [&](const auto& task) { return std::find(list.begin(), list.end(), task.first) != list.end(); });
	}
	s.room.notify_all();
	return list;
}

// The worth of an expert used by these tokens of a block, the first of them being s.tokens: what AskExpert would have given.
inline double GetBlockWorth(const ExpertCache& s, const std::vector<uint32_t>& tokens)
{
	double sum = 0, last = tokens.back();
	for (uint32_t t : tokens)
		sum += std::exp2(((double)t - last) / s.life);
	return std::log2(sum) + ((double)s.tokens + last) / s.life;
}

struct StreamedExpert
{
	uint32_t expert = 0;
	double worth = 0;
	const uint8_t* data[3] = {};
	int32_t at = -1;
};

// Copies to the cache the experts of a block that came straight from the disk and are worth more than what is there, so that
// the answer does not read them again. Never with experts on the card: those move by the readers.
inline void KeepStreamed(ExpertCache& s, uint32_t layer, std::vector<StreamedExpert>& list)
{
	{
		std::lock_guard<std::mutex> hold(s.lock);
		for (StreamedExpert& one : list)
		{
			int32_t key = (int32_t)(layer * s.experts + one.expert);
			if (s.place[key] >= 0)
			{
				double& worth = s.entries[s.place[key]].worth;
				double top = std::max(worth, one.worth);
				worth = top + std::log2(std::exp2(worth - top) + std::exp2(one.worth - top));
				continue;
			}
			for (size_t i = 0; i < s.entries.size(); i++)
			{
				const CachedExpert& entry = s.entries[i];
				if (s.closed[i])
					continue;
				if (entry.key < 0)
				{
					one.at = (int32_t)i;
					break;
				}
				if (entry.done == 3 && entry.ticket < s.ticket && entry.worth < one.worth && (one.at < 0 || entry.worth < s.entries[one.at].worth))
					one.at = (int32_t)i;
			}
			if (one.at < 0)
				continue;
			CachedExpert& entry = s.entries[one.at];
			if (entry.key >= 0)
				s.place[entry.key] = -1;
			entry = CachedExpert{};
			entry.key = key;
			entry.worth = one.worth;
			entry.ticket = s.ticket; // Nobody takes its room during the copy.
			s.place[key] = one.at;
			s.filled += !s.written[one.at];
			s.written[one.at] = 1;
			s.kept++;
		}
	}
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t i = 0; i < (int64_t)list.size() * 3; i++)
	{
		const StreamedExpert& one = list[i / 3];
		if (one.at < 0)
			continue;
		const WeightView& w = *s.views[layer][i % 3];
		uint8_t* to = s.memory + (uint64_t)one.at * s.slotBytes + s.offsets[layer][i % 3];
		memcpy(to, one.data[i % 3], w.rows * w.rowBytes);
		s.entries[one.at].data[i % 3] = to;
	}
	std::lock_guard<std::mutex> hold(s.lock);
	for (const StreamedExpert& one : list)
		if (one.at >= 0)
			s.entries[one.at].done = 3;
}

// Opens or closes rooms until `want` are open, never less than `least`. A room in use stays for the next call. The ones
// closed are the empty ones, then those whose expert is worth least; their memory goes back to the system.
// Called by one thread only: a room it closed is not opened by another before its memory is given back.
// Returns the rooms open.
inline uint32_t FitExpertCache(ExpertCache& s, uint32_t want, uint32_t mostAtOnce = 64)
{
	std::vector<uint32_t> gone;
	uint32_t open = 0;
	{
		std::lock_guard<std::mutex> hold(s.lock);
		want = std::clamp<uint32_t>(want, s.least, (uint32_t)s.entries.size());
		open = s.open;
		for (size_t i = 0; i < s.entries.size() && open < want; i++)
			if (s.closed[i])
			{
				s.closed[i] = 0;
				open++;
				s.opens++;
			}
		for (uint32_t done = 0; open > want && done < mostAtOnce; done++)
		{
			int32_t at = -1;
			for (size_t i = 0; i < s.entries.size(); i++)
			{
				const CachedExpert& entry = s.entries[i];
				if (s.closed[i])
					continue;
				if (entry.key < 0 && !s.written[i]) // Costs nothing.
				{
					at = (int32_t)i;
					break;
				}
				bool free = entry.key < 0 || (entry.done == 3 && entry.ticket < s.ticket);
				if (free && (at < 0 || (entry.key < 0 && s.entries[at].key >= 0) || (entry.key >= 0 && s.entries[at].key >= 0 && entry.worth < s.entries[at].worth)))
					at = (int32_t)i;
			}
			if (at < 0)
				break;
			CachedExpert& entry = s.entries[at];
			if (entry.key >= 0)
				s.place[entry.key] = -1;
			entry = CachedExpert{};
			s.closed[at] = 1;
			open--;
			s.closes++;
			if (s.written[at])
			{
				s.written[at] = 0;
				s.filled--;
				gone.push_back((uint32_t)at);
			}
		}
		s.open = open;
	}
#ifdef __linux__
	for (uint32_t at : gone)
		madvise(s.memory + (uint64_t)at * s.slotBytes, s.slotBytes, MADV_DONTNEED);
#endif
	return open;
}

inline void GuessExperts(ExpertCache& s, uint32_t layer, const std::vector<uint32_t>& experts, uint32_t ahead)
{
	{
		std::lock_guard<std::mutex> hold(s.lock);
		for (uint32_t e : experts)
			AskExpert(s, layer, e, ahead);
	}
	s.room.notify_all();
}

// The router of `layer` spoke: what each guess of it lacked, for the guesses of the next token.
inline void LearnShift(ExpertCache& s, uint32_t layer, uint32_t layers, const float* share)
{
	for (uint32_t a = 0; a < s.ahead && s.learn > 0; a++)
	{
		std::vector<float>& guess = s.guessed[(size_t)a * layers + layer];
		std::vector<float>& shift = s.shift[(size_t)a * layers + layer];
		if (guess.empty())
			continue;
		bool first = shift.empty();
		shift.resize(s.experts);
		for (uint32_t e = 0; e < s.experts; e++)
		{
			float lacked = std::log(std::max(share[e], 1e-30f)) - guess[e];
			shift[e] = first ? lacked : shift[e] + s.learn * (lacked - shift[e]);
		}
		guess.clear();
	}
}

// Which of `left` (places in the list of AskExperts) go now: those already read, or, when none is, the first that arrive
// (firstReady) or all of them once they are. They leave `left`.
inline std::vector<uint32_t> TakeCached(ExpertCache& s, const std::vector<int32_t>& list, std::vector<uint32_t>& left)
{
	std::unique_lock<std::mutex> hold(s.lock);
	auto there = [&](uint32_t i) { return s.entries[list[i]].done == 3; };
	std::vector<uint32_t> taken;
	for (uint32_t i : left)
		if (there(i))
			taken.push_back(i);
	if (taken.empty())
	{
		s.ready.wait(hold, [&] { return s.firstReady ? std::any_of(left.begin(), left.end(), there) : std::all_of(left.begin(), left.end(), there); });
		std::copy_if(left.begin(), left.end(), std::back_inserter(taken), there);
	}
	std::erase_if(left, [&](uint32_t i) { return std::find(taken.begin(), taken.end(), i) != taken.end(); });
	return taken;
}
