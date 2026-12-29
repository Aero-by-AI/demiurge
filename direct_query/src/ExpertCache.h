#pragma once
// The routed experts in memory of our own, for a computer that cannot hold the model: the ones
// used most and last stay, the others are read straight from the disk by a few threads while
// the ones at hand are multiplied. The system would drop its copies without knowing who is needed,
// and give them back page by page.
//
// Off until OpenExpertCache. Only the bytes of the file go in: the result is the same with it or without.

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "ExpertStream.h"

struct CachedExpert
{
	int32_t key = -1;    // layer * experts + expert.
	uint8_t done = 0;    // Pieces read: gate, up, down.
	uint8_t started = 0; // Pieces a reader took.
	uint32_t ticket = 0; // The last layer run it is for: until then it stays.
	double worth = 0;    // Grows with each use and fades with the tokens: the lowest leaves first.
	const uint8_t* data[3] = {};
};

struct ExpertCache
{
	const GgufFile* file = nullptr;
	std::vector<std::array<const WeightView*, 3>> views; // [layers]
	uint32_t experts = 0;
	uint8_t* memory = nullptr;
	uint64_t pieceBytes = 0;
	std::vector<CachedExpert> entries;
	std::vector<int32_t> place; // [layers * experts] its entry, or -1.
	std::deque<std::pair<int32_t, int>> tasks; // Entry and piece, the urgent ones in front.
	double life = 16;     // Tokens in which a use loses half its worth. 64 kept old experts too long in a long talk.
	uint32_t guesses = 0; // Experts of each layer ahead to read before its router speaks.
	uint32_t ahead = 1;   // Layers ahead.
	float learn = 0;      // Share of the error of the last token that corrects the next guess. 0: no correction.
	std::vector<std::vector<float>> guessed, shift; // [(ahead - 1) * layers + layer][experts] scores guessed last, and what they lacked.
	uint32_t ticket = 0;
	uint64_t tokens = 0, hits = 0, misses = 0, early = 0; // early: read ahead and then needed.
	std::mutex lock;
	std::condition_variable room, ready;
};

// Never destroyed: its readers wait for work until the program ends.
inline ExpertCache& GetExpertCache()
{
	static ExpertCache* cache = new ExpertCache;
	return *cache;
}

inline void RunCacheReader(ExpertCache& s)
{
	std::unique_lock<std::mutex> hold(s.lock);
	for (;;)
	{
		s.room.wait(hold, [&] { return !s.tasks.empty(); });
		auto [at, piece] = s.tasks.front();
		s.tasks.pop_front();
		CachedExpert& entry = s.entries[at];
		entry.started++;
		const WeightView& w = *s.views[entry.key / s.experts][piece];
		uint32_t expert = entry.key % s.experts;
		uint8_t* buffer = s.memory + ((uint64_t)at * 3 + piece) * s.pieceBytes;
		hold.unlock();
		const uint8_t* data = ReadPiece(s.file->shards[w.shard], w, expert, false, buffer);
		hold.lock();
		entry.data[piece] = data;
		if (++entry.done == 3)
			s.ready.notify_all();
	}
}

inline bool OpenExpertCache(const Model& model, uint64_t bytes, uint32_t readers)
{
#ifdef __linux__
	ExpertCache& s = GetExpertCache();
	const ModelConfig& c = model.config;
	uint64_t most = 0;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		const LayerWeights& layer = model.layers[i];
		s.views.push_back({ &layer.expertGate, &layer.expertUp, &layer.expertDown });
		for (const WeightView* view : s.views.back())
		{
			const GgufTensor* tensor = FindTensor(model.file, view->tensor);
			if (!tensor || tensor->edited || model.file.shards[view->shard].direct < 0)
				return false;
			most = std::max(most, view->rows * view->rowBytes);
		}
	}
	s.file = &model.file;
	s.experts = c.experts;
	s.pieceBytes = (most / DISK_PAGE + 2) * DISK_PAGE;
	uint64_t count = bytes / (3 * s.pieceBytes);
	if (count < 8 * c.expertsUsed)
		return false;
	const uint64_t LARGE = 2 << 20;
	uint64_t whole = count * 3 * s.pieceBytes + LARGE;
	void* memory = mmap(nullptr, whole, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (memory == MAP_FAILED)
		return false;
	s.memory = (uint8_t*)(((uintptr_t)memory + LARGE - 1) / LARGE * LARGE);
	madvise(s.memory, whole - LARGE, MADV_HUGEPAGE);
	s.place.assign((size_t)c.layers * c.experts, -1);
	s.entries.resize(count);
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
// Returns the bytes held.
inline uint64_t HoldSharedWeights(const Model& model)
{
	uint64_t held = 0;
#ifdef __linux__
	for (const GgufTensor& tensor : model.file.tensors)
	{
		if (!tensor.data || tensor.bytes == 0 || tensor.name.find("_exps") != std::string::npos || tensor.name.find("token_embd") != std::string::npos)
			continue;
		uintptr_t first = (uintptr_t)tensor.data / DISK_PAGE * DISK_PAGE;
		if (mlock((void*)first, (uintptr_t)tensor.data + tensor.bytes - first) == 0)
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
	if (!urgent && s.tasks.size() > s.entries.size() / 4)
		return -1;
	for (size_t i = 0; i < s.entries.size(); i++)
	{
		const CachedExpert& entry = s.entries[i];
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
	if (entry.key >= 0)
		s.place[entry.key] = -1;
	entry = CachedExpert{};
	entry.key = key;
	entry.worth = urgent ? now : now - 3; // A wrong guess is among the first to leave.
	entry.ticket = s.ticket + ahead;
	s.place[key] = at;
	for (int piece = 0; piece < 3; piece++)
		if (urgent)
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
				s.place[entry.key] = -1;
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
			AskExpert(s, layer, e, 0);
		}
		for (uint32_t e : needed)
		{
			s.misses += s.place[(size_t)layer * s.experts + e] < 0;
			list.push_back(AskExpert(s, layer, e, 0));
		}
	}
	s.room.notify_all();
	return list;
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

// Which of `left` (places in the list of AskExperts) go now: those already read, or, when none is, all of them
// once they are. They leave `left`.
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
		s.ready.wait(hold, [&] { return std::all_of(left.begin(), left.end(), there); });
		taken = left;
	}
	std::erase_if(left, [&](uint32_t i) { return std::find(taken.begin(), taken.end(), i) != taken.end(); });
	return taken;
}
