#pragma once
#include "EnginePath.h"
// What the engine learns by working, kept in files, one folder for each model. Off until OpenLearned.
//
//   place:  the exact state after some tokens. A text that starts with the same tokens goes on from there and does not
//           read them again. One at the end of each answer, and one where two texts parted, once a beginning comes back.
//   paths:  after these 3, 6 or 12 tokens came this one, and how often that held. They become guesses, several words at a
//           time, that the model checks in one block (Predict.h): the answer is the one it gives alone, word by word.
//   warm:   the experts that were in memory at a place and the correction of the route guess, to not start cold.
//   cost:   what checking one more guess takes, in words, on this machine with this model. It decides when a guess pays.
//
// A place holds only for the program, the weights and the origin that made it, and only while its checksums hold: weights
// edited or another build start over. Paths hold for the model: a wrong one costs time, never a word.
// The files have the words of the talks. The folder opens only to its owner.
//
// A place file: head, all its tokens, then the attention rows of the tokens after its parent, then the parts of fixed size
// (linear memories, convolutions, PLE, warm experts). These come last: cut off, the file still serves the ones after it.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include "Predict.h"

constexpr uint32_t LEARN_LEAST = 64;         // Fewer tokens than this are not worth a place.
constexpr uint32_t LEARN_LISTS = 4;          // Of each attention layer: keys, values, index keys, block keys.
constexpr uint32_t PATH_ORDERS = 3;
constexpr uint32_t PATH_TOKENS[PATH_ORDERS] = { 3, 6, 12 }; // Tokens behind the one to guess.
constexpr uint32_t PATH_LOOK = 8;            // Slots looked at for a key.
constexpr uint32_t PATH_BITS = 20;           // 2^20 slots of 16 bytes: 16 MB.
constexpr double LEARN_HALF_DAYS = 14;       // In this time without use a place loses half its worth.

struct PlaceHead
{
	char magic[8] = { 'D', 'Q', 'P', 'L', 'A', 'C', '0', '1' };
	uint64_t program = 0;  // Of the program and the weights.
	uint64_t origin = 0;   // 0: the model alone. Else, of the memory that fired before the first word.
	uint64_t id = 0;       // Of the origin and all the tokens.
	uint64_t parent = 0;   // The place that has the rows before `from`; 0: none.
	uint32_t tokens = 0;
	uint32_t from = 0;     // The first token whose attention rows are here.
	uint32_t pleNext = 0;
	uint32_t shared = 0;   // Two texts parted here.
	uint64_t rowsBytes = 0;
	uint64_t fixedBytes = 0;
	uint64_t tokensHash = 0, rowsHash = 0, fixedHash = 0;
	uint64_t reserved[3] = {};
	uint64_t headHash = 0; // Of all above.
	// Changes with use, out of the checksum.
	uint64_t uses = 0;
	uint64_t used = 0;     // Last time, in seconds.
};

struct RowsHead // Before the lists of an attention layer.
{
	uint32_t kept = 0;
	uint32_t half = 0; // A bit for each list: 16-bit floats, when they hold every number exactly.
	uint64_t counts[LEARN_LISTS] = {};
};

struct Place
{
	PlaceHead head;
	std::vector<int32_t> tokens;
	std::string path;
	bool fixed = false; // The parts of fixed size are still there: it can be taken up.
	uint64_t bytes = 0;
};

struct PathSlot
{
	uint64_t key = 0;
	int32_t token = -1;
	uint16_t right = 0, wrong = 0;
};

struct LearnedNumbers // Of the model on this machine. In the file of the paths.
{
	uint64_t reused = 0;                          // Tokens that were not read again.
	uint64_t taken = 0;                           // Times a place was taken up.
	double readSeconds = 0;                       // Spent on what was read, and
	uint64_t readTokens = 0;                      // how much it was: what a reused token saves.
	uint64_t guesses = 0, right = 0, words = 0;   // Checked, right, and all the words of the answers.
	uint64_t tried[PATH_ORDERS] = {}, held[PATH_ORDERS] = {}; // Paths met again, and how many still led to the same token.
	double plainSeconds = 0, plainRounds = 0;     // Rounds with no guess: the latest weigh most.
	double extraSeconds = 0, extraGuesses = 0;    // What the guesses added to a round.
	uint64_t answers = 0;
	uint64_t reserved[7] = {};
};

struct WarmExpert
{
	int32_t key = -1;
	float worth = 0; // Against the clock of the cache when it was written.
};

struct Learned
{
	bool on = false;
	std::string folder, name;
	uint64_t program = 0;
	uint64_t mostBytes = 2ull << 30;  // Of all the files of the model.
	uint64_t leastFree = 3ull << 30;  // Of the disk.
	int lock = -1;
	std::vector<Place> places;
	std::vector<PathSlot> paths;
	LearnedNumbers numbers;
	bool changed = false;             // The paths, since they were last written.
	std::vector<WarmExpert> warm;     // Still to bring, the ones worth most first.
	size_t warmNext = 0, warmed = 0;
	std::string problem;              // The last file that could not be written or read. No answer depends on it.
	double loadSeconds = 0, saveSeconds = 0;
};

inline Learned& GetLearned()
{
	static Learned learned;
	return learned;
}

// ---- Which model this is.

// Size and 256 samples of each file: the name and the folder of a model may change, what is in it does not.
// `written` also takes the time of the last change: an edit of one weight may fall between the samples.
inline uint64_t HashModel(const Model& model, bool written)
{
	uint64_t key = 14695981039346656037ull;
	std::vector<char> piece(4096);
	for (const MappedFile& shard : model.file.shards)
	{
		std::error_code failed;
		uint64_t size = std::filesystem::file_size(shard.path, failed);
		key = HashBytes(&size, 8, key);
		if (written)
		{
			auto time = std::filesystem::last_write_time(shard.path, failed).time_since_epoch().count();
			key = HashBytes(&time, sizeof(time), key);
		}
		std::ifstream file(shard.path, std::ios::binary);
		for (uint64_t i = 0; i < 256; i++)
		{
			file.clear();
			file.seekg((std::streamoff)(size / 256 * i));
			file.read(piece.data(), (std::streamsize)piece.size());
			key = HashBytes(piece.data(), (size_t)std::max<std::streamsize>(0, file.gcount()), key);
		}
	}
	return key;
}

inline uint64_t HashProgram(const Model& model)
{
	std::ifstream program(EnginePath(), std::ios::binary);
	std::string code((std::istreambuf_iterator<char>(program)), std::istreambuf_iterator<char>());
	return HashBytes(code.data(), code.size(), HashModel(model, true));
}

inline std::string WriteKey(uint64_t key)
{
	char text[20];
	snprintf(text, sizeof(text), "%016llx", (unsigned long long)key);
	return text;
}

inline uint64_t GetNow()
{
	return (uint64_t)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// ---- Places.

inline uint64_t HashPlace(uint64_t origin, const int32_t* tokens, size_t count)
{
	uint64_t id = HashBytes(tokens, count * 4, HashBytes(&origin, 8));
	return id ? id : 1;
}

inline uint64_t GetRowsAt(const PlaceHead& head)
{
	return sizeof(PlaceHead) + (uint64_t)head.tokens * 4;
}

inline uint64_t HashHead(const PlaceHead& head)
{
	return HashBytes(&head, offsetof(PlaceHead, headHash));
}

inline bool ReadPlace(const std::string& path, Place& place)
{
	std::error_code failed;
	place = Place{};
	place.path = path;
	place.bytes = std::filesystem::file_size(path, failed);
	std::ifstream file(path, std::ios::binary);
	PlaceHead right;
	if (!file.read((char*)&place.head, sizeof(PlaceHead)) || memcmp(place.head.magic, right.magic, 8) != 0 || place.head.headHash != HashHead(place.head))
		return false;
	uint64_t rows = GetRowsAt(place.head) + place.head.rowsBytes;
	if (place.head.tokens == 0 || place.head.from >= place.head.tokens || place.bytes < rows)
		return false;
	place.tokens.resize(place.head.tokens);
	if (!file.read((char*)place.tokens.data(), (std::streamsize)place.tokens.size() * 4) || HashBytes(place.tokens.data(), place.tokens.size() * 4) != place.head.tokensHash)
		return false;
	place.fixed = place.bytes == rows + place.head.fixedBytes && place.head.fixedBytes > 0;
	return true;
}

inline void WriteUse(Place& place)
{
	std::fstream file(place.path, std::ios::binary | std::ios::in | std::ios::out);
	file.seekp(offsetof(PlaceHead, uses));
	file.write((const char*)&place.head.uses, 16);
}

inline size_t CountSame(const std::vector<int32_t>& a, const std::vector<int32_t>& b)
{
	size_t most = std::min(a.size(), b.size());
	return (size_t)(std::mismatch(a.begin(), a.begin() + most, b.begin()).first - a.begin());
}

inline Place* FindPlace(Learned& learned, uint64_t id)
{
	for (Place& place : learned.places)
		if (place.head.id == id && place.head.program == learned.program)
			return &place;
	return nullptr;
}

inline uint64_t CountBytes(const Learned& learned)
{
	uint64_t total = 0;
	for (const Place& place : learned.places)
		total += place.bytes;
	return total;
}

inline void DropPlace(Learned& learned, uint64_t id, uint64_t program)
{
	std::error_code failed;
	for (const Place& place : learned.places)
		if (place.head.id == id && place.head.program == program)
			std::filesystem::remove(place.path, failed);
	std::erase_if(learned.places, [&](const Place& place) { return place.head.id == id && place.head.program == program; });
}

// Leaves only what the places after it need.
inline void ThinPlace(Place& place)
{
	std::error_code failed;
	uint64_t rows = GetRowsAt(place.head) + place.head.rowsBytes;
	std::filesystem::resize_file(place.path, rows, failed);
	if (failed)
		return;
	place.bytes = rows;
	place.fixed = false;
}

// What a place saves for each byte: the tokens behind it, more if it was used, less the longer it was not.
inline double GetPlaceWorth(const Learned& learned, const Place& place)
{
	if (place.head.program != learned.program)
		return 0; // Of another program, or of weights that changed since.
	double days = (double)(GetNow() - std::min(GetNow(), place.head.used)) / 86400;
	return (1.0 + 3 * place.head.uses + 3 * place.head.shared) * place.head.tokens * std::exp2(-days / LEARN_HALF_DAYS) / (double)std::max<uint64_t>(1, place.bytes);
}

// Makes room for `more` bytes. False: there is none, whatever leaves. The place `but` stays, with those before it.
inline bool MakeRoom(Learned& learned, uint64_t more, uint64_t but)
{
	std::vector<uint64_t> needed;
	for (Place* place = FindPlace(learned, but); place && needed.size() <= learned.places.size(); place = FindPlace(learned, place->head.parent))
		needed.push_back(place->head.id);
	auto stays = [&](const Place& place) { return place.head.program == learned.program && std::find(needed.begin(), needed.end(), place.head.id) != needed.end(); };
	auto leads = [&](const Place& place) { return std::any_of(learned.places.begin(), learned.places.end(), [&](const Place& other) { return other.head.parent == place.head.id && other.head.program == place.head.program; }); };
	for (;;)
	{
		// Rows that lead nowhere go first: nothing can use them.
		for (bool again = true; again;)
		{
			again = false;
			for (const Place& place : learned.places)
				if (!place.fixed && !leads(place) && !stays(place))
				{
					uint64_t id = place.head.id, program = place.head.program;
					DropPlace(learned, id, program);
					again = true;
					break;
				}
		}
		std::error_code failed;
		uint64_t free = std::filesystem::space(learned.folder, failed).available;
		if (CountBytes(learned) + more <= learned.mostBytes && (failed || free >= more + learned.leastFree))
			return true;
		Place* worst = nullptr;
		for (Place& place : learned.places)
			if (place.fixed && place.head.id != but && (!worst || GetPlaceWorth(learned, place) < GetPlaceWorth(learned, *worst)))
				worst = &place;
		if (!worst)
			return false;
		uint64_t before = worst->bytes;
		if (leads(*worst) || stays(*worst))
			ThinPlace(*worst);
		else
			DropPlace(learned, worst->head.id, worst->head.program), before = 0;
		if (before && worst->bytes == before) // It could not be cut.
			return false;
	}
}

inline const std::vector<float>& GetRowList(const AttentionState& state, uint32_t list)
{
	return list == 0 ? state.keys : list == 1 ? state.values : list == 2 ? state.indexKeys : state.blockKeys;
}

// How many numbers a list has after `position` tokens.
inline uint64_t CountRowNumbers(const ModelConfig& c, uint32_t list, uint32_t position)
{
	return list < 2 ? (uint64_t)position * c.kvHeads * c.headDim : list == 2 ? (uint64_t)position * c.indexDim : (uint64_t)(position / c.blockSize) * c.indexDim;
}

// The experts now in memory, the ones worth most first.
inline std::vector<WarmExpert> ListWarm(ExpertCache& s)
{
	std::vector<WarmExpert> list;
	std::lock_guard<std::mutex> hold(s.lock);
	double now = (double)s.tokens / s.life;
	for (const CachedExpert& entry : s.entries)
		if (entry.key >= 0 && entry.done == 3)
			list.push_back({ entry.key, (float)(entry.worth - now) });
	std::sort(list.begin(), list.end(), [](const WarmExpert& a, const WarmExpert& b) { return a.worth > b.worth; });
	return list;
}

// Writes the place after `tokens`, that `run` holds. False: nothing was written; learned.problem says why, if it is a problem.
inline bool SavePlace(Learned& learned, const RunState& run, const std::vector<int32_t>& tokens, uint64_t origin, bool shared)
{
	double begin = GetSeconds();
	const ModelConfig& c = run.model->config;
	uint32_t count = (uint32_t)tokens.size();
	learned.problem.clear();
	if (!learned.on || count < LEARN_LEAST || count != run.position)
		return false;
	uint64_t id = HashPlace(origin, tokens.data(), count);
	Place* old = FindPlace(learned, id);
	if (old && old->fixed)
		return false;

	// The rows of the longest place on the way are not written again.
	PlaceHead head;
	head.program = learned.program;
	head.origin = origin;
	head.id = id;
	head.tokens = count;
	head.pleNext = run.pleNext;
	head.shared = shared;
	head.used = GetNow();
	if (old)
	{
		head.parent = old->head.parent;
		head.from = old->head.from;
	}
	else
		for (const Place& place : learned.places)
			if (place.head.program == learned.program && place.head.origin == origin && place.head.tokens < count && place.head.tokens > head.from && CountSame(place.tokens, tokens) == place.tokens.size())
			{
				head.parent = place.head.id;
				head.from = place.head.tokens;
			}

	std::vector<uint8_t> rows, fixed;
	for (uint32_t i = 0; i < c.layers; i++)
	{
		if (run.model->layers[i].linear)
			continue;
		const AttentionState& state = run.attention[i];
		RowsHead row;
		row.kept = state.kept;
		if (!state.past.empty() || state.indexFrom != 0 || state.seenFrom != 0)
			return false; // Its rows are in files, or hidden.
		for (uint32_t list = 0; list < LEARN_LISTS; list++)
		{
			const std::vector<float>& values = GetRowList(state, list);
			uint64_t from = CountRowNumbers(c, list, head.from);
			if (values.size() != CountRowNumbers(c, list, count))
			{
				learned.problem = "layer " + std::to_string(i) + " does not have the rows of " + std::to_string(count) + " tokens";
				return false;
			}
			row.counts[list] = values.size() - from;
			row.half |= (uint32_t)FitsHalf(values.data() + from, row.counts[list]) << list;
		}
		PackList(rows, &row, 1);
		for (uint32_t list = 0; list < LEARN_LISTS; list++)
		{
			const float* from = GetRowList(state, list).data() + CountRowNumbers(c, list, head.from);
			if (row.half >> list & 1)
				PackHalves(rows, from, row.counts[list]);
			else
				PackList(rows, from, row.counts[list]);
		}
	}
	for (uint32_t i = 0; i < c.layers; i++)
		if (run.model->layers[i].linear)
		{
			PackList(fixed, run.linear[i].conv.data(), run.linear[i].conv.size());
			PackList(fixed, run.linear[i].memory.data(), run.linear[i].memory.size());
		}
	PackList(fixed, run.pleHistory.data(), run.pleHistory.size());
	ExpertCache& cache = GetExpertCache();
	std::vector<WarmExpert> warm = ListWarm(cache);
	uint32_t counts[2] = { (uint32_t)warm.size(), 0 };
	for (const std::vector<float>& shift : cache.shift)
		counts[1] += !shift.empty();
	PackList(fixed, counts, 2);
	PackList(fixed, warm.data(), warm.size());
	for (uint32_t at = 0; at < cache.shift.size(); at++)
		if (!cache.shift[at].empty())
		{
			PackList(fixed, &at, 1);
			PackList(fixed, cache.shift[at].data(), cache.shift[at].size());
		}

	if (!MakeRoom(learned, GetRowsAt(head) + rows.size() + fixed.size(), old ? id : head.parent))
	{
		learned.problem = "no room on the disk for what was read";
		return false;
	}
	head.rowsBytes = rows.size();
	head.fixedBytes = fixed.size();
	head.tokensHash = HashBytes(tokens.data(), tokens.size() * 4);
	head.rowsHash = HashBytes(rows.data(), rows.size());
	head.fixedHash = HashBytes(fixed.data(), fixed.size());
	head.headHash = HashHead(head);
	Place place;
	place.head = head;
	place.tokens = tokens;
	place.path = learned.folder + "/" + WriteKey(id ^ learned.program) + ".place";
	place.fixed = true;
	place.bytes = GetRowsAt(head) + rows.size() + fixed.size();
	std::string part = place.path + ".part";
	std::ofstream out(part, std::ios::binary | std::ios::trunc);
	out.write((const char*)&head, sizeof(head));
	out.write((const char*)tokens.data(), (std::streamsize)tokens.size() * 4);
	out.write((const char*)rows.data(), (std::streamsize)rows.size());
	out.write((const char*)fixed.data(), (std::streamsize)fixed.size());
	out.close();
	std::error_code failed;
	if (out)
		std::filesystem::rename(part, place.path, failed);
	if (!out || failed)
	{
		std::filesystem::remove(part, failed);
		learned.problem = "could not write " + place.path;
		return false;
	}
	uint64_t parent = head.parent;
	std::erase_if(learned.places, [&](const Place& other) { return other.head.id == id && other.head.program == learned.program; });
	learned.places.push_back(std::move(place));

	// Of a talk that goes on, the last two answers can be taken up, and any place that proved useful.
	Place* before = FindPlace(learned, parent);
	for (Place* far = before ? FindPlace(learned, before->head.parent) : nullptr; far; far = FindPlace(learned, far->head.parent))
		if (far->fixed && !far->head.shared && far->head.uses == 0)
			ThinPlace(*far);
	learned.saveSeconds = GetSeconds() - begin;
	return true;
}

inline bool ReadPart(const Place& place, uint64_t at, uint64_t bytes, uint64_t hash, std::vector<uint8_t>& data)
{
	data.resize(bytes);
	std::ifstream file(place.path, std::ios::binary);
	file.seekg((std::streamoff)at);
	return file.read((char*)data.data(), (std::streamsize)bytes) && HashBytes(data.data(), data.size()) == hash;
}

// Puts in `run`, that must be empty, the state of a place. False: something is missing or damaged, and `bad` says which file.
inline bool FillFromPlace(Learned& learned, const Place& place, RunState& run, std::vector<WarmExpert>& warm, uint64_t& bad)
{
	const ModelConfig& c = run.model->config;
	std::vector<const Place*> chain = { &place };
	while (chain.back()->head.from > 0)
	{
		const Place* before = FindPlace(learned, chain.back()->head.parent);
		bad = chain.back()->head.id;
		if (!before || before->head.tokens != chain.back()->head.from || CountSame(before->tokens, place.tokens) != before->tokens.size())
			return false;
		chain.push_back(before);
	}
	std::vector<uint8_t> data;
	for (size_t n = chain.size(); n-- > 0;)
	{
		const Place& part = *chain[n];
		bad = part.head.id;
		if (!ReadPart(part, GetRowsAt(part.head), part.head.rowsBytes, part.head.rowsHash, data))
			return false;
		ReadingCursor cursor{ data.data(), data.data() + data.size() };
		for (uint32_t i = 0; i < c.layers; i++)
		{
			if (run.model->layers[i].linear)
				continue;
			AttentionState& state = run.attention[i];
			RowsHead row;
			const uint8_t* head = TakeList<uint8_t>(cursor, sizeof(row));
			if (!head)
				return false;
			memcpy(&row, head, sizeof(row)); // After 16-bit lists it may not be aligned.
			for (uint32_t list = 0; list < LEARN_LISTS; list++)
			{
				std::vector<float>& values = const_cast<std::vector<float>&>(GetRowList(state, list));
				uint64_t size = CountRowNumbers(c, list, part.head.tokens), had = values.size();
				bool half = row.half >> list & 1;
				const uint8_t* from = had + row.counts[list] == size ? TakeList<uint8_t>(cursor, row.counts[list] * (half ? 2 : 4)) : nullptr;
				if (!from && row.counts[list])
					return false;
				if (n == chain.size() - 1)
					values.reserve(CountRowNumbers(c, list, place.head.tokens));
				values.resize(size);
				if (!half)
					memcpy(values.data() + had, from, row.counts[list] * 4);
				for (uint64_t at = 0; half && at < row.counts[list]; at += 1 << 20) // OpenReals counts in 32 bits.
					OpenReals((const uint16_t*)from + at, true, 0, (uint32_t)std::min<uint64_t>(row.counts[list] - at, 1 << 20), values.data() + had + at);
			}
			state.kept = row.kept;
			state.blocks = part.head.tokens / c.blockSize;
		}
		if (!cursor.ok || cursor.at != cursor.end)
			return false;
	}
	bad = place.head.id;
	if (!ReadPart(place, GetRowsAt(place.head) + place.head.rowsBytes, place.head.fixedBytes, place.head.fixedHash, data))
		return false;
	ReadingCursor cursor{ data.data(), data.data() + data.size() };
	auto take = [&](std::vector<float>& values) // As long as an empty state has it.
	{
		if (const float* from = TakeList<float>(cursor, values.size()))
			memcpy(values.data(), from, values.size() * 4);
	};
	for (uint32_t i = 0; i < c.layers; i++)
		if (run.model->layers[i].linear)
		{
			take(run.linear[i].conv);
			take(run.linear[i].memory);
		}
	take(run.pleHistory);
	const uint32_t* counts = TakeList<uint32_t>(cursor, 2);
	const WarmExpert* list = counts ? TakeList<WarmExpert>(cursor, counts[0]) : nullptr;
	if (!cursor.ok)
		return false;
	warm.assign(list, list + counts[0]);
	ExpertCache& cache = GetExpertCache();
	for (uint32_t i = 0; i < counts[1]; i++)
	{
		const uint32_t* at = TakeList<uint32_t>(cursor, 1);
		const float* shift = at ? TakeList<float>(cursor, c.experts) : nullptr;
		if (!cursor.ok)
			return false;
		if (*at < cache.shift.size()) // Only the order of the readers depends on it.
			cache.shift[*at].assign(shift, shift + c.experts);
	}
	run.position = place.head.tokens;
	run.pleNext = place.head.pleNext;
	if (c.pleLayer >= 0)
		for (uint32_t back = std::min<uint32_t>(run.position, MAX_PLE_NGRAM - 1); back > 0; back--)
			PushToken(run.ngram, place.tokens[run.position - back]);
	return cursor.ok && cursor.at == cursor.end;
}

// The longest place that starts like `tokens` and leaves at least one to read, if it goes past the `held` ones. It takes
// the state of `run`. Returns its tokens, 0 for none: `run` is then as it was.
inline uint32_t TakePlace(Learned& learned, RunState& run, const std::vector<int32_t>& tokens, uint64_t origin, uint32_t held)
{
	double begin = GetSeconds();
	while (learned.on)
	{
		Place* best = nullptr;
		for (Place& place : learned.places)
			if (place.fixed && place.head.program == learned.program && place.head.origin == origin && place.head.tokens > (best ? best->head.tokens : held) && place.head.tokens < tokens.size() && CountSame(place.tokens, tokens) == place.tokens.size())
				best = &place;
		if (!best)
			return 0;
		RunState made;
		uint64_t bad = 0;
		std::vector<WarmExpert> warm;
		StartRun(made, *run.model, run.storage, run.maxContext);
		if (!FillFromPlace(learned, *best, made, warm, bad))
		{
			learned.problem = "a file of what was read is damaged, and left: " + WriteKey(bad ^ learned.program) + ".place";
			DropPlace(learned, bad, learned.program);
			continue;
		}
		made.sockets = run.sockets;
		run = std::move(made);
		best->head.uses++;
		best->head.used = GetNow();
		WriteUse(*best);
		learned.warm = std::move(warm);
		learned.warmNext = 0;
		learned.numbers.reused += best->head.tokens - held;
		learned.numbers.taken++;
		learned.changed = true;
		learned.loadSeconds = GetSeconds() - begin;
		return best->head.tokens;
	}
	return 0;
}

// Where `tokens` part from a text read before, if it is worth a place of its own: a beginning that came back once comes
// back again. 0: nowhere.
inline uint32_t FindShared(const Learned& learned, const std::vector<int32_t>& tokens, uint64_t origin, uint32_t held)
{
	size_t most = 0;
	for (const Place& place : learned.places)
		if (place.head.program == learned.program && place.head.origin == origin)
			most = std::max(most, CountSame(place.tokens, tokens));
	most = std::min(most, tokens.size() - 1);
	return learned.on && most >= held + LEARN_LEAST ? (uint32_t)most : 0;
}

// ---- Paths.

inline uint64_t HashPath(const std::vector<int32_t>& tokens, size_t end, uint32_t order)
{
	uint64_t key = HashBytes(tokens.data() + end - PATH_TOKENS[order], (size_t)PATH_TOKENS[order] * 4, 0x9E3779B97F4A7C15ull + order);
	key ^= key >> 29;
	key *= 0xBF58476D1CE4E5B9ull;
	key ^= key >> 32;
	return key ? key : 1;
}

inline PathSlot* FindPath(Learned& learned, uint64_t key)
{
	for (uint32_t i = 0; i < PATH_LOOK; i++)
	{
		PathSlot& slot = learned.paths[(key + i) & (learned.paths.size() - 1)];
		if (slot.key == key)
			return &slot;
	}
	return nullptr;
}

// Takes the tokens from `from` on as what came after the ones before them.
inline void LearnPaths(Learned& learned, const std::vector<int32_t>& tokens, size_t from)
{
	if (!learned.on)
		return;
	for (size_t at = from; at < tokens.size(); at++)
		for (uint32_t order = 0; order < PATH_ORDERS && PATH_TOKENS[order] <= at; order++)
		{
			uint64_t key = HashPath(tokens, at, order);
			PathSlot* slot = FindPath(learned, key);
			if (slot)
			{
				bool right = slot->token == tokens[at];
				learned.numbers.tried[order]++;
				learned.numbers.held[order] += right;
				if (right ? ++slot->right == UINT16_MAX : ++slot->wrong == UINT16_MAX)
					slot->right /= 2, slot->wrong /= 2;
				if (slot->wrong > slot->right) // The other one is now the likely one.
					*slot = { key, tokens[at], 1, slot->right };
				continue;
			}
			slot = &learned.paths[key & (learned.paths.size() - 1)];
			for (uint32_t i = 1; i < PATH_LOOK && slot->key; i++) // An empty slot, or the one that knows least.
			{
				PathSlot& other = learned.paths[(key + i) & (learned.paths.size() - 1)];
				if (!other.key || other.right < slot->right)
					slot = &other;
			}
			*slot = { key, tokens[at], 1, 0 };
		}
	learned.changed = learned.changed || from < tokens.size();
}

// The token that most likely comes after `tokens`, and how likely: what this path did so far, and, while it did little,
// what paths of its length do in this model. -1: nothing known.
inline int32_t GuessPath(Learned& learned, const std::vector<int32_t>& tokens, double& chance)
{
	int32_t guess = -1;
	chance = 0;
	for (uint32_t order = 0; order < PATH_ORDERS && PATH_TOKENS[order] <= tokens.size(); order++)
		if (const PathSlot* slot = FindPath(learned, HashPath(tokens, tokens.size(), order)))
		{
			double usual = (learned.numbers.held[order] + 1.0) / (learned.numbers.tried[order] + 3.0);
			double seen = slot->right - 1.0 + slot->wrong; // The first time it only came, it was not foretold.
			double mine = (slot->right - 1.0 + 2 * usual) / (seen + 2);
			if (mine >= chance) // Of two as likely, the longer path.
			{
				guess = slot->token;
				chance = mine;
			}
		}
	return guess;
}

// What a guesser must claim for GetRealChance to give `chance`.
inline float ClaimChance(double chance, bool first)
{
	double p = std::clamp(chance, 1e-3, 0.999);
	return (float)(1 / (1 + std::exp(-(std::log(p / (1 - p)) + 0.374 + (first ? 0 : 0.658)) / 0.576)));
}

// The part of a word that one more guess takes to check, here. Before it is known, with the weight of 16 guesses: as measured
// with every expert in memory (CHECK_COST), and about a whole word when they come from the disk, by how many do not fit.
// Measured on a Ryzen AI Max+ 395, 6 GB of cache for 34 GB of experts: 0.9 to 1.3. From 1 on no guess pays, however right.
inline double GetCheckCost(const LearnedNumbers& n)
{
	const ExpertCache& cache = GetExpertCache();
	double fits = cache.entries.empty() ? 1 : std::min(1.0, (double)cache.open / std::max<size_t>(1, cache.place.size()));
	double start = CHECK_COST + (1 - CHECK_COST) * (1 - fits), plain = n.plainRounds > 8 ? n.plainSeconds / n.plainRounds : 0;
	return plain <= 0 ? start : std::max(0.1, (16 * start + n.extraSeconds / plain) / (16 + n.extraGuesses));
}

// Above this only one answer in LEARN_TRY makes guesses, the surest and few: the machine may have changed.
constexpr double LEARN_DEAR = 0.85;
constexpr uint64_t LEARN_TRY = 8;
constexpr uint32_t LEARN_TRY_MOST = 3;

inline void LearnRound(LearnedNumbers& n, const PredictRound& round)
{
	constexpr double FADE = 0.995; // The machine may be calm now and busy later: about the last 200 rounds count.
	n.words += round.accepted + 1;
	n.guesses += round.guesses;
	n.right += round.accepted;
	if (!round.guesses)
	{
		n.plainSeconds = n.plainSeconds * FADE + round.seconds;
		n.plainRounds = n.plainRounds * FADE + 1;
	}
	else if (n.plainRounds > 8)
	{
		n.extraSeconds = n.extraSeconds * FADE + round.seconds - n.plainSeconds / n.plainRounds;
		n.extraGuesses = n.extraGuesses * FADE + round.guesses;
	}
}

// Guesses by the paths for one answer. `tokens`: the whole text, whose last `fresh` tokens RunPredict reads now.
struct PathGuesser
{
	std::vector<int32_t> text;
	size_t known = 0; // Of `text`: not guesses.
	size_t skip = 0;  // Tokens that RunPredict tells and `text` already has.
	Guesser guesser;
};

inline void StartPathGuesser(PathGuesser& g, Learned& learned, const std::vector<int32_t>& tokens, size_t fresh)
{
	g.text = tokens;
	g.known = tokens.size();
	g.skip = fresh - 1; // It leaves out the first one.
	g.guesser.wide = false;
	g.guesser.callCost = 0;
	auto next = [&g, &learned](bool first, int32_t& guess, float& chance)
	{
		double real = 0;
		guess = GuessPath(learned, g.text, real);
		chance = guess < 0 ? 0 : ClaimChance(real, first);
	};
	g.guesser.start = [&g, next](const int32_t* tokens, const float*, uint32_t count, int32_t& guess, float& chance)
	{
		g.text.resize(g.known);
		size_t old = std::min<size_t>(g.skip, count);
		g.skip -= old;
		g.text.insert(g.text.end(), tokens + old, tokens + count);
		g.known = g.text.size();
		next(true, guess, chance);
	};
	g.guesser.follow = [&g, next](int32_t token, int32_t& guess, float& chance)
	{
		g.text.push_back(token);
		next(false, guess, chance);
	};
}

struct PathsHead
{
	char magic[8] = { 'D', 'Q', 'P', 'A', 'T', 'H', '0', '1' };
	uint64_t slots = 0;
	uint64_t hash = 0; // Of all that comes after the head.
	LearnedNumbers numbers;
};

inline void SavePaths(Learned& learned)
{
	if (!learned.on || !learned.changed)
		return;
	std::vector<PathSlot> used; // Only the slots in use: the file grows with what is known.
	for (const PathSlot& slot : learned.paths)
		if (slot.key)
			used.push_back(slot);
	PathsHead head;
	head.slots = used.size();
	head.numbers = learned.numbers;
	head.hash = HashBytes(used.data(), used.size() * sizeof(PathSlot), HashBytes(&head.numbers, sizeof(head.numbers)));
	std::string path = learned.folder + "/paths", part = path + ".part";
	std::ofstream out(part, std::ios::binary | std::ios::trunc);
	out.write((const char*)&head, sizeof(head));
	out.write((const char*)used.data(), (std::streamsize)(used.size() * sizeof(PathSlot)));
	out.close();
	std::error_code failed;
	if (out)
		std::filesystem::rename(part, path, failed);
	if (!out || failed)
		learned.problem = "could not write " + path;
	else
		learned.changed = false;
}

inline void ReadPaths(Learned& learned)
{
	learned.paths.assign((size_t)1 << PATH_BITS, PathSlot{});
	learned.numbers = LearnedNumbers{};
	std::ifstream file(learned.folder + "/paths", std::ios::binary);
	PathsHead head, right;
	if (!file.read((char*)&head, sizeof(head)) || memcmp(head.magic, right.magic, 8) != 0 || head.slots > learned.paths.size())
		return;
	std::vector<PathSlot> used(head.slots);
	if (!file.read((char*)used.data(), (std::streamsize)(used.size() * sizeof(PathSlot))) || head.hash != HashBytes(used.data(), used.size() * sizeof(PathSlot), HashBytes(&head.numbers, sizeof(head.numbers))))
	{
		learned.problem = "the paths are damaged: they start over";
		return;
	}
	learned.numbers = head.numbers;
	for (const PathSlot& slot : used)
		for (uint32_t i = 0; i < PATH_LOOK; i++)
		{
			PathSlot& at = learned.paths[(slot.key + i) & (learned.paths.size() - 1)];
			if (at.key)
				continue;
			at = slot;
			break;
		}
}

// ---- Warm experts.

// Brings up to 32 experts of the list, while nobody asks anything. 0: there is no more, or no room for them now.
inline uint32_t WarmSome(Learned& learned)
{
	ExpertCache& s = GetExpertCache();
	std::vector<std::pair<int32_t, float>> asked;
	if (!learned.on || s.entries.empty())
		return 0;
	{
		std::lock_guard<std::mutex> hold(s.lock);
		uint32_t room = 0; // Only empty rooms: what is there now is of now.
		for (size_t i = 0; i < s.entries.size(); i++)
			room += s.entries[i].key < 0 && (s.closed.empty() || !s.closed[i]);
		room = std::min({ room, 32u, s.open / 4 });
		while (asked.size() < room && learned.warmNext < learned.warm.size())
		{
			const WarmExpert& one = learned.warm[learned.warmNext++];
			if (one.key < 0 || (size_t)one.key >= s.place.size() || s.place[one.key] >= 0)
				continue;
			int32_t at = AskExpert(s, one.key / s.experts, one.key % s.experts, 1);
			if (at >= 0)
				asked.push_back({ at, one.worth });
		}
	}
	s.room.notify_all();
	std::unique_lock<std::mutex> hold(s.lock);
	s.ready.wait(hold, [&] { return std::all_of(asked.begin(), asked.end(), [&](const auto& one) { return s.entries[one.first].done == 3; }); });
	for (const auto& [at, worth] : asked)
		s.entries[at].worth = worth + (double)s.tokens / s.life;
	learned.warmed += asked.size();
	return (uint32_t)asked.size();
}

// Until an order comes on stdin, or there is nothing to do. The cache may still be growing (ResourceManager.h): it waits for it up to 20 s.
inline void WarmUntilAsked(Learned& learned)
{
#ifdef __linux__
	pollfd in = { 0, POLLIN, 0 };
	for (int calm = 0; learned.on && learned.warmNext < learned.warm.size() && calm < 40;)
	{
		bool brought = WarmSome(learned) > 0;
		calm = brought ? 0 : calm + 1;
		bool grows = GetExpertCache().open < GetExpertCache().entries.size();
		if (poll(&in, 1, brought ? 0 : 500) != 0 || (!brought && !grows))
			return;
	}
#endif
}

// ---- The folder.

inline bool OpenLearned(Learned& learned, const Model& model, const std::string& root, std::string& error)
{
#ifdef __linux__
	std::error_code failed;
	std::string stem = std::filesystem::path(model.file.shards[0].path).stem().string();
	if (size_t cut = stem.find("-00001-of-"); cut != std::string::npos)
		stem.resize(cut);
	learned.name = stem;
	learned.folder = root + "/" + stem + "-" + WriteKey(HashModel(model, false)).substr(0, 12);
	std::filesystem::create_directories(learned.folder, failed);
	std::filesystem::permissions(learned.folder, std::filesystem::perms::owner_all, failed);
	learned.lock = open((learned.folder + "/lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
	if (learned.lock < 0 || flock(learned.lock, LOCK_EX | LOCK_NB) != 0)
	{
		error = learned.lock < 0 ? "cannot write in " + learned.folder : "another engine is learning in " + learned.folder;
		return false;
	}
	learned.program = HashProgram(model);
	std::vector<std::string> broken;
	for (const auto& entry : std::filesystem::directory_iterator(learned.folder, failed))
	{
		Place place;
		std::string ending = entry.path().extension().string();
		if (ending == ".place" && ReadPlace(entry.path().string(), place))
			learned.places.push_back(std::move(place));
		else if (ending == ".place" || ending == ".part") // Damaged, or cut by a fall.
			broken.push_back(entry.path().string());
	}
	for (const std::string& path : broken)
		std::filesystem::remove(path, failed);
	ReadPaths(learned);
	learned.on = true;
	MakeRoom(learned, 0, 0); // The limit may have changed.
	return true;
#else
	error = "learning needs Linux";
	return false;
#endif
}

inline void ForgetLearned(Learned& learned)
{
	std::error_code failed;
	for (const Place& place : learned.places)
		std::filesystem::remove(place.path, failed);
	std::filesystem::remove(learned.folder + "/paths", failed);
	learned.places.clear();
	learned.paths.assign(learned.paths.size(), PathSlot{});
	learned.numbers = LearnedNumbers{};
	learned.warm.clear();
	learned.warmNext = 0;
	learned.changed = false;
}

inline std::string WriteLearned(const Learned& learned)
{
	if (!learned.on)
		return "{\"event\":\"learned\",\"on\":false}";
	const LearnedNumbers& n = learned.numbers;
	size_t ready = std::count_if(learned.places.begin(), learned.places.end(), [&](const Place& place) { return place.fixed && place.head.program == learned.program; });
	size_t paths = std::count_if(learned.paths.begin(), learned.paths.end(), [](const PathSlot& slot) { return slot.key != 0; });
	double each = n.readTokens ? n.readSeconds / n.readTokens : 0;
	return "{\"event\":\"learned\",\"on\":true,\"model\":\"" + EscapeJson(learned.name) + "\",\"folder\":\"" + EscapeJson(learned.folder) + "\",\"places\":" + std::to_string(ready) + ",\"files\":" + std::to_string(learned.places.size()) + ",\"bytes\":" + std::to_string(CountBytes(learned)) + ",\"paths\":" + std::to_string(paths)
		+ ",\"taken\":" + std::to_string(n.taken) + ",\"reused\":" + std::to_string(n.reused) + ",\"saved_seconds_estimate\":" + WriteReal(n.reused * each, 5) + ",\"words\":" + std::to_string(n.words) + ",\"guesses\":" + std::to_string(n.guesses) + ",\"right\":" + std::to_string(n.right) + ",\"check_cost\":" + WriteReal(GetCheckCost(n), 3) + ",\"warmed\":" + std::to_string(learned.warmed)
		+ ",\"load_seconds\":" + WriteReal(learned.loadSeconds, 4) + ",\"save_seconds\":" + WriteReal(learned.saveSeconds, 4) + ",\"problem\":\"" + EscapeJson(learned.problem) + "\"}";
}
