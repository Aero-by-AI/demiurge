#pragma once
#include "EnginePath.h"
// A prompt already read, kept in files: the next prompt that starts the same way goes on from there.
//
// Every stretch of text is written once. A prompt that went on from another one keeps only what is new, and the rest as
// addresses: which file has the keys and values of each token, and the inputs that redo the memories. Taking a prompt up
// again is putting those addresses in a row; nothing is copied and the attention reads each token where it is.
//
// A file has:
//   past: keys and values of its own tokens, 16-bit floats, and the pooled keys of the index blocks they complete;
//   rows: the digits that entered each linear layer, straight from the file to the matrix product. A memory comes back from
//     them, starting at zero READING_WARM tokens before a mark. Most heads have forgotten the difference by then;
//   steps: what is left of it at that mark, in steps of the last bit, so every memory is the same to the last bit;
//   marks: the tokens from which a prompt can go on: the last but one, then 16, 64, 256, 1024 before the end.
// A window is the rows and the steps that lead to a group of marks. A short addition goes on with the window it came from
// and writes no steps. A mark far from the others has a window of its own.
//
// The values are the ones the reading left, and a token depends on all the text before it: only the same beginning can be
// shared. A file serves only the program, the model files and the options that made it (MakeReadingKey), and only if the
// checksums hold, its own and those of the files it points to.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#include "Block.h"

constexpr uint32_t READING_LEAST = 64;  // Fewer new tokens than this are not worth a file.
constexpr uint32_t READING_BACK = 1024; // The farthest mark from the end.
constexpr uint32_t READING_GAP = 512;   // Marks farther apart than this do not share a window: its steps cost less than the rows between them.
constexpr uint32_t READING_WARM = 128;  // Tokens redone before the first mark of a window.
constexpr uint32_t READING_WHOLE = 512; // A first mark up to here is redone from the start of the text: nothing is left to correct.
constexpr uint32_t READING_CHAIN = 640; // An addition goes on with the window it came from up to this many rows: longer takes too long to redo.

struct ReadingHead
{
	char magic[8] = { 'D', 'Q', 'R', 'E', 'A', 'D', '0', '4' };
	uint64_t key = 0;
	uint32_t tokens = 0;
	uint32_t begin = 0;   // The first token whose keys and values are here.
	uint32_t drafted = 0; // Positions of the guesser, one less than the tokens; 0: none.
	uint32_t half = 0;    // Keys and values as 16-bit floats.
	uint32_t halfBlocks = 0;
	uint32_t files = 0;   // Pointed to.
	uint32_t pasts = 0;
	uint32_t windows = 0;
	uint32_t rows = 0;
	uint32_t marks = 0;
	uint32_t parts = 0;
	uint32_t spare = 0;
	uint64_t listHash = 0; // Of the lists after this head: tokens, files, pasts, windows, rows, marks, parts.
};

// Addresses. `file` 0 is the one that holds the address; the others are in its list of files, from 1 on.
// A file pointed to: its tokens, and its lists as they were. Written again in another way it is another file.
struct ReadingLink
{
	uint64_t id = 0;
	uint64_t listHash = 0;
};

struct PastRun // Keys and values of the tokens from `from` to `to`.
{
	uint32_t file = 0;
	uint32_t from = 0;
	uint32_t to = 0;
};

struct RowRun // Inputs of the tokens from `from` to `to`, in a part that has them from `first` to `last`.
{
	uint32_t file = 0;
	uint32_t part = 0;
	uint32_t first = 0;
	uint32_t last = 0;
	uint32_t from = 0;
	uint32_t to = 0;
};

struct ReadingWindow
{
	uint32_t from = 0;   // The memories are zero before this token,
	uint32_t anchor = 0; // and corrected after `anchor` tokens,
	uint32_t file = 0;   // with the steps of this part.
	uint32_t part = 0;
	uint32_t firstRow = 0; // Its RowRuns.
	uint32_t rows = 0;
};

struct ReadingMark
{
	uint32_t position = 0; // Tokens behind it.
	uint32_t pleNext = 0;
	uint32_t window = 0;
	uint32_t part = 0;
};

struct ReadingPart
{
	uint64_t at = 0;
	uint64_t bytes = 0;
	uint64_t hash = 0;
};

struct ReadingFile
{
	MappedFile map;
	uint64_t id = 0; // Of its tokens.
	ReadingHead head;
	const int32_t* tokens = nullptr;
	const ReadingLink* files = nullptr;
	const PastRun* pasts = nullptr;
	const ReadingWindow* windows = nullptr;
	const RowRun* rows = nullptr;
	const ReadingMark* marks = nullptr;
	const ReadingPart* parts = nullptr;
	std::vector<uint8_t> checked; // [parts] 1: its checksum holds.
	~ReadingFile() { CloseMappedFile(map); }
};

// What was read before, as addresses: a list of files and which tokens are where.
struct ReadingContext
{
	std::vector<std::shared_ptr<ReadingFile>> files;
	std::vector<PastRun> pasts;
	ReadingWindow window; // Of the mark in use; its rows are the ones below.
	std::vector<RowRun> rows;
};

struct ReadingStore
{
	std::string folder;
	uint64_t key = 0;
	uint64_t mostBytes = 10ull << 30; // Of all the files in the folder: the oldest ones leave first.
	// What happened.
	uint32_t reused = 0; // Tokens that were not read again.
	double loadSeconds = 0;
	double saveSeconds = 0;
	uint64_t savedBytes = 0;
	std::string problem;  // Why a file could not be written. The answer does not depend on it.
	ReadingContext known; // Where the reading in use is.
};

inline uint64_t HashBytes(const void* data, size_t size, uint64_t hash = 14695981039346656037ull)
{
	const uint8_t* from = (const uint8_t*)data;
	size_t words = size / 8;
	for (size_t i = 0; i < words; i++)
	{
		uint64_t word;
		memcpy(&word, from + i * 8, 8);
		hash = (hash ^ word) * 0x9E3779B97F4A7C15ull;
		hash ^= hash >> 32;
	}
	for (size_t i = words * 8; i < size; i++)
		hash = (hash ^ from[i]) * 1099511628211ull;
	return hash;
}

inline uint64_t AddFileToKey(uint64_t key, const std::string& path)
{
	std::error_code failed;
	uint64_t size = std::filesystem::file_size(path, failed);
	int64_t time = std::filesystem::last_write_time(path, failed).time_since_epoch().count();
	std::string name = std::filesystem::path(path).filename().string();
	key = HashBytes(name.data(), name.size(), key);
	key = HashBytes(&size, 8, key);
	return HashBytes(&time, 8, key);
}

// `options`: whatever else changes the state, such as the edit of the weights.
inline uint64_t MakeReadingKey(const Model& model, Storage storage, const std::string& guesserPath, const std::string& options)
{
	std::ifstream program(EnginePath(), std::ios::binary);
	std::string code((std::istreambuf_iterator<char>(program)), std::istreambuf_iterator<char>());
	uint64_t key = HashBytes(code.data(), code.size());
	for (const MappedFile& shard : model.file.shards)
		key = AddFileToKey(key, shard.path);
	if (!guesserPath.empty())
		key = AddFileToKey(key, guesserPath);
	uint32_t mode = (uint32_t)storage;
	key = HashBytes(&mode, 4, key);
	return HashBytes(options.data(), options.size(), key);
}

// After how many tokens of a prompt of `count` it can be taken up again, if `start` of them were not read now.
inline std::vector<uint32_t> PickMarks(uint32_t start, uint32_t count)
{
	std::vector<uint32_t> marks;
	if (count < start + READING_LEAST)
		return marks;
	for (uint32_t back = 16; back <= std::min(READING_BACK, count / 2) && count - back >= start + 16; back *= 4)
		marks.insert(marks.begin(), count - back);
	marks.push_back(count - 1);
	return marks;
}

// Sets which rows to keep on the way: one tail for each group of marks close to each other. The first mark of a window that
// needs steps keeps its memories; the others are redone from it.
inline void StartTails(std::vector<BlockTail>& tails, std::vector<BlockMark>& marks, const ReadingContext& known, uint32_t start, const ModelConfig& c)
{
	tails.clear();
	for (size_t first = 0, next; first < marks.size(); first = next)
	{
		for (next = first + 1; next < marks.size() && marks[next].position - marks[next - 1].position <= READING_GAP; next++)
			marks[next].memories = false;
		uint32_t anchor = marks[first].position, last = marks[next - 1].position;
		BlockTail tail;
		tail.goesOn = start > 0 && last - known.window.from <= READING_CHAIN;
		marks[first].memories = !tail.goesOn;
		tail.anchor = tail.goesOn ? known.window.anchor : anchor;
		tail.window = tail.goesOn ? known.window.from : std::max(anchor <= READING_WHOLE ? 0 : anchor - READING_WARM, start ? known.window.from : 0);
		tail.from = std::max(tail.window, start); // What comes before is in the files already.
		tail.to = last;
		tail.layers.resize(c.layers);
		tails.push_back(std::move(tail));
	}
}

template <class T>
inline void PackList(std::vector<uint8_t>& out, const T* values, size_t count)
{
	size_t at = out.size();
	out.resize(at + count * sizeof(T));
	if (count)
		memcpy(out.data() + at, values, count * sizeof(T));
}

inline void PackHalves(std::vector<uint8_t>& out, const float* values, size_t count)
{
	size_t at = out.size();
	out.resize(at + count * 2);
	#pragma omp parallel for schedule(static)
	for (int64_t i = 0; i < (int64_t)count; i++)
	{
		uint16_t bits = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(values[i]), _MM_FROUND_TO_NEAREST_INT));
		memcpy(out.data() + at + i * 2, &bits, 2);
	}
}

// Goes through a part of the file. Past its end it gives nothing and stays bad.
struct ReadingCursor
{
	const uint8_t* at = nullptr;
	const uint8_t* end = nullptr;
	bool ok = true;
};

template <class T>
inline const T* TakeList(ReadingCursor& cursor, size_t count)
{
	if (!cursor.ok || (size_t)(cursor.end - cursor.at) / sizeof(T) < count)
	{
		cursor.ok = false;
		return nullptr;
	}
	const T* list = (const T*)cursor.at;
	cursor.at += count * sizeof(T);
	return list;
}

inline void TakeReals(ReadingCursor& cursor, std::vector<float>& values, size_t count)
{
	if (const float* from = TakeList<float>(cursor, count))
		values.assign(from, from + count);
}

inline bool FitsHalf(const float* values, size_t count)
{
	int64_t wrong = 0;
	#pragma omp parallel for schedule(static) reduction(+ : wrong)
	for (int64_t i = 0; i < (int64_t)count; i++)
	{
		float back = RoundHalf(values[i]);
		wrong += memcmp(&back, values + i, 4) != 0;
	}
	return wrong == 0;
}

// Floats in order are numbers in order, and every float has a number of its own.
inline uint32_t GetPlace(float value)
{
	uint32_t bits = std::bit_cast<uint32_t>(value);
	return bits >> 31 ? ~bits : bits | 0x80000000u;
}

inline float GetAtPlace(uint32_t place)
{
	return std::bit_cast<float>(place >> 31 ? place & 0x7fffffffu : ~place);
}

// What to add to `made` to get `truth`: one width for the row, then the steps, that many bits each.
inline void PackSteps(std::vector<uint8_t>& out, const float* truth, const float* made, uint32_t dim)
{
	std::vector<uint32_t> steps(dim);
	uint32_t all = 0;
	for (uint32_t i = 0; i < dim; i++)
	{
		uint32_t step = GetPlace(truth[i]) - GetPlace(made[i]);
		steps[i] = step << 1 ^ (uint32_t)((int32_t)step >> 31);
		all |= steps[i];
	}
	uint32_t width = (uint32_t)std::bit_width(all), held = 0;
	uint64_t bits = 0;
	out.push_back((uint8_t)width);
	for (uint32_t i = 0; width && i < dim; i++)
	{
		bits |= (uint64_t)steps[i] << held;
		for (held += width; held >= 8; held -= 8, bits >>= 8)
			out.push_back((uint8_t)bits);
	}
	if (held)
		out.push_back((uint8_t)bits);
}

inline void AddSteps(ReadingCursor& cursor, float* values, uint32_t dim)
{
	const uint8_t* width = TakeList<uint8_t>(cursor, 1);
	if (!width || *width == 0)
		return;
	const uint8_t* from = *width <= 32 ? TakeList<uint8_t>(cursor, ((size_t)dim * *width + 7) / 8) : nullptr;
	if (!from)
	{
		cursor.ok = false;
		return;
	}
	uint64_t bits = 0, mask = (1ull << *width) - 1;
	for (uint32_t i = 0, held = 0; i < dim; i++)
	{
		for (; held < *width; held += 8)
			bits |= (uint64_t)*from++ << held;
		uint32_t folded = (uint32_t)(bits & mask);
		bits >>= *width;
		held -= *width;
		values[i] = GetAtPlace(GetPlace(values[i]) + (folded >> 1 ^ (0u - (folded & 1))));
	}
}

inline size_t PadTo64(size_t bytes)
{
	return (bytes + 63) / 64 * 64;
}

inline void PadList(std::vector<uint8_t>& out)
{
	out.resize(PadTo64(out.size()));
}

// The guesser is one token behind.
inline uint32_t GetDrafted(uint32_t position)
{
	return position ? position - 1 : 0;
}

// Where things are inside the past of a file: attention layer `slot`, the guesser after the last of them.
struct PastPlace
{
	const uint8_t* keys = nullptr;
	const uint8_t* values = nullptr;
	const uint8_t* blocks = nullptr;
	uint32_t first = 0;      // Position of the first row,
	uint32_t firstBlock = 0; // and the first block.
	uint32_t end = 0;
};

inline PastPlace GetPastPlace(const ReadingFile& file, const ModelConfig& c, uint32_t slot, uint32_t layers)
{
	PastPlace place;
	const uint8_t* at = file.map.data + file.parts[0].at;
	size_t row = (size_t)c.kvHeads * c.headDim * (file.head.half ? 2 : 4), block = (size_t)c.indexDim * (file.head.halfBlocks ? 2 : 4);
	for (uint32_t s = 0; s <= slot; s++)
	{
		bool guesser = s == layers;
		place.end = guesser ? file.head.drafted : file.head.tokens;
		place.first = guesser ? std::min(GetDrafted(file.head.begin), place.end) : file.head.begin;
		place.firstBlock = place.first / c.blockSize;
		place.keys = at;
		place.values = place.keys + PadTo64((place.end - place.first) * row);
		place.blocks = place.values + PadTo64((place.end - place.first) * row);
		at = place.blocks + PadTo64((place.end / c.blockSize - place.firstBlock) * block);
	}
	return place;
}

inline void PackReals(std::vector<uint8_t>& out, const float* values, size_t count, bool half)
{
	if (half)
		PackHalves(out, values, count);
	else
		PackList(out, values, count);
	PadList(out);
}

// The rows of `state` from its first one in memory up to `end`, and the blocks they complete.
inline bool PackPast(std::vector<uint8_t>& out, const ModelConfig& c, const AttentionState& state, uint32_t end, bool half, bool halfBlocks)
{
	size_t row = (size_t)c.kvHeads * c.headDim;
	uint32_t first = std::min((uint32_t)state.past.size(), end), firstBlock = first / c.blockSize, blocks = end / c.blockSize;
	if ((end - first) * row > state.keys.size() || blocks > state.blocks)
		return false;
	PackReals(out, state.keys.data(), (end - first) * row, half);
	PackReals(out, state.values.data(), (end - first) * row, half);
	PackReals(out, state.blockKeys.data() + (size_t)firstBlock * c.indexDim, (size_t)(blocks - firstBlock) * c.indexDim, halfBlocks);
	return true;
}

// Puts the addresses of the first `count` positions in a row. `slot` as in GetPastPlace.
inline bool TakePast(const ReadingContext& context, const ModelConfig& c, uint32_t slot, uint32_t layers, uint32_t count, AttentionState& state)
{
	state = AttentionState{};
	state.past.reserve(count);
	size_t row = (size_t)c.kvHeads * c.headDim;
	bool guesser = slot == layers;
	for (const PastRun& run : context.pasts)
	{
		const ReadingFile& file = *context.files[run.file];
		PastPlace place = GetPastPlace(file, c, slot, layers);
		uint32_t from = guesser ? GetDrafted(run.from) : run.from, to = std::min(guesser ? GetDrafted(run.to) : run.to, count);
		if (from != state.past.size() || from < place.first || to > place.end || to < from)
			return false;
		size_t bytes = row * (file.head.half ? 2 : 4);
		for (uint32_t p = from; p < to; p++)
			state.past.push_back({ place.keys + (p - place.first) * bytes, place.values + (p - place.first) * bytes, file.head.half != 0 });
		size_t block = (size_t)c.indexDim * (file.head.halfBlocks ? 2 : 4);
		std::vector<float> pooled(c.indexDim);
		for (uint32_t b = from / c.blockSize; b < to / c.blockSize; b++)
		{
			const uint8_t* at = place.blocks + (b - place.firstBlock) * block;
			const float* reals = OpenReals(at, file.head.halfBlocks != 0, 0, c.indexDim, pooled.data());
			state.blockKeys.insert(state.blockKeys.end(), reals, reals + c.indexDim);
		}
		state.files.push_back(context.files[run.file]);
	}
	state.blocks = count / c.blockSize;
	state.indexFrom = state.blocks * c.blockSize;
	return state.past.size() == count && state.blockKeys.size() == (size_t)state.blocks * c.indexDim;
}

// The inputs of some tokens in a row for one linear layer, wherever they are.
struct RowView
{
	uint32_t count = 0;
	const float* decay = nullptr;
	const float* rate = nullptr;
	const float* reals = nullptr;
	const uint16_t* scales = nullptr;
	const uint8_t* digits = nullptr;
};

// Layer after layer: decay, rate, then reals, or scales and digits.
inline size_t GetRowBytes(const ModelConfig& c, uint32_t count, bool digits)
{
	size_t values = digits ? PadTo64((size_t)count * (c.hidden / 32) * 2) + PadTo64((size_t)count * c.hidden) : PadTo64((size_t)count * c.hidden * 4);
	return 2 * PadTo64((size_t)count * c.ssmValueHeads * 4) + values;
}

inline RowView GetRows(const uint8_t* at, const ModelConfig& c, uint32_t kept, bool digits, uint32_t skip, uint32_t count)
{
	RowView view;
	size_t factors = PadTo64((size_t)kept * c.ssmValueHeads * 4), blocks = c.hidden / 32;
	view.count = count;
	view.decay = (const float*)at + (size_t)skip * c.ssmValueHeads;
	view.rate = (const float*)(at + factors) + (size_t)skip * c.ssmValueHeads;
	if (digits)
	{
		view.scales = (const uint16_t*)(at + 2 * factors) + skip * blocks;
		view.digits = at + 2 * factors + PadTo64(kept * blocks * 2) + (size_t)skip * c.hidden;
	}
	else
		view.reals = (const float*)(at + 2 * factors) + (size_t)skip * c.hidden;
	return view;
}

inline void PackRows(std::vector<uint8_t>& out, const BlockTail::Layer& kept)
{
	PackList(out, kept.decay.data(), kept.decay.size());
	PadList(out);
	PackList(out, kept.rate.data(), kept.rate.size());
	PadList(out);
	if (kept.digits.empty())
		PackList(out, kept.reals.data(), kept.reals.size());
	else
	{
		PackList(out, kept.scales.data(), kept.scales.size());
		PadList(out);
		PackList(out, kept.digits.data(), kept.digits.size());
	}
	PadList(out);
}

// The rows of layer `layer` that the files have for the tokens before `end`.
inline void ListRows(std::vector<RowView>& views, const ReadingContext& context, const Model& model, Storage storage, uint32_t layer, uint32_t begin, uint32_t end)
{
	const ModelConfig& c = model.config;
	for (const RowRun& run : context.rows)
	{
		uint32_t from = std::max(run.from, begin), to = std::min(run.to, end), kept = run.last - run.first;
		if (from >= to)
			continue;
		const ReadingFile& file = *context.files[run.file];
		const uint8_t* at = file.map.data + file.parts[run.part].at;
		for (uint32_t i = 0; i < layer; i++)
			if (model.layers[i].linear)
				at += GetRowBytes(c, kept, KeepsDigits(storage, model.layers[i]));
		views.push_back(GetRows(at, c, kept, KeepsDigits(storage, model.layers[layer]), from - run.first, to - from));
	}
}

// What a linear layer adds to its memories, token by token, made again from its inputs.
struct LinearReplay
{
	std::vector<float> line, qkv, decay, rate; // decay and rate: [tokens][value heads]
	uint32_t count = 0;
};

// The convolution starts empty: when the first token is not the first of the text that is wrong for some tokens, and the steps mend it.
inline void MakeReplay(const ModelConfig& c, Storage storage, const LayerWeights& layer, const std::vector<RowView>& views, LinearReplay& replay)
{
	size_t channels = GetSsmChannels(c), past = c.ssmKernel - 1, blocks = c.hidden / 32;
	replay = LinearReplay{};
	for (const RowView& view : views)
		replay.count += view.count;
	replay.line.assign((past + replay.count) * channels, 0.0f);
	std::vector<FewInputs> inputs(views.size());
	std::vector<Product> products;
	size_t done = 0;
	for (size_t v = 0; v < views.size(); v++)
	{
		const RowView& view = views[v];
		FewInputs& in = inputs[v];
		SetInputs(in, view.digits ? 0 : view.count, c.hidden);
		if (view.digits)
		{
			in.count = view.count;
			in.strict.assign(view.count, 0);
			in.mapped = view.digits;
			in.scales.resize(view.count * blocks);
			for (size_t i = 0; i < in.scales.size(); i++)
				in.scales[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(view.scales[i])));
		}
		else
			std::copy_n(view.reals, in.x.size(), in.x.data());
		AddProduct(products, layer.ssmQkv, 0, in, replay.line.data() + (past + done) * channels);
		replay.decay.insert(replay.decay.end(), view.decay, view.decay + (size_t)view.count * c.ssmValueHeads);
		replay.rate.insert(replay.rate.end(), view.rate, view.rate + (size_t)view.count * c.ssmValueHeads);
		done += view.count;
	}
	RunProducts(storage, products);
	ShapeLinear(c, layer, replay.line, replay.count, replay.qkv);
}

inline void ReplayMemory(const ModelConfig& c, const LinearReplay& replay, uint32_t head, uint32_t from, uint32_t to, float* memory)
{
	uint32_t channels = GetSsmChannels(c), keyDim = GetSsmKeyDim(c), dim = c.ssmHeadDim;
	for (uint32_t t = from; t < to; t++)
	{
		const float* token = replay.qkv.data() + (size_t)t * channels;
		size_t slot = (size_t)t * c.ssmValueHeads + head;
		UpdateMemory(memory, dim, replay.decay[slot], replay.rate[slot], token + keyDim + (size_t)(head % c.ssmKeyHeads) * dim, token + 2 * (size_t)keyDim + (size_t)head * dim, nullptr, nullptr);
	}
}

// The steps from the memories redone with `views` to the true ones.
inline bool PackLayerSteps(std::vector<uint8_t>& out, const ModelConfig& c, Storage storage, const LayerWeights& layer, const std::vector<RowView>& views, const LinearState& truth)
{
	uint32_t heads = c.ssmValueHeads, dim = c.ssmHeadDim;
	size_t size = (size_t)dim * dim, past = (size_t)(c.ssmKernel - 1) * GetSsmChannels(c);
	LinearReplay replay;
	MakeReplay(c, storage, layer, views, replay);
	if (truth.conv.size() != past || memcmp(replay.line.data() + (size_t)replay.count * GetSsmChannels(c), truth.conv.data(), past * 4) != 0)
		return false;
	std::vector<std::vector<uint8_t>> steps(heads);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int64_t h = 0; h < (int64_t)heads; h++)
	{
		std::vector<float> memory(size, 0.0f);
		ReplayMemory(c, replay, (uint32_t)h, 0, replay.count, memory.data());
		for (uint32_t j = 0; j < dim; j++)
			PackSteps(steps[h], truth.memory.data() + h * size + (size_t)j * dim, memory.data() + (size_t)j * dim, dim);
	}
	std::vector<uint32_t> starts(heads + 1, 0);
	for (uint32_t h = 0; h < heads; h++)
		starts[h + 1] = starts[h] + (uint32_t)steps[h].size();
	PackList(out, starts.data(), starts.size());
	for (const std::vector<uint8_t>& list : steps)
		PackList(out, list.data(), list.size());
	out.resize((out.size() + 3) / 4 * 4);
	return true;
}

// The state of a linear layer after the tokens of `views`; the steps come after the first `before` of them.
inline void TakeLinear(ReadingCursor& cursor, const ModelConfig& c, Storage storage, const LayerWeights& layer, const std::vector<RowView>& views, uint32_t before, LinearState& state)
{
	const uint8_t* begin = cursor.at;
	uint32_t heads = c.ssmValueHeads, dim = c.ssmHeadDim;
	size_t size = (size_t)dim * dim, channels = GetSsmChannels(c);
	const uint32_t* starts = TakeList<uint32_t>(cursor, heads + 1);
	const uint8_t* steps = starts ? TakeList<uint8_t>(cursor, starts[heads]) : nullptr;
	if (!steps)
		return;
	TakeList<uint8_t>(cursor, (4 - (size_t)(cursor.at - begin) % 4) % 4);
	LinearReplay replay;
	MakeReplay(c, storage, layer, views, replay);
	std::copy_n(replay.line.data() + replay.count * channels, state.conv.size(), state.conv.data());
	int wrong = 0;
	#pragma omp parallel for schedule(dynamic, 1) reduction(+ : wrong)
	for (int64_t h = 0; h < (int64_t)heads; h++)
	{
		float* memory = state.memory.data() + h * size;
		std::fill_n(memory, size, 0.0f);
		ReplayMemory(c, replay, (uint32_t)h, 0, before, memory);
		bool order = starts[h] <= starts[h + 1] && starts[h + 1] <= starts[heads];
		ReadingCursor row = { steps + (order ? starts[h] : 0), steps + (order ? starts[h + 1] : 0) };
		for (uint32_t j = 0; j < dim; j++)
			AddSteps(row, memory + (size_t)j * dim, dim);
		wrong += !row.ok || row.at != row.end;
		ReplayMemory(c, replay, (uint32_t)h, before, replay.count, memory);
	}
	cursor.ok = cursor.ok && wrong == 0;
}

inline std::string GetReadingPath(const ReadingStore& store, uint64_t id, const char* ending)
{
	char name[64];
	snprintf(name, sizeof(name), "/%016llx-%016llx", (unsigned long long)store.key, (unsigned long long)id);
	return store.folder + name + ending;
}

// Maps a file and finds its lists. Null if it is not one of this program and model, or its lists are damaged.
inline std::shared_ptr<ReadingFile> OpenReading(const std::string& path, uint64_t key)
{
	auto file = std::make_shared<ReadingFile>();
	std::string error;
	if (!OpenMappedFile(path, file->map, error) || file->map.size < sizeof(ReadingHead))
		return nullptr;
	ReadingHead& head = file->head;
	memcpy(&head, file->map.data, sizeof(head));
	if (memcmp(head.magic, ReadingHead{}.magic, 8) != 0 || head.key != key)
		return nullptr;
	// Tokens in pairs: what follows starts at a multiple of 8.
	uint64_t lists = ((uint64_t)head.tokens + 1) / 2 * 8 + (uint64_t)head.files * sizeof(ReadingLink) + (uint64_t)head.pasts * sizeof(PastRun) + (uint64_t)head.windows * sizeof(ReadingWindow) + (uint64_t)head.rows * sizeof(RowRun) + (uint64_t)head.marks * sizeof(ReadingMark);
	lists = (lists + 7) / 8 * 8 + (uint64_t)head.parts * sizeof(ReadingPart);
	const uint8_t* at = file->map.data + sizeof(head);
	if (lists > file->map.size - sizeof(head) || HashBytes(at, lists) != head.listHash)
		return nullptr;
	file->tokens = (const int32_t*)at;
	file->files = (const ReadingLink*)(at + ((uint64_t)head.tokens + 1) / 2 * 8);
	file->pasts = (const PastRun*)(file->files + head.files);
	file->windows = (const ReadingWindow*)(file->pasts + head.pasts);
	file->rows = (const RowRun*)(file->windows + head.windows);
	file->marks = (const ReadingMark*)(file->rows + head.rows);
	file->parts = (const ReadingPart*)(at + lists) - head.parts;
	file->checked.assign(head.parts, 0);
	file->id = HashBytes(file->tokens, (size_t)head.tokens * 4);
	return file;
}

inline ReadingCursor OpenPart(ReadingFile& file, uint32_t index)
{
	ReadingCursor cursor;
	cursor.ok = index < file.head.parts;
	if (!cursor.ok)
		return cursor;
	const ReadingPart& part = file.parts[index];
	cursor.ok = part.at <= file.map.size && part.bytes <= file.map.size - part.at && (file.checked[index] || HashBytes(file.map.data + part.at, part.bytes) == part.hash);
	if (cursor.ok)
	{
		file.checked[index] = 1;
		cursor.at = file.map.data + part.at;
		cursor.end = cursor.at + part.bytes;
	}
	return cursor;
}

// The addresses behind one mark of `file`, with every file they need open and checked.
inline bool FindContext(const ReadingStore& store, const std::shared_ptr<ReadingFile>& file, const ReadingMark& mark, const std::vector<int32_t>& prompt, ReadingContext& context)
{
	const ReadingHead& head = file->head;
	context = ReadingContext{};
	context.files.push_back(file);
	if (mark.window >= head.windows || mark.position >= head.tokens)
		return false;
	for (uint32_t i = 0; i < head.files; i++)
		context.files.push_back(nullptr);
	auto open = [&](uint32_t index)
	{
		if (index >= context.files.size())
			return false;
		const ReadingLink* link = index ? &file->files[index - 1] : nullptr;
		if (!context.files[index])
			context.files[index] = OpenReading(GetReadingPath(store, link->id, ".reading"), store.key);
		return context.files[index] && (!link || context.files[index]->head.listHash == link->listHash);
	};
	uint32_t reached = 0;
	for (uint32_t i = 0; i < head.pasts && reached < mark.position; i++)
	{
		PastRun run = file->pasts[i];
		run.to = std::min(run.to, mark.position);
		if (run.from != reached || run.to <= run.from || !open(run.file))
			return false;
		ReadingFile& from = *context.files[run.file];
		if (run.to > from.head.tokens || memcmp(from.tokens, prompt.data(), (size_t)run.to * 4) != 0 || !OpenPart(from, 0).ok)
			return false;
		context.pasts.push_back(run);
		reached = run.to;
	}
	if (reached != mark.position)
		return false;
	context.window = file->windows[mark.window];
	const ReadingWindow& window = context.window;
	if ((uint64_t)window.firstRow + window.rows > head.rows || window.from >= window.anchor || window.anchor > mark.position)
		return false;
	reached = window.from;
	for (uint32_t i = 0; i < window.rows && reached < mark.position; i++)
	{
		RowRun run = file->rows[window.firstRow + i];
		run.to = std::min(run.to, mark.position);
		if (run.from != reached || run.to <= run.from || run.from < run.first || run.to > run.last || !open(run.file))
			return false;
		ReadingFile& from = *context.files[run.file];
		if (run.to > from.head.tokens || memcmp(from.tokens, prompt.data(), (size_t)run.to * 4) != 0 || !OpenPart(from, run.part).ok)
			return false;
		context.rows.push_back(run);
		reached = run.to;
	}
	return reached == mark.position && open(window.file) && memcmp(context.files[window.file]->tokens, prompt.data(), (size_t)std::min(window.anchor, context.files[window.file]->head.tokens) * 4) == 0;
}

// Fills `run`, and `guesser` if given, with the state behind a mark. False: something is damaged or missing.
inline bool TakeReading(const ReadingContext& context, const ReadingMark& mark, RunState& run, AttentionState* guesser, std::vector<float>& hidden)
{
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	uint32_t layers = 0, slot = 0, position = mark.position;
	for (uint32_t i = 0; i < c.layers; i++)
		layers += !model.layers[i].linear;
	for (const RowRun& rows : context.rows)
	{
		uint64_t bytes = 0;
		for (uint32_t i = 0; i < c.layers; i++)
			if (model.layers[i].linear)
				bytes += GetRowBytes(c, rows.last - rows.first, KeepsDigits(run.storage, model.layers[i]));
		if (context.files[rows.file]->parts[rows.part].bytes != bytes)
			return false;
	}
	for (const PastRun& past : context.pasts)
	{
		const ReadingFile& file = *context.files[past.file];
		PastPlace end = GetPastPlace(file, c, layers, layers);
		size_t blocks = PadTo64((size_t)(end.end / c.blockSize - end.firstBlock) * c.indexDim * (file.head.halfBlocks ? 2 : 4));
		if ((size_t)(end.blocks - file.map.data) + blocks != file.parts[0].at + file.parts[0].bytes)
			return false;
	}
	ReadingCursor steps = OpenPart(*context.files[context.window.file], context.window.part), rest = OpenPart(*context.files[0], mark.part);
	for (uint32_t i = 0; i < c.layers; i++)
		if (model.layers[i].linear)
		{
			std::vector<RowView> views;
			ListRows(views, context, model, run.storage, i, context.window.from, position);
			if (steps.ok)
				TakeLinear(steps, c, run.storage, model.layers[i], views, context.window.anchor - context.window.from, run.linear[i]);
		}
		else if (!TakePast(context, c, slot++, layers, position, run.attention[i]))
			return false;
	if (guesser && !TakePast(context, c, layers, layers, GetDrafted(position), *guesser))
		return false;
	TakeReals(rest, run.pleHistory, run.pleHistory.size());
	TakeReals(rest, hidden, GetWideDim(c));
	for (uint32_t i = 0; i < c.layers; i++)
		if (!model.layers[i].linear)
			TakeReals(rest, run.attention[i].indexKeys, (size_t)(position - run.attention[i].indexFrom) * c.indexDim);
	if (guesser)
		TakeReals(rest, guesser->indexKeys, (size_t)(GetDrafted(position) - guesser->indexFrom) * c.indexDim);
	return steps.ok && rest.ok && steps.at == steps.end && (rest.at == rest.end || !guesser);
}

// Last used now, and those pointed to after the one that points: they never leave the folder before it.
inline void TouchFiles(const ReadingStore& store, const ReadingContext& context)
{
	std::error_code failed;
	for (const std::shared_ptr<ReadingFile>& file : context.files)
		if (file)
			std::filesystem::last_write_time(GetReadingPath(store, file->id, ".reading"), std::filesystem::file_time_type::clock::now(), failed);
}

// Fills `run`, and `guesser` if given, with the longest reading that starts like the prompt. Returns the
// tokens already read, 0 for none; at least one is left to read. `hidden`: the wide state of the last of them.
inline uint32_t LoadReading(ReadingStore& store, RunState& run, AttentionState* guesser, const std::vector<int32_t>& prompt, std::vector<float>& hidden)
{
	auto begin = std::chrono::steady_clock::now();
	const ModelConfig& c = run.model->config;
	std::error_code failed;
	store.known = ReadingContext{};
	struct Choice
	{
		std::shared_ptr<ReadingFile> file;
		ReadingMark mark;
	};
	std::vector<Choice> choices;
	for (const auto& entry : std::filesystem::directory_iterator(store.folder, failed))
	{
		std::shared_ptr<ReadingFile> file = entry.path().extension() == ".reading" ? OpenReading(entry.path().string(), store.key) : nullptr;
		if (!file)
			continue;
		uint32_t same = 0;
		while (same < file->head.tokens && same + 1 < prompt.size() && file->tokens[same] == prompt[same])
			same++;
		for (uint32_t i = 0; i < file->head.marks; i++)
			if (file->marks[i].position <= same && file->marks[i].position > 0 && (!guesser || file->head.drafted + 1 >= file->marks[i].position))
				choices.push_back({ file, file->marks[i] });
	}
	// The farthest first; what is damaged or lost gives way to the next one.
	std::stable_sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) { return a.mark.position > b.mark.position; });
	if (!choices.empty())
		FetchCommon(*run.model); // The products below need some of these, and the next token all of them.
	std::vector<const ReadingFile*> bad; // Damaged, or pointing to what is gone: read and written again.
	for (const Choice& choice : choices)
	{
		if (std::find(bad.begin(), bad.end(), choice.file.get()) != bad.end())
			continue;
		if (!FindContext(store, choice.file, choice.mark, prompt, store.known) || !TakeReading(store.known, choice.mark, run, guesser, hidden))
		{
			ResetState(run);
			if (guesser)
				*guesser = AttentionState{};
			hidden.clear();
			store.known = ReadingContext{};
			bad.push_back(choice.file.get());
			continue;
		}
		uint32_t position = choice.mark.position;
		run.position = position;
		run.pleNext = choice.mark.pleNext;
		if (c.pleLayer >= 0)
			for (uint32_t back = std::min<uint32_t>(position, MAX_PLE_NGRAM - 1); back > 0; back--)
				PushToken(run.ngram, prompt[position - back]);
		TouchFiles(store, store.known);
		store.reused = position;
		store.loadSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
		return position;
	}
	return 0;
}

// The oldest files of the folder leave until the rest fits. Only files of this kind are touched.
inline void TrimReadings(const ReadingStore& store)
{
	std::error_code failed;
	std::vector<std::filesystem::directory_entry> files;
	uint64_t total = 0;
	for (const auto& entry : std::filesystem::directory_iterator(store.folder, failed))
		if (entry.path().extension() == ".reading")
		{
			files.push_back(entry);
			total += entry.file_size(failed);
		}
	std::sort(files.begin(), files.end(), [&](const auto& a, const auto& b) { return a.last_write_time(failed) < b.last_write_time(failed); });
	for (size_t i = 0; i < files.size() && total > store.mostBytes; i++)
	{
		uint64_t size = files[i].file_size(failed);
		if (std::filesystem::remove(files[i].path(), failed))
			total -= size;
	}
}

// `run` and `guesser` may have gone past the prompt: only its tokens are written, from where the known ones end.
inline void SaveReading(ReadingStore& store, const RunState& run, const AttentionState* guesser, const std::vector<int32_t>& prompt, const std::vector<BlockMark>& marks, const std::vector<BlockTail>& tails)
{
	auto begin = std::chrono::steady_clock::now();
	const Model& model = *run.model;
	const ModelConfig& c = model.config;
	const ReadingContext& known = store.known;
	uint32_t count = (uint32_t)prompt.size();
	uint64_t id = HashBytes(prompt.data(), prompt.size() * 4);
	if (marks.empty())
		return;
	for (const std::shared_ptr<ReadingFile>& file : known.files)
		if (file && file->id == id)
			return; // It would take the place of a file it needs.
	std::string path = GetReadingPath(store, id, ".reading"), temporary = GetReadingPath(store, id, ".part");
	std::error_code failed;
	std::filesystem::create_directories(store.folder, failed);

	std::vector<const AttentionState*> states;
	for (uint32_t i = 0; i < c.layers; i++)
		if (!model.layers[i].linear)
			states.push_back(&run.attention[i]);
	size_t row = (size_t)c.kvHeads * c.headDim;
	ReadingHead head;
	head.key = store.key;
	head.tokens = count;
	head.begin = known.pasts.empty() ? 0 : known.pasts.back().to;
	head.drafted = guesser ? (uint32_t)std::min<size_t>(guesser->past.size() + guesser->keys.size() / row, count - 1) : 0;
	if (head.drafted)
		states.push_back(guesser);
	head.half = head.halfBlocks = 1;
	for (const AttentionState* state : states)
	{
		head.half = head.half && FitsHalf(state->keys.data(), state->keys.size()) && FitsHalf(state->values.data(), state->values.size());
		head.halfBlocks = head.halfBlocks && FitsHalf(state->blockKeys.data(), state->blockKeys.size());
	}

	// The addresses of what is known, and the files they need.
	std::vector<ReadingLink> files;
	std::vector<uint32_t> place(known.files.size(), 0);
	auto point = [&](uint32_t index)
	{
		if (!place[index])
		{
			files.push_back({ known.files[index]->id, known.files[index]->head.listHash });
			place[index] = (uint32_t)files.size();
		}
		return place[index];
	};
	std::vector<PastRun> pasts;
	for (PastRun past : known.pasts)
	{
		past.file = point(past.file);
		pasts.push_back(past);
	}
	pasts.push_back({ 0, head.begin, count });

	FILE* file = fopen(temporary.c_str(), "wb");
	bool ok = file != nullptr;
	std::vector<ReadingPart> parts;
	std::vector<ReadingWindow> windows;
	std::vector<RowRun> rows;
	std::vector<ReadingMark> listed;
	std::vector<uint8_t> data;
	// The lists have a size of their own before anything is written: the parts come after the largest they can have.
	uint64_t room = sizeof(head) + (uint64_t)count * 4 + 8 + known.files.size() * sizeof(ReadingLink) + (known.pasts.size() + 1) * sizeof(PastRun) + tails.size() * (sizeof(ReadingWindow) + (known.rows.size() + 1) * sizeof(RowRun)) + marks.size() * sizeof(ReadingMark) + 8 + (1 + 2 * tails.size() + marks.size()) * sizeof(ReadingPart);
	uint64_t at = PadTo64(room);
	auto write = [&]
	{
		at = PadTo64(at); // The lists are read where they are.
		parts.push_back({ at, data.size(), HashBytes(data.data(), data.size()) });
		ok = ok && fseek(file, (long)at, SEEK_SET) == 0 && fwrite(data.data(), 1, data.size(), file) == data.size();
		at += data.size();
		data.clear();
		return (uint32_t)parts.size() - 1;
	};
	for (size_t s = 0; ok && s < states.size(); s++)
		ok = PackPast(data, c, *states[s], states[s] == guesser ? head.drafted : count, head.half, head.halfBlocks);
	write();
	for (const BlockTail& tail : tails)
	{
		ok = ok && !tail.strict;
		ReadingWindow window;
		window.from = tail.window;
		window.anchor = tail.anchor;
		window.firstRow = (uint32_t)rows.size();
		for (RowRun old : known.rows)
		{
			old.from = std::max(old.from, tail.window);
			old.to = std::min(old.to, tail.from);
			if (old.from >= old.to)
				continue;
			old.file = point(old.file);
			rows.push_back(old);
		}
		for (uint32_t i = 0; ok && i < c.layers; i++)
			if (model.layers[i].linear)
				PackRows(data, tail.layers[i]);
		rows.push_back({ 0, write(), tail.from, tail.to, tail.from, tail.to });
		window.rows = (uint32_t)rows.size() - window.firstRow;
		if (tail.goesOn)
		{
			window.file = point(known.window.file);
			window.part = known.window.part;
			windows.push_back(window);
			continue;
		}
		const BlockMark* first = &marks[0];
		while (first->position != tail.anchor)
			first++;
		for (uint32_t i = 0; ok && i < c.layers; i++)
			if (model.layers[i].linear)
			{
				const BlockTail::Layer& kept = tail.layers[i];
				std::vector<RowView> views;
				ListRows(views, known, model, run.storage, i, tail.window, tail.from);
				RowView own;
				own.count = tail.anchor - tail.from;
				own.decay = kept.decay.data();
				own.rate = kept.rate.data();
				own.reals = kept.digits.empty() ? kept.reals.data() : nullptr;
				own.scales = kept.scales.data();
				own.digits = kept.digits.empty() ? nullptr : kept.digits.data();
				views.push_back(own);
				ok = PackLayerSteps(data, c, run.storage, model.layers[i], views, first->linear[i]);
			}
		window.part = write();
		windows.push_back(window);
	}
	for (const BlockMark& mark : marks)
	{
		PackList(data, mark.pleHistory.data(), mark.pleHistory.size());
		PackList(data, mark.hidden.data(), mark.hidden.size());
		// The tokens of the index block the mark leaves open.
		for (const AttentionState* state : states)
		{
			uint32_t position = state == guesser ? GetDrafted(mark.position) : mark.position, open = position / c.blockSize * c.blockSize;
			ok = ok && (open >= state->indexFrom || open == position) && (size_t)(position - std::min(position, state->indexFrom)) * c.indexDim <= state->indexKeys.size();
			if (ok && open < position)
				PackList(data, state->indexKeys.data() + (size_t)(open - state->indexFrom) * c.indexDim, (size_t)(position - open) * c.indexDim);
		}
		uint32_t window = 0;
		while (window + 1 < tails.size() && mark.position > tails[window].to)
			window++;
		listed.push_back({ mark.position, mark.pleNext, window, write() });
	}

	head.files = (uint32_t)files.size();
	head.pasts = (uint32_t)pasts.size();
	head.windows = (uint32_t)windows.size();
	head.rows = (uint32_t)rows.size();
	head.marks = (uint32_t)listed.size();
	head.parts = (uint32_t)parts.size();
	PackList(data, prompt.data(), prompt.size());
	data.resize((data.size() + 7) / 8 * 8);
	PackList(data, files.data(), files.size());
	PackList(data, pasts.data(), pasts.size());
	PackList(data, windows.data(), windows.size());
	PackList(data, rows.data(), rows.size());
	PackList(data, listed.data(), listed.size());
	data.resize((data.size() + 7) / 8 * 8);
	PackList(data, parts.data(), parts.size());
	head.listHash = HashBytes(data.data(), data.size());
	ok = ok && sizeof(head) + data.size() <= PadTo64(room) && fseek(file, 0, SEEK_SET) == 0 && fwrite(&head, sizeof(head), 1, file) == 1 && fwrite(data.data(), 1, data.size(), file) == data.size() && fflush(file) == 0;
#ifdef __linux__
	ok = ok && fdatasync(fileno(file)) == 0;
	if (file)
		posix_fadvise(fileno(file), 0, 0, POSIX_FADV_DONTNEED); // The memory goes back to the weights.
#endif
	if (file)
		ok = fclose(file) == 0 && ok;
	if (ok)
		std::filesystem::rename(temporary, path, failed);
	if (!ok || failed)
	{
		store.problem = "the reading could not be written to " + store.folder;
		std::filesystem::remove(temporary, failed);
		return;
	}
	TouchFiles(store, known);
	store.savedBytes = at;
	TrimReadings(store);
	store.saveSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}
