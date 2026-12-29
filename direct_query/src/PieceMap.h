#pragma once
// One address for each piece of the model, and from it everything that belongs to the piece: the bytes in
// the GGUF, who else uses them, and its place in the state of a conversation.
//
// A head is not one run of bytes. Its rows of the input matrices are together, but what it writes are columns
// of ssm_out or attn_output: one short run in each row. And some rows serve several heads (`users`):
// changing those bytes changes all of them. To act on one head alone, use its socket (Sockets.h).

#include "Step.h"


struct PieceAddress
{
	AddressKind kind = ADDRESS_HEAD;
	uint32_t layer = 0;
	uint32_t index = 0;
};

struct PiecePart
{
	const char* role = "";
	WeightView view;     // Only the rows of the piece.
	uint64_t column = 0; // First one,
	uint64_t columns = 0; // and how many.
	std::vector<uint32_t> users; // The pieces of the same kind and layer that read these bytes, this one included.
};

struct ByteRun
{
	uint64_t offset = 0; // From the start of the shard.
	uint64_t length = 0;
};

inline WeightView TakeExpert(const WeightView& whole, uint64_t expert)
{
	WeightView view = whole;
	uint64_t skip = expert * whole.rows * whole.rowBytes;
	view.data += skip;
	view.fileOffset += skip;
	view.experts = 1;
	return view;
}

inline uint32_t CountPieces(const ModelConfig& c, AddressKind kind, uint32_t layer)
{
	if (kind == ADDRESS_HEAD)
		return IsLinearLayer(c, layer) ? c.ssmValueHeads : c.heads;
	return kind == ADDRESS_EXPERT ? c.experts : 1;
}

inline uint32_t GetHeadDim(const ModelConfig& c, uint32_t layer)
{
	return IsLinearLayer(c, layer) ? c.ssmHeadDim : c.headDim;
}

// Numbers that pass by the socket of a piece.
inline uint32_t GetPlugDim(const ModelConfig& c, const Plug& plug)
{
	return plug.kind == ADDRESS_HEAD ? GetHeadDim(c, plug.layer) : c.hidden;
}

inline void AddRows(std::vector<PiecePart>& parts, const char* role, const WeightView& whole, uint64_t first, uint64_t rows, const std::vector<uint32_t>& users)
{
	parts.push_back({ role, TakeRows(whole, first, rows), 0, whole.cols, users });
}

inline void AddColumns(std::vector<PiecePart>& parts, const char* role, const WeightView& whole, uint64_t first, uint64_t columns, const std::vector<uint32_t>& users)
{
	parts.push_back({ role, whole, first, columns, users });
}

inline void ListLinearHead(const ModelConfig& c, const LayerWeights& layer, uint32_t head, std::vector<PiecePart>& parts)
{
	uint32_t dim = c.ssmHeadDim, keyHead = head % c.ssmKeyHeads, keyDim = GetSsmKeyDim(c);
	std::vector<uint32_t> mine = { head }, together, all;
	for (uint32_t h = 0; h < c.ssmValueHeads; h++)
	{
		all.push_back(h);
		if (h % c.ssmKeyHeads == keyHead)
			together.push_back(h);
	}
	uint64_t query = (uint64_t)keyHead * dim, key = query + keyDim, value = 2 * (uint64_t)keyDim + (uint64_t)head * dim;
	AddRows(parts, "query", layer.ssmQkv, query, dim, together);
	AddRows(parts, "key", layer.ssmQkv, key, dim, together);
	AddRows(parts, "value", layer.ssmQkv, value, dim, mine);
	AddRows(parts, "query_conv", layer.ssmConv, query, dim, together);
	AddRows(parts, "key_conv", layer.ssmConv, key, dim, together);
	AddRows(parts, "value_conv", layer.ssmConv, value, dim, mine);
	AddRows(parts, "gate", layer.ssmGate, (uint64_t)head * dim, dim, mine);
	AddRows(parts, "forget", layer.ssmAlpha, head, 1, mine);
	AddRows(parts, "write", layer.ssmBeta, head, 1, mine);
	AddColumns(parts, "forget_bias", layer.ssmDt, head, 1, mine);
	AddColumns(parts, "forget_rate", layer.ssmA, head, 1, mine);
	AddRows(parts, "norm", layer.ssmNorm, 0, 1, all);
	AddColumns(parts, "output", layer.ssmOut, (uint64_t)head * dim, dim, mine);
}

inline void ListAttentionHead(const ModelConfig& c, const LayerWeights& layer, uint32_t head, std::vector<PiecePart>& parts)
{
	uint32_t dim = c.headDim, group = c.heads / c.kvHeads, keyHead = head / group;
	std::vector<uint32_t> mine = { head }, together, all;
	for (uint32_t h = 0; h < c.heads; h++)
	{
		all.push_back(h);
		if (h / group == keyHead)
			together.push_back(h);
	}
	AddRows(parts, "query", layer.attnQ, (uint64_t)head * 2 * dim, dim, mine);
	AddRows(parts, "gate", layer.attnQ, ((uint64_t)head * 2 + 1) * dim, dim, mine);
	AddRows(parts, "key", layer.attnK, (uint64_t)keyHead * dim, dim, together);
	AddRows(parts, "value", layer.attnV, (uint64_t)keyHead * dim, dim, together);
	AddRows(parts, "query_norm", layer.attnQNorm, 0, 1, all);
	AddRows(parts, "key_norm", layer.attnKNorm, 0, 1, all);
	// They choose the positions that all the heads of the layer read.
	AddRows(parts, "index_query", layer.indexQ, 0, layer.indexQ.rows, all);
	AddRows(parts, "index_key", layer.indexK, 0, layer.indexK.rows, all);
	AddRows(parts, "index_query_norm", layer.indexQNorm, 0, 1, all);
	AddRows(parts, "index_key_norm", layer.indexKNorm, 0, 1, all);
	AddColumns(parts, "output", layer.attnOut, (uint64_t)head * dim, dim, mine);
}

// Everything of one piece. False: the model has no such piece.
inline bool ListParts(const Model& model, const PieceAddress& address, std::vector<PiecePart>& parts, std::string& error)
{
	const ModelConfig& c = model.config;
	parts.clear();
	if (address.layer >= c.layers || address.index >= CountPieces(c, address.kind, address.layer))
	{
		error = "the model has no such piece";
		return false;
	}
	const LayerWeights& layer = model.layers[address.layer];
	std::vector<uint32_t> mine = { address.index };
	if (address.kind == ADDRESS_HEAD && layer.linear)
		ListLinearHead(c, layer, address.index, parts);
	else if (address.kind == ADDRESS_HEAD)
		ListAttentionHead(c, layer, address.index, parts);
	else if (address.kind == ADDRESS_EXPERT)
	{
		AddRows(parts, "router", layer.router, address.index, 1, mine);
		AddRows(parts, "gate", TakeExpert(layer.expertGate, address.index), 0, layer.expertGate.rows, mine);
		AddRows(parts, "up", TakeExpert(layer.expertUp, address.index), 0, layer.expertUp.rows, mine);
		AddRows(parts, "down", TakeExpert(layer.expertDown, address.index), 0, layer.expertDown.rows, mine);
	}
	else
	{
		AddRows(parts, "switch", layer.sharedSwitch, 0, 1, mine);
		AddRows(parts, "gate", layer.sharedGate, 0, layer.sharedGate.rows, mine);
		AddRows(parts, "up", layer.sharedUp, 0, layer.sharedUp.rows, mine);
		AddRows(parts, "down", layer.sharedDown, 0, layer.sharedDown.rows, mine);
	}
	return true;
}

// The bytes of a part, in the order of the file. Whole rows come as one run. In a Q8_0 block that holds columns of
// two heads only the digits are listed: its scale belongs to both (HasSplitBlocks).
inline std::vector<ByteRun> ListBytes(const PiecePart& part)
{
	const WeightView& w = part.view;
	if (part.column == 0 && part.columns == w.cols)
		return { { w.fileOffset, w.rows * w.rowBytes } };
	std::vector<ByteRun> runs;
	auto add = [&](uint64_t offset, uint64_t length)
	{
		if (!runs.empty() && runs.back().offset + runs.back().length == offset)
			runs.back().length += length;
		else
			runs.push_back({ offset, length });
	};
	uint64_t end = part.column + part.columns;
	for (uint64_t row = 0; row < w.rows; row++)
	{
		uint64_t start = w.fileOffset + row * w.rowBytes;
		if (w.type != TYPE_Q8_0)
		{
			uint64_t size = w.rowBytes / w.cols;
			add(start + part.column * size, part.columns * size);
			continue;
		}
		for (uint64_t at = part.column; at < end;)
		{
			uint64_t block = at / 32, first = at % 32, count = std::min<uint64_t>(32 - first, end - at);
			bool whole = count == 32;
			add(start + block * 34 + (whole ? 0 : 2 + first), whole ? 34 : count);
			at += count;
		}
	}
	return runs;
}

inline bool HasSplitBlocks(const PiecePart& part)
{
	return part.view.type == TYPE_Q8_0 && (part.column % 32 != 0 || part.columns % 32 != 0);
}

// Where a conversation keeps what a head remembers. Linear: its own matrix, [dim][dim]. Attention: `values` and
// `keys` of its group, one list of `dim` values each `stride`, a word after the other; other heads read them too.
struct HeadState
{
	float* memory = nullptr;
	float* keys = nullptr;
	float* values = nullptr;
	uint32_t dim = 0;
	size_t stride = 0;
	uint32_t words = 0; // In these lists. The first state.past.size() positions are in files and not here.
};

inline HeadState GetHeadState(RunState& run, uint32_t layer, uint32_t head)
{
	const ModelConfig& c = run.model->config;
	HeadState place;
	place.dim = GetHeadDim(c, layer);
	if (IsLinearLayer(c, layer))
	{
		place.memory = run.linear[layer].memory.data() + (size_t)head * place.dim * place.dim;
		return place;
	}
	AttentionState& state = run.attention[layer];
	size_t skip = (size_t)(head / (c.heads / c.kvHeads)) * place.dim;
	place.stride = (size_t)c.kvHeads * place.dim;
	place.keys = state.keys.data() + skip;
	place.values = state.values.data() + skip;
	place.words = (uint32_t)(state.keys.size() / place.stride);
	return place;
}

// Before a plug goes in: is there such a head, and does the value fit?
inline bool CheckPlug(const ModelConfig& c, const Plug& plug, std::string& error)
{
	error.clear();
	if (plug.layer >= c.layers || plug.index >= CountPieces(c, plug.kind, plug.layer))
		error = "the model has no piece " + std::to_string(plug.layer) + "." + std::to_string(plug.index);
	else if (plug.action == PLUG_REPLACE && plug.value.size() != GetPlugDim(c, plug))
		error = "the value must have " + std::to_string(GetPlugDim(c, plug)) + " numbers";
	else if (!std::isfinite(plug.scale) || !std::all_of(plug.value.begin(), plug.value.end(), [](float x) { return std::isfinite(x); }))
		error = "not a number";
	return error.empty();
}
