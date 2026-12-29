#pragma once
// PLE: which rows of the n-gram table a token reads, and reading them.

#include <cstdint>
#include <vector>

#include "ModelBind.h"

static const int32_t NO_TOKEN = -1;

// Previous tokens, newest first.
struct NgramWindow
{
	int32_t previous[MAX_PLE_NGRAM - 1] = { NO_TOKEN, NO_TOKEN };
};

inline void PushToken(NgramWindow& window, int32_t token)
{
	window.previous[1] = window.previous[0];
	window.previous[0] = token;
}

// Heads are grouped by order: first all bigram heads, then all trigram heads.
inline void HashNgram(const ModelConfig& c, const NgramWindow& window, int32_t token, std::vector<uint32_t>& rows)
{
	// An EOS, or no token, erases itself and everything older: all of it reads
	// as EOS. The current token being EOS erases nothing.
	uint64_t context[MAX_PLE_NGRAM] = { (uint64_t)token };
	bool erased = false;
	for (uint32_t back = 1; back < c.pleNgram; back++)
	{
		int32_t previous = window.previous[back - 1];
		if (previous < 0 || (uint32_t)previous == c.pleEos)
			erased = true;
		context[back] = erased ? c.pleEos : (uint64_t)previous;
	}
	rows.resize(c.pleHeads);
	uint64_t hash = context[0] * c.pleMultipliers[0];
	uint32_t head = 0;
	for (uint32_t back = 1; back < c.pleNgram; back++)
	{
		hash ^= context[back] * c.pleMultipliers[back];
		for (uint32_t i = 0; i < c.pleHeadsPerNgram; i++, head++)
			rows[head] = (uint32_t)(hash % c.pleVocab[head]) + c.pleOffsets[head];
	}
}

inline bool ReadNgramRows(const WeightView& table, const std::vector<uint32_t>& rows, std::vector<float>& out)
{
	out.resize(rows.size() * table.cols);
	for (size_t i = 0; i < rows.size(); i++)
	{
		if (rows[i] >= table.rows || !DecodeRow(table.type, GetWeightRow(table, 0, rows[i]), table.cols, out.data() + i * table.cols))
			return false;
	}
	return true;
}
