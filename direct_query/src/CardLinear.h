#pragma once
// The two large matrices of the linear layers on the card, for one token at a time, with the bits of the processor (the proof is
// in CardKernels.h). The processor can take the last rows of each one while the card does the others. The weights also stay in
// memory: blocks of tokens are read by the processor. Off until OpenCardLinear; any failure leaves the products to the processor.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "CardKernels.h"
#include "CardLink.h"
#include "FewColumns.h"

struct CardMatrix
{
	const uint8_t* source = nullptr; // Null: not on the card.
	uint64_t rows = 0, cols = 0;     // Rows on the card. The processor has the ones after them.
	CardAddress weights = 0;
};

inline constexpr uint32_t CARD_FEW = 64; // Rows in doubt that come back with the results: the processor redoes them, which is less than another trip.

struct CardPlace // Where the results of one shape go: [rows], then the list { count, 3 words, rows }.
{
	CardAddress scores = 0;
	float* host = nullptr;
};

struct CardLinear
{
	bool open = false;
	std::vector<CardMatrix> qkv, out; // [layers]. qkv has the rows of the gate after its own.
	CardPlace places[2];
	CardAddress input = 0;
	uint8_t* inputHost = nullptr;
	void* rowsKernel = nullptr;
	void* strictKernel = nullptr;
	double sending = 0, waiting = 0; // Seconds.
	uint64_t products = 0, again = 0, refused = 0; // Again: rows added in the strict order.
};

inline CardLinear& GetCardLinear()
{
	static CardLinear* linear = new CardLinear;
	return *linear;
}

inline double GetCardTime()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool CopyCardMatrix(CardMatrix& m, const WeightView& w, uint64_t rows, double share)
{
	if (share >= 1)
		return true; // All of it stays on the processor.
	CardLink& link = GetCardLink();
	uint64_t mine = std::min(rows, (uint64_t)(rows * (1 - share)) / 32 * 32), bytes = mine * w.rowBytes;
	if (w.type != TYPE_Q8_0 || w.cols % 32 != 0 || w.cols > 4096 || w.rowBytes != w.cols / 32 * 34 || w.experts != 1 || mine == 0 || link.allocate(&m.weights, bytes) != 0)
		return false;
	const uint64_t PART = 16 << 20;
	for (uint64_t at = 0; at < bytes; at += PART)
		if (link.copyIn(m.weights + at, w.data + at, std::min(PART, bytes - at)) != 0)
			return false;
	m.source = w.data;
	m.rows = mine;
	m.cols = w.cols;
	return true;
}

inline bool AreRowsTogether(const WeightView& first, const WeightView& second)
{
	return second.data == first.data + first.rows * first.rowBytes && second.rowBytes == first.rowBytes && second.type == first.type && second.cols == first.cols;
}

// layers: null for the ones that are not linear or were edited. share, shareOut: part of the rows of each matrix left to the
// processor, which ends the small one sooner than a trip to the card takes.
inline bool OpenCardLinear(const std::vector<const LayerWeights*>& layers, double share, double shareOut, std::string& error)
{
	CardLinear& s = GetCardLinear();
	CardLink& link = GetCardLink();
	if (!EnterCard() || link.getFunction(&s.rowsKernel, link.module, "output_rows") != 0 || link.getFunction(&s.strictKernel, link.module, "output_strict") != 0)
	{
		error = "no kernels";
		return false;
	}
	s.qkv.resize(layers.size());
	s.out.resize(layers.size());
	uint64_t rows[2] = {}, cols = 0;
	for (size_t i = 0; i < layers.size(); i++)
	{
		if (!layers[i])
			continue;
		const LayerWeights& layer = *layers[i];
		if (!AreRowsTogether(layer.ssmQkv, layer.ssmGate) || !CopyCardMatrix(s.qkv[i], layer.ssmQkv, layer.ssmQkv.rows + layer.ssmGate.rows, share) ||
			!CopyCardMatrix(s.out[i], layer.ssmOut, layer.ssmOut.rows, shareOut))
		{
			error = "the matrices of layer " + std::to_string(i) + " have another form, or there is no room on the card";
			return false;
		}
		rows[0] = std::max(rows[0], s.qkv[i].rows);
		rows[1] = std::max(rows[1], s.out[i].rows);
		cols = std::max({ cols, s.qkv[i].cols, s.out[i].cols });
	}
	uint64_t inputBytes = cols + cols / 32 * 8;
	bool good = cols && link.allocate(&s.input, inputBytes) == 0 && link.allocateHost((void**)&s.inputHost, inputBytes, 0) == 0;
	for (int i = 0; i < 2 && good; i++)
		good = link.allocate(&s.places[i].scores, rows[i] * 4 + 16 + 4ull * CARD_LIST) == 0 && link.allocateHost((void**)&s.places[i].host, rows[i] * 4 + 16 + 4 * CARD_FEW, 0) == 0 &&
			link.fillWords(s.places[i].scores, 0, rows[i] + 4) == 0;
	if (!good)
		error = "no room on the card for the inputs of the linear layers";
	s.open = good;
	return good;
}

// Sends the input and starts the product. False: nothing was started.
inline bool StartCardRows(const CardMatrix& m, const CardPlace& place, const FewInputs& in)
{
	CardLinear& s = GetCardLinear();
	CardLink& link = GetCardLink();
	if (in.cols != m.cols || in.count != 1 || in.strict[0] || !EnterCard())
		return false;
	double from = GetCardTime();
	uint64_t blocks = m.cols / 32;
	const uint8_t* digits = GetDigits(in, 0);
	float* pairs = (float*)(s.inputHost + m.cols);
	for (uint64_t b = 0; b < blocks; b++)
	{
		int size = 0;
		for (uint64_t i = b * 32; i < b * 32 + 32; i++)
		{
			int digit = (int)digits[i] - 127;
			s.inputHost[i] = (uint8_t)(int8_t)digit;
			size += std::abs(digit);
		}
		pairs[2 * b] = (float)in.scales[GetScaleSlot(b, blocks)];
		pairs[2 * b + 1] = (float)(size * 128);
		if (!std::isfinite(pairs[2 * b]))
			return false;
	}
	uint64_t end = m.cols + blocks * 8;
	CardAddress reach = s.input + m.cols, scores = place.scores, list = scores + m.rows * 4, weights = m.weights;
	unsigned blockCount = (unsigned)blocks;
	void* arguments[] = { &weights, &s.input, &reach, &scores, &list, &blockCount };
	bool good = link.sendLater(s.input, s.inputHost, end, nullptr) == 0 && link.launch(s.rowsKernel, (unsigned)m.rows, 1, 1, CARD_LANES, 1, 1, 0, nullptr, arguments, nullptr) == 0 &&
		link.bringLater(place.host, scores, m.rows * 4 + 16 + 4 * CARD_FEW, nullptr) == 0; // One trip for the three: each wait costs as much as the product.
	if (good)
		link.askStream(nullptr); // Sends it now: the driver may hold a launch until someone waits.
	else
		s.open = false;
	s.sending += GetCardTime() - from;
	return good;
}

// Waits for the rows, redone where the proof did not decide. Null: the caller has to do them.
inline const float* EndCardRows(const CardMatrix& m, const CardPlace& place, const FewInputs& in)
{
	CardLinear& s = GetCardLinear();
	CardLink& link = GetCardLink();
	uint32_t count = 0;
	uint64_t bytes = m.rows * 4 + 16;
	double from = GetCardTime();
	bool good = link.waitStream(nullptr) == 0;
	s.waiting += GetCardTime() - from;
	if (good)
		memcpy(&count, place.host + m.rows, 4);
	if (good && count && count <= CARD_FEW)
	{
		const uint32_t* list = (const uint32_t*)(place.host + m.rows + 4);
		uint64_t rowBytes = m.cols / 32 * 34;
		for (uint32_t i = 0; i < count; i++)
			place.host[list[i]] = RunStrictDigits(m.source + list[i] * rowBytes, GetDigits(in, 0), in.scales.data(), m.cols / 32);
		good = link.fillWords(place.scores + m.rows * 4, 0, 4) == 0;
	}
	else if (good && count)
	{
		CardAddress reach = s.input + m.cols, scores = place.scores, list = scores + m.rows * 4, weights = m.weights;
		unsigned blockCount = (unsigned)(m.cols / 32);
		void* arguments[] = { &weights, &s.input, &reach, &scores, &list, &blockCount };
		if (count <= CARD_LIST)
			good = link.launch(s.strictKernel, (count + CARD_STRICT_LANES - 1) / CARD_STRICT_LANES, 1, 1, CARD_STRICT_LANES, 1, 1, 0, nullptr, arguments, nullptr) == 0 &&
				link.copyOut(place.host, place.scores, bytes) == 0;
		good = good && link.fillWords(list, 0, 4) == 0; // The count stays zero until a row is in doubt.
	}
	if (!good)
	{
		s.open = false;
		std::cerr << "the card stopped answering: the linear layers go back to the processor" << std::endl;
	}
	if (!good || count > CARD_LIST)
	{
		s.refused++;
		return nullptr;
	}
	s.products++;
	s.again += count;
	return place.host;
}

inline WeightView CutRows(const WeightView& w, uint64_t first, uint64_t rows)
{
	WeightView part = w;
	part.data = w.data + first * w.rowBytes;
	part.rows = rows;
	return part;
}

// The products of one input, that has its digits: first.out and second.out are the outputs of the rows of `w` and of the ones after
// them (null: none). `others` runs on the processor meanwhile, and is left empty. False: nothing was done.
inline bool RunCardLinear(Storage storage, const CardMatrix& m, int place, const WeightView& first, float* firstOut, const WeightView* second, float* secondOut, const FewInputs& in, std::vector<Product>& others)
{
	CardLinear& s = GetCardLinear();
	if (!s.open || !m.source || m.source != first.data || storage != STORAGE_DECODE || !StartCardRows(m, s.places[place], in))
		return false;
	uint64_t secondRows = second ? second->rows : 0, fromFirst = std::min(m.rows, first.rows), fromSecond = m.rows - fromFirst;
	WeightView leftFirst = CutRows(first, fromFirst, first.rows - fromFirst), leftSecond;
	if (leftFirst.rows)
		AddProduct(others, leftFirst, 0, in, firstOut + fromFirst);
	if (secondRows > fromSecond)
	{
		leftSecond = CutRows(*second, fromSecond, secondRows - fromSecond);
		AddProduct(others, leftSecond, 0, in, secondOut + fromSecond);
	}
	RunProducts(storage, others);
	others.clear();
	if (const float* scores = EndCardRows(m, s.places[place], in))
	{
		memcpy(firstOut, scores, fromFirst * 4);
		if (fromSecond && secondOut)
			memcpy(secondOut, scores + fromFirst, fromSecond * 4);
		return true;
	}
	WeightView againFirst = CutRows(first, 0, fromFirst), againSecond;
	AddProduct(others, againFirst, 0, in, firstOut);
	if (fromSecond)
	{
		againSecond = CutRows(*second, 0, fromSecond);
		AddProduct(others, againSecond, 0, in, secondOut);
	}
	RunProducts(storage, others);
	others.clear();
	return true;
}
