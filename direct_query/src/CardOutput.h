#pragma once
// The output layer on the card, with the bits of the processor (the proof is in CardKernels.h). Off until OpenCardOutput; any
// failure leaves the product to the processor.

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "CardKernels.h"
#include "CardLink.h"
#include "FewColumns.h"

#ifdef __linux__
#include <sys/mman.h>
#endif

struct CardOutput
{
	bool open = false;
	const uint8_t* source = nullptr; // The matrix that is there.
	uint64_t rows = 0, cols = 0;
	CardAddress weights = 0, input = 0, scores = 0; // scores: [rows], then the list { count, 3 words, rows }.
	void* rowsKernel = nullptr;
	void* strictKernel = nullptr;
	uint8_t* inputHost = nullptr;
	float* scoresHost = nullptr;
	uint64_t products = 0, again = 0, refused = 0; // Again: rows added in the strict order.
};

inline CardOutput& GetCardOutput()
{
	static CardOutput* output = new CardOutput;
	return *output;
}

inline bool OpenCardOutput(const WeightView& w, bool edited, std::string& error)
{
	CardOutput& s = GetCardOutput();
	CardLink& link = GetCardLink();
	uint64_t blocks = w.cols / 32, bytes = w.rows * w.rowBytes, inputBytes = w.cols + blocks * 8, listBytes = 16 + 4ull * CARD_LIST;
	if (w.type != TYPE_Q8_0 || w.cols % 32 != 0 || w.rowBytes != blocks * 34 || w.experts != 1 || edited)
	{
		error = "the output matrix has another form";
		return false;
	}
	if (!EnterCard() || link.getFunction(&s.rowsKernel, link.module, "output_rows") != 0 || link.getFunction(&s.strictKernel, link.module, "output_strict") != 0)
	{
		error = "no kernels";
		return false;
	}
	if (link.allocate(&s.weights, bytes) != 0 || link.allocate(&s.input, inputBytes) != 0 || link.allocate(&s.scores, w.rows * 4 + listBytes) != 0 ||
		link.allocateHost((void**)&s.inputHost, inputBytes, 0) != 0 || link.allocateHost((void**)&s.scoresHost, w.rows * 4 + 16, 0) != 0)
	{
		error = "no room on the card for the output layer";
		return false;
	}
	const uint64_t PART = 16 << 20;
	for (uint64_t at = 0; at < bytes; at += PART)
		if (link.copyIn(s.weights + at, w.data + at, std::min(PART, bytes - at)) != 0)
		{
			error = "the copy to the card failed";
			return false;
		}
#ifdef __linux__
	// The memory these pages had goes to the experts. They come back from the file if someone reads them.
	uintptr_t first = ((uintptr_t)w.data + 4095) / 4096 * 4096, last = ((uintptr_t)w.data + bytes) / 4096 * 4096;
	if (last > first)
		madvise((void*)first, last - first, MADV_DONTNEED);
#endif
	s.source = w.data;
	s.rows = w.rows;
	s.cols = w.cols;
	s.open = true;
	return true;
}

inline bool HasCardOutput(const WeightView& w)
{
	const CardOutput& s = GetCardOutput();
	return s.open && w.data == s.source && w.rows == s.rows && w.cols == s.cols && w.type == TYPE_Q8_0;
}

// scores[rows] for one column of `in`. False: nothing was done.
inline bool RunCardOutput(const WeightView& w, const FewInputs& in, uint32_t column, float* scores)
{
	CardOutput& s = GetCardOutput();
	if (!HasCardOutput(w) || in.cols != w.cols || in.strict[column] || !EnterCard())
		return false;
	CardLink& link = GetCardLink();
	uint64_t blocks = s.cols / 32, inputBytes = s.cols + blocks * 8;
	const uint8_t* digits = GetDigits(in, column);
	const double* scales = in.scales.data() + column * blocks;
	float* pairs = (float*)(s.inputHost + s.cols);
	for (uint64_t b = 0; b < blocks; b++)
	{
		int size = 0;
		for (uint64_t i = b * 32; i < b * 32 + 32; i++)
		{
			int digit = (int)digits[i] - 127;
			s.inputHost[i] = (uint8_t)(int8_t)digit;
			size += std::abs(digit);
		}
		pairs[2 * b] = (float)scales[GetScaleSlot(b, blocks)];
		pairs[2 * b + 1] = (float)(size * 128);
		if (!std::isfinite(pairs[2 * b]))
			return false;
	}
	CardAddress list = s.scores + s.rows * 4;
	unsigned blockCount = (unsigned)blocks;
	void* arguments[] = { &s.weights, &s.input, nullptr, &s.scores, &list, &blockCount };
	CardAddress places = s.input + s.cols;
	arguments[2] = &places;
	bool good = link.copyIn(s.input, s.inputHost, inputBytes) == 0 && link.fillWords(list, 0, 4) == 0 &&
		link.launch(s.rowsKernel, (unsigned)s.rows, 1, 1, CARD_LANES, 1, 1, 0, nullptr, arguments, nullptr) == 0 &&
		link.launch(s.strictKernel, CARD_LIST / CARD_STRICT_LANES, 1, 1, CARD_STRICT_LANES, 1, 1, 0, nullptr, arguments, nullptr) == 0 &&
		link.copyOut(s.scoresHost, s.scores, s.rows * 4 + 16) == 0;
	uint32_t count = 0;
	if (good)
		memcpy(&count, s.scoresHost + s.rows, 4);
	if (!good || count > CARD_LIST)
	{
		s.refused++;
		if (!good)
		{
			s.open = false;
			std::cerr << "the card stopped answering: the output layer goes back to the processor" << std::endl;
		}
		return false;
	}
	s.products++;
	s.again += count;
	memcpy(scores, s.scoresHost, s.rows * 4);
	return true;
}
