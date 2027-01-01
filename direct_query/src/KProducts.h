#pragma once
// Products with weights of 4, 5 and 6 bits (KQuants.h) and inputs of 8 bits, a few inputs at a time or 64 side by side.
// Every output has the bits of SumKRow in Ops.h: each block of 32 gives one or two terms that are exact in a double,
// the additions come in another order, and CheckSum sends back to the strict order what the margin cannot settle.
// Included by FewColumns.h.

// 256 weights, ready to multiply.
struct OpenK
{
	__m512i weights[4]; // Codes, a byte each, in the order of the row.
	__m512i scales[4];  // Q6_K: the scale of each 32-bit lane of the products.
	__m512d scale;      // [8 blocks of 32] in BLOCK_ORDER.
	__m512d low;        // Q4_K, Q5_K: what goes out for each unit of input.
};

template <uint32_t TYPE>
constexpr uint32_t K_BYTES = TYPE == TYPE_Q4_K ? Q4_K_BYTES : TYPE == TYPE_Q5_K ? Q5_K_BYTES : Q6_K_BYTES;

inline __m512i JoinHalves(__m256i a, __m256i b)
{
	return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
}

inline __m256i LoadHalf(const uint8_t* p)
{
	return _mm256_loadu_si256((const __m256i*)p);
}

template <uint32_t TYPE>
inline __attribute__((always_inline)) void OpenKRegisters(const uint8_t* p, OpenK& out)
{
	const __m256i four = _mm256_set1_epi8(15);
	if constexpr (TYPE == TYPE_Q6_K)
	{
		const __m256i two = _mm256_set1_epi8(48), middle = _mm256_set1_epi8(32);
		for (int half = 0; half < 2; half++)
		{
			__m256i a = LoadHalf(p + half * 64), b = LoadHalf(p + half * 64 + 32), high = LoadHalf(p + 128 + half * 32);
			__m256i parts[4] = {
				_mm256_or_si256(_mm256_and_si256(a, four), _mm256_and_si256(_mm256_slli_epi16(high, 4), two)),
				_mm256_or_si256(_mm256_and_si256(b, four), _mm256_and_si256(_mm256_slli_epi16(high, 2), two)),
				_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), four), _mm256_and_si256(high, two)),
				_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), four), _mm256_and_si256(_mm256_srli_epi16(high, 2), two)) };
			for (int k = 0; k < 2; k++)
				out.weights[half * 2 + k] = JoinHalves(_mm256_sub_epi8(parts[2 * k], middle), _mm256_sub_epi8(parts[2 * k + 1], middle));
		}
		// A product of four bytes fits 16 bits with its sign, so madd with a scale alone in the low half multiplies the lane.
		__m128i scales = _mm_loadu_si128((const __m128i*)(p + 192));
		const __m128i pick = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
		const __m256i low = _mm256_set1_epi32(0xffff);
		for (int k = 0; k < 4; k++)
		{
			__m128i lanes = _mm_shuffle_epi8(scales, _mm_add_epi8(pick, _mm_set1_epi8((char)(4 * k))));
			out.scales[k] = JoinHalves(_mm256_and_si256(_mm256_cvtepi8_epi32(lanes), low), _mm256_and_si256(_mm256_cvtepi8_epi32(_mm_srli_si128(lanes, 8)), low));
		}
		out.scale = _mm512_set1_pd((double)DecodeShort(ReadShort(p + 208)));
	}
	else
	{
		const uint8_t* codes = p + (TYPE == TYPE_Q5_K ? 48 : 16);
		__m256i fifth = TYPE == TYPE_Q5_K ? LoadHalf(p + 16) : _mm256_setzero_si256();
		const __m256i one = _mm256_set1_epi8(1);
		for (int k = 0; k < 4; k++)
		{
			__m256i both = LoadHalf(codes + 32 * k);
			__m256i low = _mm256_and_si256(both, four), high = _mm256_and_si256(_mm256_srli_epi16(both, 4), four);
			if (TYPE == TYPE_Q5_K)
			{
				low = _mm256_or_si256(low, _mm256_slli_epi16(_mm256_and_si256(fifth, one), 4));
				high = _mm256_or_si256(high, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(fifth, 1), one), 4));
				fifth = _mm256_srli_epi16(fifth, 2);
			}
			out.weights[k] = JoinHalves(low, high);
		}
		uint32_t a, b, c;
		memcpy(&a, p + 4, 4);
		memcpy(&b, p + 8, 4);
		memcpy(&c, p + 12, 4);
		uint64_t scales = (a & 0x3f3f3f3fu) | (uint64_t)((c & 0x0f0f0f0fu) | (a >> 6 & 0x03030303u) << 4) << 32;
		uint64_t lows = (b & 0x3f3f3f3fu) | (uint64_t)((c >> 4 & 0x0f0f0f0fu) | (b >> 6 & 0x03030303u) << 4) << 32;
		const __m128i order = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1); // BLOCK_ORDER.
		auto widen = [&](uint64_t bytes) { return _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(_mm_cvtsi64_si128((long long)bytes), order))); };
		out.scale = _mm512_mul_pd(widen(scales), _mm512_set1_pd((double)DecodeShort(ReadShort(p))));
		out.low = _mm512_mul_pd(widen(lows), _mm512_set1_pd((double)DecodeShort(ReadShort(p + 2))));
	}
}

// For each block of 32, the sum of its digits times its scale: [blocks] in BLOCK_ORDER. Exact.
inline void SumInputBlocks(const uint8_t* digits, const double* scales, uint64_t blocks, double* out)
{
	const __m256i ones = _mm256_set1_epi8(1);
	for (uint64_t b = 0; b < blocks; b++)
	{
		__m256i sum = _mm256_dpbusd_epi32(_mm256_setzero_si256(), LoadHalf(digits + 32 * b), ones);
		uint64_t slot = GetScaleSlot(b, blocks);
		out[slot] = scales[slot] * (double)(_mm512_reduce_add_epi32(_mm512_zextsi256_si512(sum)) - 127 * 32);
	}
}

template <uint32_t TYPE, int N>
inline uint64_t RunRowsK(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, const FewColumn* columns)
{
	const __m512i bias = _mm512_set1_epi8(127), zero = _mm512_setzero_si512();
	uint64_t groups = w.cols / K_BLOCK, recomputed = 0;
	for (uint64_t r = firstRow; r < firstRow + rows; r++)
	{
		const uint8_t* p = GetWeightRow(w, expert, r);
		__m512d sum[N], size[N];
		for (int c = 0; c < N; c++)
			sum[c] = size[c] = _mm512_setzero_pd();
		for (uint64_t g = 0; g < groups; g++, p += K_BYTES<TYPE>)
		{
			OpenK k;
			OpenKRegisters<TYPE>(p, k);
			__m512i extra[4];
			for (int i = 0; i < 4; i++)
				extra[i] = _mm512_dpbusd_epi32(zero, bias, k.weights[i]);
			for (int c = 0; c < N; c++)
			{
				const uint8_t* q = columns[c].digits + g * K_BLOCK;
				__m512i part[4];
				for (int i = 0; i < 4; i++)
				{
					part[i] = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(q + 64 * i), k.weights[i]), extra[i]);
					if constexpr (TYPE == TYPE_Q6_K)
						part[i] = _mm512_madd_epi16(part[i], k.scales[i]);
				}
				__m512d scale = _mm512_mul_pd(k.scale, _mm512_loadu_pd(columns[c].scales + g * 8));
				__m512d term = _mm512_mul_pd(_mm512_cvtepi32_pd(SumBlocks(part[0], part[1], part[2], part[3])), scale);
				sum[c] = _mm512_add_pd(sum[c], term);
				size[c] = _mm512_add_pd(size[c], _mm512_abs_pd(term));
				if constexpr (TYPE != TYPE_Q6_K)
				{
					term = _mm512_mul_pd(k.low, _mm512_loadu_pd(columns[c].blockSums + g * 8));
					sum[c] = _mm512_sub_pd(sum[c], term);
					size[c] = _mm512_add_pd(size[c], _mm512_abs_pd(term));
				}
			}
		}
		for (int c = 0; c < N; c++)
			if (!CheckSum(_mm512_reduce_add_pd(sum[c]), _mm512_reduce_add_pd(size[c]), w.cols / 16, columns[c].y[r]))
			{
				columns[c].y[r] = RunStrictRow(STORAGE_DECODE, w, expert, r, columns[c].x, false);
				recomputed++;
			}
	}
	return recomputed;
}

template <uint32_t TYPE>
inline uint64_t RunColumnsK(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, FewColumn* columns, size_t count)
{
	uint64_t blocks = w.cols / 32, recomputed = 0;
	std::vector<double> sums(blocks * count);
	for (size_t c = 0; c < count; c++)
	{
		SumInputBlocks(columns[c].digits, columns[c].scales, blocks, sums.data() + c * blocks);
		columns[c].blockSums = sums.data() + c * blocks;
	}
	for (; count >= 4; count -= 4, columns += 4)
		recomputed += RunRowsK<TYPE, 4>(w, expert, firstRow, rows, columns);
	switch (count)
	{
	case 3: return recomputed + RunRowsK<TYPE, 3>(w, expert, firstRow, rows, columns);
	case 2: return recomputed + RunRowsK<TYPE, 2>(w, expert, firstRow, rows, columns);
	case 1: return recomputed + RunRowsK<TYPE, 1>(w, expert, firstRow, rows, columns);
	}
	return recomputed;
}

inline uint64_t RunColumnsK(const WeightView& w, uint64_t expert, uint64_t firstRow, uint64_t rows, FewColumn* columns, size_t count)
{
	switch (w.type)
	{
	case TYPE_Q4_K: return RunColumnsK<TYPE_Q4_K>(w, expert, firstRow, rows, columns, count);
	case TYPE_Q5_K: return RunColumnsK<TYPE_Q5_K>(w, expert, firstRow, rows, columns, count);
	default: return RunColumnsK<TYPE_Q6_K>(w, expert, firstRow, rows, columns, count);
	}
}

// Some rows opened once for the 64 columns of a tile.
struct OpenRows
{
	std::vector<int8_t> codes;      // [rows][cols]
	std::vector<double> scale, low; // [rows][blocks]. Q6_K: `scale` is d.
	std::vector<int32_t> scales;    // Q6_K: [rows][blocks][2]
	std::vector<double> norms, lowNorms; // [rows], a hair above.
};

template <uint32_t TYPE>
inline void FillOpenRows(OpenRows& out, const uint8_t* data, uint64_t rowBytes, uint64_t rows, uint64_t cols)
{
	uint64_t blocks = cols / 32;
	out.codes.resize(rows * cols);
	out.scale.resize(rows * blocks);
	out.low.assign(rows * blocks, 0);
	out.scales.resize(TYPE == TYPE_Q6_K ? rows * blocks * 2 : 0);
	out.norms.resize(rows);
	out.lowNorms.resize(rows);
	for (uint64_t r = 0; r < rows; r++)
	{
		double squares = 0, lows = 0;
		for (uint64_t g = 0; g < cols / K_BLOCK; g++)
		{
			const uint8_t* p = data + r * rowBytes + g * K_BYTES<TYPE>;
			OpenK k;
			OpenKRegisters<TYPE>(p, k);
			for (int i = 0; i < 4; i++)
				_mm512_storeu_si512(out.codes.data() + r * cols + g * K_BLOCK + 64 * i, k.weights[i]);
			alignas(64) double scale[8], low[8];
			_mm512_store_pd(scale, k.scale);
			if constexpr (TYPE != TYPE_Q6_K)
				_mm512_store_pd(low, k.low);
			for (int i = 0; i < 8; i++)
			{
				uint64_t at = r * blocks + g * 8 + BLOCK_ORDER[i];
				out.scale[at] = scale[i];
				squares += scale[i] * scale[i];
				if constexpr (TYPE != TYPE_Q6_K)
				{
					out.low[at] = low[i];
					lows += low[i] * low[i];
				}
			}
			if constexpr (TYPE == TYPE_Q6_K)
				for (int i = 0; i < 16; i++)
					out.scales[(r * blocks + g * 8) * 2 + i] = (int8_t)p[192 + i];
		}
		out.norms[r] = std::sqrt(squares) * (1 + 0x1p-30);
		out.lowNorms[r] = std::sqrt(lows) * (1 + 0x1p-30);
	}
}

// One block of 32 weights by the 64 columns, 16 digits of each at a time, each half with its scale.
inline void AddHalvesK(double* sums, const int8_t* codes, const int32_t* scales, double d, const uint8_t* x, const double* inputScales)
{
	__m512i dot[4];
	int offset = 0;
	for (int half = 0; half < 2; half++)
	{
		__m512i part[4];
		for (int k = 0; k < 4; k++)
			part[k] = _mm512_setzero_si512();
		for (int g = 0; g < 4; g++)
		{
			int32_t four;
			memcpy(&four, codes + half * 16 + 4 * g, 4);
			const __m512i weights = _mm512_set1_epi32(four);
			const uint8_t* q = x + (half * 4 + g) * 4 * 64;
			for (int k = 0; k < 4; k++)
				part[k] = _mm512_dpbusd_epi32(part[k], _mm512_loadu_si512(q + 64 * k), weights);
		}
		int sum = 0;
		for (int i = 0; i < 16; i++)
			sum += codes[half * 16 + i];
		offset += 127 * sum * scales[half];
		const __m512i scale = _mm512_set1_epi32(scales[half]);
		for (int k = 0; k < 4; k++)
			dot[k] = half ? _mm512_add_epi32(dot[k], _mm512_mullo_epi32(part[k], scale)) : _mm512_mullo_epi32(part[k], scale);
	}
	const __m512i less = _mm512_set1_epi32(offset);
	const __m512d scale = _mm512_set1_pd(d);
	for (int k = 0; k < 4; k++)
	{
		__m512i whole = _mm512_sub_epi32(dot[k], less);
		double* to = sums + 16 * k;
		_mm512_storeu_pd(to, _mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(whole)), _mm512_mul_pd(scale, _mm512_loadu_pd(inputScales + 16 * k)), _mm512_loadu_pd(to)));
		_mm512_storeu_pd(to + 8, _mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(whole, 1)), _mm512_mul_pd(scale, _mm512_loadu_pd(inputScales + 16 * k + 8)), _mm512_loadu_pd(to + 8)));
	}
}
