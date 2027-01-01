#pragma once
// The AVX-512 instructions our products use, for processors that only have AVX2 (Intel 12th to 14th
// generation and older): each 512-bit register is a pair of 256-bit ones. Same names, same
// results in every lane, so the code above stays one. With AVX-512 this file does nothing.
//
// Only what is used here exists. Byte products are exact with or without AVX-VNNI.

#include <immintrin.h>

#if !defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define DQ_WIDE_PAIRS

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace wide
{
#define WIDE inline __attribute__((always_inline))

struct Real { __m256 a, b; };
struct Double { __m256d a, b; };
struct Whole { __m256i a, b; };

WIDE const __m256i* GetPart(const void* p, int part) { return (const __m256i*)((const char*)p + 32 * part); }

// Four products of a byte without sign by one with sign, added to each 32-bit lane.
WIDE __m256i AddBytes(__m256i sum, __m256i u, __m256i s)
{
#ifdef __AVXVNNI__
	return _mm256_dpbusd_avx_epi32(sum, u, s);
#else
	// Even and odd bytes apart, in 16 bits: maddubs would saturate.
	__m256i even = _mm256_madd_epi16(_mm256_and_si256(u, _mm256_set1_epi16(255)), _mm256_srai_epi16(_mm256_slli_epi16(s, 8), 8));
	__m256i odd = _mm256_madd_epi16(_mm256_srli_epi16(u, 8), _mm256_srai_epi16(s, 8));
	return _mm256_add_epi32(sum, _mm256_add_epi32(even, odd));
#endif
}

// 32-bit whole numbers.
WIDE Whole ZeroWhole() { return { _mm256_setzero_si256(), _mm256_setzero_si256() }; }
WIDE Whole LoadWhole(const void* p) { return { _mm256_loadu_si256(GetPart(p, 0)), _mm256_loadu_si256(GetPart(p, 1)) }; }
WIDE void StoreWhole(void* p, Whole x) { _mm256_storeu_si256((__m256i*)p, x.a); _mm256_storeu_si256((__m256i*)p + 1, x.b); }
WIDE Whole FillBytes(char v) { return { _mm256_set1_epi8(v), _mm256_set1_epi8(v) }; }
WIDE Whole FillShorts(short v) { return { _mm256_set1_epi16(v), _mm256_set1_epi16(v) }; }
WIDE Whole FillWholes(int v) { return { _mm256_set1_epi32(v), _mm256_set1_epi32(v) }; }
WIDE Whole FillFirst(__m128i v) { return { _mm256_broadcastd_epi32(v), _mm256_broadcastd_epi32(v) }; }
WIDE Whole AddWholes(Whole x, Whole y) { return { _mm256_add_epi32(x.a, y.a), _mm256_add_epi32(x.b, y.b) }; }
WIDE Whole SubWholes(Whole x, Whole y) { return { _mm256_sub_epi32(x.a, y.a), _mm256_sub_epi32(x.b, y.b) }; }
WIDE Whole SubShorts(Whole x, Whole y) { return { _mm256_sub_epi16(x.a, y.a), _mm256_sub_epi16(x.b, y.b) }; }
WIDE Whole MulShorts(Whole x, Whole y) { return { _mm256_mullo_epi16(x.a, y.a), _mm256_mullo_epi16(x.b, y.b) }; }
WIDE Whole MulWholes(Whole x, Whole y) { return { _mm256_mullo_epi32(x.a, y.a), _mm256_mullo_epi32(x.b, y.b) }; }
WIDE Whole AddShortProducts(Whole x, Whole y) { return { _mm256_madd_epi16(x.a, y.a), _mm256_madd_epi16(x.b, y.b) }; }
WIDE Whole AndBits(Whole x, Whole y) { return { _mm256_and_si256(x.a, y.a), _mm256_and_si256(x.b, y.b) }; }
WIDE Whole ShiftShortsRight(Whole x, int n) { return { _mm256_srli_epi16(x.a, n), _mm256_srli_epi16(x.b, n) }; }
WIDE Whole ShiftWholesLeft(Whole x, int n) { return { _mm256_slli_epi32(x.a, n), _mm256_slli_epi32(x.b, n) }; }
WIDE Whole AddByteProducts(Whole sum, Whole u, Whole s) { return { AddBytes(sum.a, u.a, s.a), AddBytes(sum.b, u.b, s.b) }; }
// These work inside each 128 bits, in both widths.
WIDE Whole PairLow32(Whole x, Whole y) { return { _mm256_unpacklo_epi32(x.a, y.a), _mm256_unpacklo_epi32(x.b, y.b) }; }
WIDE Whole PairHigh32(Whole x, Whole y) { return { _mm256_unpackhi_epi32(x.a, y.a), _mm256_unpackhi_epi32(x.b, y.b) }; }
WIDE Whole PairLow64(Whole x, Whole y) { return { _mm256_unpacklo_epi64(x.a, y.a), _mm256_unpacklo_epi64(x.b, y.b) }; }
WIDE Whole PairHigh64(Whole x, Whole y) { return { _mm256_unpackhi_epi64(x.a, y.a), _mm256_unpackhi_epi64(x.b, y.b) }; }
WIDE Whole WidenSigned8(__m256i x) { return { _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1)) }; }
WIDE Whole WidenPlain8(__m256i x) { return { _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(x, 1)) }; }
WIDE Whole WidenPlain16(__m256i x) { return { _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1)) }; }
WIDE Whole JoinWhole(__m256i a, __m256i b) { return { a, b }; }
WIDE __m256i GetHalf(Whole x, int part) { return part ? x.b : x.a; }

// Any two of the four 128-bit parts of x, then any two of y.
template <int M>
WIDE Whole MixParts(Whole x, Whole y)
{
	__m128i px[4] = { _mm256_castsi256_si128(x.a), _mm256_extracti128_si256(x.a, 1), _mm256_castsi256_si128(x.b), _mm256_extracti128_si256(x.b, 1) };
	__m128i py[4] = { _mm256_castsi256_si128(y.a), _mm256_extracti128_si256(y.a, 1), _mm256_castsi256_si128(y.b), _mm256_extracti128_si256(y.b, 1) };
	return { _mm256_set_m128i(px[(M >> 2) & 3], px[M & 3]), _mm256_set_m128i(py[(M >> 6) & 3], py[(M >> 4) & 3]) };
}

WIDE int SumWholes(Whole x)
{
	__m256i s = _mm256_add_epi32(x.a, x.b);
	__m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
	t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e));
	return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1)));
}

// The low byte of the 16 lanes.
WIDE __m128i TakeLowBytes(Whole x)
{
	const __m256i pick = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
	__m256i a = _mm256_shuffle_epi8(x.a, pick), b = _mm256_shuffle_epi8(x.b, pick);
	__m128i low = _mm_unpacklo_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
	return _mm_unpacklo_epi64(low, _mm_unpacklo_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1)));
}

// 32-bit reals.
WIDE Real LoadReal(const void* p) { return { _mm256_loadu_ps((const float*)p), _mm256_loadu_ps((const float*)p + 8) }; }
WIDE Real FillReal(float v) { return { _mm256_set1_ps(v), _mm256_set1_ps(v) }; }
WIDE Real AddReal(Real x, Real y) { return { _mm256_add_ps(x.a, y.a), _mm256_add_ps(x.b, y.b) }; }
WIDE Real MulReal(Real x, Real y) { return { _mm256_mul_ps(x.a, y.a), _mm256_mul_ps(x.b, y.b) }; }
WIDE void StoreReal(float* p, Real x) { _mm256_storeu_ps(p, x.a); _mm256_storeu_ps(p + 8, x.b); }
WIDE Real SubReal(Real x, Real y) { return { _mm256_sub_ps(x.a, y.a), _mm256_sub_ps(x.b, y.b) }; }
WIDE Real DivReal(Real x, Real y) { return { _mm256_div_ps(x.a, y.a), _mm256_div_ps(x.b, y.b) }; }
WIDE Real MaxReal(Real x, Real y) { return { _mm256_max_ps(x.a, y.a), _mm256_max_ps(x.b, y.b) }; }
WIDE Real AndReal(Real x, Real y) { return { _mm256_and_ps(x.a, y.a), _mm256_and_ps(x.b, y.b) }; }
WIDE Real OrReal(Real x, Real y) { return { _mm256_or_ps(x.a, y.a), _mm256_or_ps(x.b, y.b) }; }
WIDE Real SizeReal(Real x) { __m256 sign = _mm256_set1_ps(-0.0f); return { _mm256_andnot_ps(sign, x.a), _mm256_andnot_ps(sign, x.b) }; }
WIDE Real SeeAsReal(Whole x) { return { _mm256_castsi256_ps(x.a), _mm256_castsi256_ps(x.b) }; }
WIDE Whole CutReal(Real x) { return { _mm256_cvttps_epi32(x.a), _mm256_cvttps_epi32(x.b) }; }
WIDE Real OpenHalves(__m256i x) { return { _mm256_cvtph_ps(_mm256_castsi256_si128(x)), _mm256_cvtph_ps(_mm256_extracti128_si256(x, 1)) }; }
WIDE __m256 GetHalf(Real x, int part) { return part ? x.b : x.a; }
// Always to the nearest, ties to even: the only rounding used here.
WIDE __m256i CloseHalves(Real x) { return _mm256_set_m128i(_mm256_cvtps_ph(x.b, _MM_FROUND_TO_NEAREST_INT), _mm256_cvtps_ph(x.a, _MM_FROUND_TO_NEAREST_INT)); }

WIDE float GetMost(Real x)
{
	__m256 m = _mm256_max_ps(x.a, x.b);
	__m128 t = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
	t = _mm_max_ps(t, _mm_movehl_ps(t, t));
	return _mm_cvtss_f32(_mm_max_ss(t, _mm_movehdup_ps(t)));
}

// The first lanes of the mask, never touching the memory after them.
WIDE Real LoadSome(unsigned mask, const float* p)
{
	if (mask == 0xffff)
		return LoadReal(p);
	alignas(32) float part[16] = {};
	std::memcpy(part, p, 4 * (size_t)__builtin_popcount(mask));
	return LoadReal(part);
}

// 64-bit reals.
WIDE Double ZeroDouble() { return { _mm256_setzero_pd(), _mm256_setzero_pd() }; }
WIDE Double LoadDouble(const double* p) { return { _mm256_loadu_pd(p), _mm256_loadu_pd(p + 4) }; }
WIDE void StoreDouble(double* p, Double x) { _mm256_storeu_pd(p, x.a); _mm256_storeu_pd(p + 4, x.b); }
WIDE Double FillDouble(double v) { return { _mm256_set1_pd(v), _mm256_set1_pd(v) }; }
WIDE Double AddDouble(Double x, Double y) { return { _mm256_add_pd(x.a, y.a), _mm256_add_pd(x.b, y.b) }; }
WIDE Double SubDouble(Double x, Double y) { return { _mm256_sub_pd(x.a, y.a), _mm256_sub_pd(x.b, y.b) }; }
WIDE Double MulDouble(Double x, Double y) { return { _mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b) }; }
WIDE Double MulAddDouble(Double x, Double y, Double z) { return { _mm256_fmadd_pd(x.a, y.a, z.a), _mm256_fmadd_pd(x.b, y.b, z.b) }; }
WIDE Double SizeDouble(Double x) { __m256d sign = _mm256_set1_pd(-0.0); return { _mm256_andnot_pd(sign, x.a), _mm256_andnot_pd(sign, x.b) }; }
WIDE Double WidenReal(__m256 x) { return { _mm256_cvtps_pd(_mm256_castps256_ps128(x)), _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)) }; }
WIDE Double WidenWhole(__m256i x) { return { _mm256_cvtepi32_pd(_mm256_castsi256_si128(x)), _mm256_cvtepi32_pd(_mm256_extracti128_si256(x, 1)) }; }

// The order of the AVX-512 one: halves, quarters, pairs.
WIDE double SumDouble(Double x)
{
	__m256d s = _mm256_add_pd(x.a, x.b);
	__m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
	return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
}
#undef WIDE
}

#define __m512 wide::Real
#define __m512d wide::Double
#define __m512i wide::Whole
#undef _mm256_dpbusd_epi32
#define _mm256_dpbusd_epi32(s, u, w) wide::AddBytes(s, u, w)
#define _mm512_setzero_si512() wide::ZeroWhole()
#define _mm512_loadu_si512(p) wide::LoadWhole(p)
#define _mm512_store_si512(p, x) wide::StoreWhole(p, x)
#define _mm512_set1_epi8(v) wide::FillBytes(v)
#define _mm512_set1_epi16(v) wide::FillShorts(v)
#define _mm512_set1_epi32(v) wide::FillWholes(v)
#define _mm512_broadcastd_epi32(v) wide::FillFirst(v)
#define _mm512_add_epi32(x, y) wide::AddWholes(x, y)
#define _mm512_sub_epi32(x, y) wide::SubWholes(x, y)
#define _mm512_sub_epi16(x, y) wide::SubShorts(x, y)
#define _mm512_mullo_epi16(x, y) wide::MulShorts(x, y)
#define _mm512_mullo_epi32(x, y) wide::MulWholes(x, y)
#define _mm512_madd_epi16(x, y) wide::AddShortProducts(x, y)
#define _mm512_storeu_si512(p, x) wide::StoreWhole(p, x)
#define _mm512_and_si512(x, y) wide::AndBits(x, y)
#undef _mm512_srli_epi16
#define _mm512_srli_epi16(x, n) wide::ShiftShortsRight(x, n)
#undef _mm512_slli_epi32
#define _mm512_slli_epi32(x, n) wide::ShiftWholesLeft(x, n)
#define _mm512_dpbusd_epi32(s, u, w) wide::AddByteProducts(s, u, w)
#define _mm512_unpacklo_epi32(x, y) wide::PairLow32(x, y)
#define _mm512_unpackhi_epi32(x, y) wide::PairHigh32(x, y)
#define _mm512_unpacklo_epi64(x, y) wide::PairLow64(x, y)
#define _mm512_unpackhi_epi64(x, y) wide::PairHigh64(x, y)
#undef _mm512_shuffle_i64x2
#define _mm512_shuffle_i64x2(x, y, m) wide::MixParts<m>(x, y)
#define _mm512_cvtepi8_epi16(x) wide::WidenSigned8(x)
#define _mm512_cvtepu8_epi16(x) wide::WidenPlain8(x)
#define _mm512_cvtepu16_epi32(x) wide::WidenPlain16(x)
#define _mm512_castsi256_si512(x) wide::JoinWhole(x, _mm256_setzero_si256())
#define _mm512_zextsi256_si512(x) wide::JoinWhole(x, _mm256_setzero_si256())
#undef _mm512_inserti64x4
#define _mm512_inserti64x4(x, y, part) wide::JoinWhole(wide::GetHalf(x, 0), y)
#define _mm512_castsi512_si256(x) wide::GetHalf(x, 0)
#undef _mm512_extracti64x4_epi64
#define _mm512_extracti64x4_epi64(x, part) wide::GetHalf(x, part)
#define _mm512_reduce_add_epi32(x) wide::SumWholes(x)
#define _mm512_cvtepi32_epi8(x) wide::TakeLowBytes(x)
#define _mm512_loadu_ps(p) wide::LoadReal(p)
#define _mm512_maskz_loadu_ps(mask, p) wide::LoadSome(mask, p)
#define _mm512_set1_ps(v) wide::FillReal(v)
#define _mm512_add_ps(x, y) wide::AddReal(x, y)
#define _mm512_mul_ps(x, y) wide::MulReal(x, y)
#define _mm512_storeu_ps(p, x) wide::StoreReal(p, x)
#define _mm512_load_ps(p) wide::LoadReal(p)
#define _mm512_sub_ps(x, y) wide::SubReal(x, y)
#define _mm512_div_ps(x, y) wide::DivReal(x, y)
#define _mm512_max_ps(x, y) wide::MaxReal(x, y)
#define _mm512_and_ps(x, y) wide::AndReal(x, y)
#define _mm512_or_ps(x, y) wide::OrReal(x, y)
#define _mm512_abs_ps(x) wide::SizeReal(x)
#define _mm512_reduce_max_ps(x) wide::GetMost(x)
#define _mm512_castsi512_ps(x) wide::SeeAsReal(x)
#define _mm512_cvttps_epi32(x) wide::CutReal(x)
#define _mm512_cvtph_ps(x) wide::OpenHalves(x)
#undef _mm512_cvtps_ph
#define _mm512_cvtps_ph(x, rounding) wide::CloseHalves(x)
#define _mm512_castps512_ps256(x) wide::GetHalf(x, 0)
#undef _mm512_extractf32x8_ps
#define _mm512_extractf32x8_ps(x, part) wide::GetHalf(x, part)
#define _mm512_setzero_pd() wide::ZeroDouble()
#define _mm512_loadu_pd(p) wide::LoadDouble(p)
#define _mm512_load_pd(p) wide::LoadDouble(p)
#define _mm512_storeu_pd(p, x) wide::StoreDouble(p, x)
#define _mm512_store_pd(p, x) wide::StoreDouble(p, x)
#define _mm512_set1_pd(v) wide::FillDouble(v)
#define _mm512_add_pd(x, y) wide::AddDouble(x, y)
#define _mm512_sub_pd(x, y) wide::SubDouble(x, y)
#define _mm512_mul_pd(x, y) wide::MulDouble(x, y)
#define _mm512_fmadd_pd(x, y, z) wide::MulAddDouble(x, y, z)
#define _mm512_abs_pd(x) wide::SizeDouble(x)
#define _mm512_reduce_add_pd(x) wide::SumDouble(x)
#define _mm512_cvtps_pd(x) wide::WidenReal(x)
#define _mm512_cvtepi32_pd(x) wide::WidenWhole(x)
#endif
