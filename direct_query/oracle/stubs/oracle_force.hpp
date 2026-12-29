#pragma once
// Forced include, MSVC only: the compiler has no _Float16. This type has the
// same two conversions, done by F16C (IEEE binary16, nearest even). With g++
// the native _Float16 of the original text is used and this file is not.
#if defined(_MSC_VER)
#include <immintrin.h>
struct OracleFloat16 {
  unsigned short bits;
  explicit OracleFloat16(float value)
      : bits(static_cast<unsigned short>(_mm_extract_epi16(
            _mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT), 0))) {}
  explicit operator float() const {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
  }
};
#define _Float16 OracleFloat16
#endif
