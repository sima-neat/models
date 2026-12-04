#pragma once

#include <cmath>
#include <cstddef>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace detr3d::cpu {
// Inspect exponent bits: no arithmetic, FP-mode change or NaN canonicalization.
inline bool finite(const float* values, std::size_t count) {
  std::size_t i = 0;
#if defined(__aarch64__)
  const auto exponent = vdupq_n_u32(0x7f800000u);
  auto invalid = vdupq_n_u32(0);
  for (; i+4 <= count; i += 4) {
    const auto bits = vreinterpretq_u32_f32(vld1q_f32(values+i));
    invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exponent), exponent));
  }
  if (vmaxvq_u32(invalid)) return false;
#endif
  for (; i < count; ++i) if (!std::isfinite(values[i])) return false;
  return true;
}

// One source pass, retaining every output bit and the existing finite check.
inline bool copy_finite(float* destination, const float* source, std::size_t count) {
#if defined(__aarch64__)
  const auto exponent = vdupq_n_u32(0x7f800000u);
  auto invalid = vdupq_n_u32(0);
  std::size_t i = 0;
  for (; i+4 <= count; i += 4) {
    const auto value = vld1q_f32(source+i);
    vst1q_f32(destination+i, value);
    invalid = vorrq_u32(invalid, vceqq_u32(
        vandq_u32(vreinterpretq_u32_f32(value), exponent), exponent));
  }
  bool valid = vmaxvq_u32(invalid) == 0;
  for (; i < count; ++i) { destination[i] = source[i]; valid &= std::isfinite(source[i]); }
  return valid;
#else
  std::memcpy(destination, source, count*sizeof(float));
  return finite(destination, count);
#endif
}
} // namespace detr3d::cpu
