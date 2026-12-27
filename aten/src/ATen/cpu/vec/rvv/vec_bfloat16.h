#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/vec_16bit_float.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <>
struct is_vec_specialized_for<BFloat16> : std::bool_constant<true> {};

template <>
class Vectorized<BFloat16> : public Vectorized16<BFloat16> {
 public:
  using Vectorized16::Vectorized16;
  using value_type = BFloat16;

  Vectorized<BFloat16> frac() const;

  Vectorized<BFloat16> eq(const Vectorized<BFloat16>& other) const;
  Vectorized<BFloat16> ne(const Vectorized<BFloat16>& other) const;
  Vectorized<BFloat16> gt(const Vectorized<BFloat16>& other) const;
  Vectorized<BFloat16> ge(const Vectorized<BFloat16>& other) const;
  Vectorized<BFloat16> lt(const Vectorized<BFloat16>& other) const;
  Vectorized<BFloat16> le(const Vectorized<BFloat16>& other) const;
};

Vectorized<BFloat16> inline operator+(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return rvv_binary_op_as_fp32(
      a, b, [](vfloat32_rvv x, vfloat32_rvv y) { return x + y; });
}

Vectorized<BFloat16> inline operator-(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return rvv_binary_op_as_fp32(
      a, b, [](vfloat32_rvv x, vfloat32_rvv y) { return x - y; });
}

Vectorized<BFloat16> inline operator*(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return rvv_binary_op_as_fp32(
      a, b, [](vfloat32_rvv x, vfloat32_rvv y) { return x * y; });
}

Vectorized<BFloat16> inline operator/(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return rvv_binary_op_as_fp32(
      a, b, [](vfloat32_rvv x, vfloat32_rvv y) { return x / y; });
}

Vectorized<BFloat16> inline operator&(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return vuint16_rvv(a) & vuint16_rvv(b);
}

Vectorized<BFloat16> inline operator|(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return vuint16_rvv(a) | vuint16_rvv(b);
}

Vectorized<BFloat16> inline operator^(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return vuint16_rvv(a) ^ vuint16_rvv(b);
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::eq(
    const Vectorized<BFloat16>& other) const {
  return (*this == other) & Vectorized<BFloat16>(BFloat16(1.0f));
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::ne(
    const Vectorized<BFloat16>& other) const {
  return (*this != other) & Vectorized<BFloat16>(BFloat16(1.0f));
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::gt(
    const Vectorized<BFloat16>& other) const {
  return (*this > other) & Vectorized<BFloat16>(BFloat16(1.0f));
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::ge(
    const Vectorized<BFloat16>& other) const {
  return (*this >= other) & Vectorized<BFloat16>(BFloat16(1.0f));
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::lt(
    const Vectorized<BFloat16>& other) const {
  return (*this < other) & Vectorized<BFloat16>(BFloat16(1.0f));
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::le(
    const Vectorized<BFloat16>& other) const {
  return (*this <= other) & Vectorized<BFloat16>(BFloat16(1.0f));
}

inline Vectorized<BFloat16> Vectorized<BFloat16>::frac() const {
  return *this - this->trunc();
}

template <>
Vectorized<BFloat16> inline maximum(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return rvv_binary_op_as_fp32(a, b, [](vfloat32_rvv x, vfloat32_rvv y) {
    return rvv_max_nan_f32(x, y);
  });
}

template <>
Vectorized<BFloat16> inline minimum(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b) {
  return rvv_binary_op_as_fp32(a, b, [](vfloat32_rvv x, vfloat32_rvv y) {
    return rvv_min_nan_f32(x, y);
  });
}

template <>
Vectorized<BFloat16> inline clamp(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& min,
    const Vectorized<BFloat16>& max) {
  vfloat32_rvv a_lo, a_hi, min_lo, min_hi, max_lo, max_hi;
  rvv_cvtbf16_fp32_16(vuint16_rvv(a), a_lo, a_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(min), min_lo, min_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(max), max_lo, max_hi);
  vfloat32_rvv lo1 = (min_lo > a_lo) ? min_lo : a_lo;
  vfloat32_rvv lo2 = (min_hi > a_hi) ? min_hi : a_hi;
  vfloat32_rvv o1 = (max_lo < lo1) ? max_lo : lo1;
  vfloat32_rvv o2 = (max_hi < lo2) ? max_hi : lo2;
  return rvv_cvtfp32_bf16_16(o1, o2);
}

template <>
Vectorized<BFloat16> inline clamp_max(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& max) {
  return rvv_binary_op_as_fp32(a, max, [](vfloat32_rvv x, vfloat32_rvv mx) {
    return (mx < x) ? mx : x;
  });
}

template <>
Vectorized<BFloat16> inline clamp_min(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& min) {
  return rvv_binary_op_as_fp32(a, min, [](vfloat32_rvv x, vfloat32_rvv mn) {
    return (mn > x) ? mn : x;
  });
}

template <>
inline void convert(const BFloat16* src, BFloat16* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<BFloat16>::size();
       i += Vectorized<BFloat16>::size()) {
    Vectorized<BFloat16>::loadu(src + i).store(dst + i);
  }
  for (; i < n; ++i) {
    dst[i] = src[i];
  }
}

template <>
inline void convert(const float* src, BFloat16* dst, int64_t n) {
  int64_t i = 0;
  for (; i + Vectorized<BFloat16>::size() <= n;
       i += Vectorized<BFloat16>::size()) {
    vfloat32_rvv a = Vectorized<float>::loadu(src + i);
    vfloat32_rvv b = Vectorized<float>::loadu(src + i + 8);
    Vectorized<BFloat16>(rvv_cvtfp32_bf16_16(a, b)).store(dst + i);
  }
  for (; i < n; ++i) {
    dst[i] = c10::convert<BFloat16>(src[i]);
  }
}

template <>
inline void convert(const BFloat16* src, float* dst, int64_t n) {
  int64_t i = 0;
  for (; i + Vectorized<BFloat16>::size() <= n;
       i += Vectorized<BFloat16>::size()) {
    vfloat32_rvv o1, o2;
    rvv_cvtbf16_fp32_16(Vectorized<BFloat16>::loadu(src + i), o1, o2);
    Vectorized<float>(o1).store(dst + i);
    Vectorized<float>(o2).store(dst + i + 8);
  }
  for (; i < n; ++i) {
    dst[i] = c10::convert<float>(src[i]);
  }
}

template <>
inline void convert(const double* src, BFloat16* dst, int64_t n) {
  rvv_convert_f64_to_bf16(src, dst, n);
}

template <>
Vectorized<BFloat16> inline fmadd(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b,
    const Vectorized<BFloat16>& c) {
  vfloat32_rvv a_lo, a_hi, b_lo, b_hi, c_lo, c_hi;
  rvv_cvtbf16_fp32_16(vuint16_rvv(a), a_lo, a_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(b), b_lo, b_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(c), c_lo, c_hi);
  return rvv_cvtfp32_bf16_16(
      rvv_fma_f32(a_lo, b_lo, c_lo), rvv_fma_f32(a_hi, b_hi, c_hi));
}

template <>
Vectorized<BFloat16> inline fnmadd(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b,
    const Vectorized<BFloat16>& c) {
  vfloat32_rvv a_lo, a_hi, b_lo, b_hi, c_lo, c_hi;
  rvv_cvtbf16_fp32_16(vuint16_rvv(a), a_lo, a_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(b), b_lo, b_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(c), c_lo, c_hi);
  return rvv_cvtfp32_bf16_16(
      rvv_fnma_f32(a_lo, b_lo, c_lo), rvv_fnma_f32(a_hi, b_hi, c_hi));
}

template <>
Vectorized<BFloat16> inline fmsub(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b,
    const Vectorized<BFloat16>& c) {
  vfloat32_rvv a_lo, a_hi, b_lo, b_hi, c_lo, c_hi;
  rvv_cvtbf16_fp32_16(vuint16_rvv(a), a_lo, a_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(b), b_lo, b_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(c), c_lo, c_hi);
  return rvv_cvtfp32_bf16_16(
      rvv_fms_f32(a_lo, b_lo, c_lo), rvv_fms_f32(a_hi, b_hi, c_hi));
}

template <>
Vectorized<BFloat16> inline fnmsub(
    const Vectorized<BFloat16>& a,
    const Vectorized<BFloat16>& b,
    const Vectorized<BFloat16>& c) {
  vfloat32_rvv a_lo, a_hi, b_lo, b_hi, c_lo, c_hi;
  rvv_cvtbf16_fp32_16(vuint16_rvv(a), a_lo, a_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(b), b_lo, b_hi);
  rvv_cvtbf16_fp32_16(vuint16_rvv(c), c_lo, c_hi);
  return rvv_cvtfp32_bf16_16(
      rvv_fnms_f32(a_lo, b_lo, c_lo), rvv_fnms_f32(a_hi, b_hi, c_hi));
}

ATEN_RVV_CONVERT_VECTORIZED_INIT(BFloat16, bfloat16)
ATEN_RVV_LOAD_FP32_VECTORIZED_INIT(BFloat16, bf16)

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
