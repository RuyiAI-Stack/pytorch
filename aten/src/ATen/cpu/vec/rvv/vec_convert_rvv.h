#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>
#include <ATen/cpu/vec/rvv/vec_bfloat16.h>
#include <ATen/cpu/vec/rvv/vec_double.h>
#include <ATen/cpu/vec/rvv/vec_float.h>
#include <ATen/cpu/vec/rvv/vec_half.h>
#include <ATen/cpu/vec/rvv/vec_int.h>
#include <ATen/cpu/vec/vec_convert.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <>
struct VecConvert<float, 1, BFloat16, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<BFloat16, 1>& src) {
    vuint16_rvv u16 = src[0];
    vuint16x8_rvv lo =
        __builtin_shufflevector(u16, u16, 0, 1, 2, 3, 4, 5, 6, 7);
    return Vectorized<float>(rvv_cvtbf16_fp32_8(lo));
  }
};

template <>
struct VecConvert<float, 2, BFloat16, 1> {
  static inline VectorizedN<float, 2> apply(
      const VectorizedN<BFloat16, 1>& src) {
    VectorizedN<float, 2> res;
    std::tie(res[0], res[1]) = convert_bfloat16_float(src[0]);
    return res;
  }
};

template <>
struct VecConvert<BFloat16, 1, float, 1> {
  static inline VectorizedN<BFloat16, 1> apply(
      const VectorizedN<float, 1>& src) {
    vuint16x8_rvv lo = rvv_cvtfp32_bf16_8(src[0]);
    vuint16x8_rvv zero{};
    return Vectorized<BFloat16>(__builtin_shufflevector(
        lo, zero, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
  }
};

template <>
struct VecConvert<BFloat16, 1, float, 2> {
  static inline VectorizedN<BFloat16, 1> apply(
      const VectorizedN<float, 2>& src) {
    return convert_float_bfloat16(src[0], src[1]);
  }
};

template <>
struct VecConvert<float, 1, Half, 1> {
  static inline VectorizedN<float, 1> apply(const VectorizedN<Half, 1>& src) {
    vuint16_rvv u16 = src[0];
    vuint16x8_rvv lo =
        __builtin_shufflevector(u16, u16, 0, 1, 2, 3, 4, 5, 6, 7);
    return Vectorized<float>(rvv_cvtfp16_fp32_8(lo));
  }
};

template <>
struct VecConvert<float, 2, Half, 1> {
  static inline VectorizedN<float, 2> apply(const VectorizedN<Half, 1>& src) {
    VectorizedN<float, 2> res;
    std::tie(res[0], res[1]) = convert_half_float(src[0]);
    return res;
  }
};

template <>
struct VecConvert<Half, 1, float, 1> {
  static inline VectorizedN<Half, 1> apply(const VectorizedN<float, 1>& src) {
    vuint16x8_rvv lo = rvv_cvtfp32_fp16_8(src[0]);
    vuint16x8_rvv zero{};
    return Vectorized<Half>(__builtin_shufflevector(
        lo, zero, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
  }
};

template <>
struct VecConvert<Half, 1, float, 2> {
  static inline VectorizedN<Half, 1> apply(const VectorizedN<float, 2>& src) {
    return convert_float_half(src[0], src[1]);
  }
};

template <>
struct VecConvert<int32_t, 1, float, 1> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<float, 1>& src) {
    return Vectorized<int32_t>(rvv_cvt_rtz_f32_i32(vfloat32_rvv(src[0])));
  }
};

template <>
struct VecConvert<float, 1, int32_t, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<int32_t, 1>& src) {
    return Vectorized<float>(
        __builtin_convertvector(vint32_rvv(src[0]), vfloat32_rvv));
  }
};

template <>
struct VecConvert<int64_t, 1, double, 1> {
  static inline VectorizedN<int64_t, 1> apply(
      const VectorizedN<double, 1>& src) {
    return Vectorized<int64_t>(rvv_cvt_rtz_f64_i64(vfloat64_rvv(src[0])));
  }
};

template <>
struct VecConvert<double, 1, int64_t, 1> {
  static inline VectorizedN<double, 1> apply(
      const VectorizedN<int64_t, 1>& src) {
    return Vectorized<double>(
        __builtin_convertvector(vint64_rvv(src[0]), vfloat64_rvv));
  }
};

template <>
struct VecConvert<int64_t, 2, int32_t, 1> {
  static inline VectorizedN<int64_t, 2> apply(
      const VectorizedN<int32_t, 1>& src) {
    vint32_rvv v = src[0];
    vint32x4_rvv lo = __builtin_shufflevector(v, v, 0, 1, 2, 3);
    vint32x4_rvv hi = __builtin_shufflevector(v, v, 4, 5, 6, 7);
    VectorizedN<int64_t, 2> res;
    res[0] = __builtin_convertvector(lo, vint64_rvv);
    res[1] = __builtin_convertvector(hi, vint64_rvv);
    return res;
  }
};

template <>
struct VecConvert<int32_t, 1, int64_t, 2> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<int64_t, 2>& src) {
    vint32x4_rvv lo = __builtin_convertvector(vint64_rvv(src[0]), vint32x4_rvv);
    vint32x4_rvv hi = __builtin_convertvector(vint64_rvv(src[1]), vint32x4_rvv);
    return Vectorized<int32_t>(
        __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
  }
};

template <>
struct VecConvert<double, 2, float, 1> {
  static inline VectorizedN<double, 2> apply(const VectorizedN<float, 1>& src) {
    vfloat32_rvv v = src[0];
    vfloat32x4_rvv lo = __builtin_shufflevector(v, v, 0, 1, 2, 3);
    vfloat32x4_rvv hi = __builtin_shufflevector(v, v, 4, 5, 6, 7);
    VectorizedN<double, 2> res;
    res[0] = __builtin_convertvector(lo, vfloat64_rvv);
    res[1] = __builtin_convertvector(hi, vfloat64_rvv);
    return res;
  }
};

template <>
struct VecConvert<float, 1, double, 2> {
  static inline VectorizedN<float, 1> apply(const VectorizedN<double, 2>& src) {
    vfloat32x4_rvv lo =
        __builtin_convertvector(vfloat64_rvv(src[0]), vfloat32x4_rvv);
    vfloat32x4_rvv hi =
        __builtin_convertvector(vfloat64_rvv(src[1]), vfloat32x4_rvv);
    return Vectorized<float>(
        __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
  }
};

template <>
struct VecConvert<int64_t, 2, float, 1> {
  static inline VectorizedN<int64_t, 2> apply(
      const VectorizedN<float, 1>& src) {
    auto d = VecConvert<double, 2, float, 1>::apply(src);
    VectorizedN<int64_t, 2> res;
    res[0] = rvv_cvt_rtz_f64_i64(vfloat64_rvv(d[0]));
    res[1] = rvv_cvt_rtz_f64_i64(vfloat64_rvv(d[1]));
    return res;
  }
};

template <>
struct VecConvert<float, 1, int64_t, 2> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<int64_t, 2>& src) {
    vfloat64_rvv d0 = __builtin_convertvector(vint64_rvv(src[0]), vfloat64_rvv);
    vfloat64_rvv d1 = __builtin_convertvector(vint64_rvv(src[1]), vfloat64_rvv);
    vfloat32x4_rvv lo = __builtin_convertvector(d0, vfloat32x4_rvv);
    vfloat32x4_rvv hi = __builtin_convertvector(d1, vfloat32x4_rvv);
    return Vectorized<float>(
        __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
  }
};

template <>
struct VecConvert<int32_t, 1, int8_t, 1> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<int8_t, 1>& src) {
    vint8_rvv v = src[0];
    vint8x8_rvv lo = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
    return Vectorized<int32_t>(__builtin_convertvector(lo, vint32_rvv));
  }
};

template <>
struct VecConvert<int32_t, 1, uint8_t, 1> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<uint8_t, 1>& src) {
    vuint8_rvv v = src[0];
    vuint8x8_rvv lo = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
    return Vectorized<int32_t>(__builtin_convertvector(lo, vint32_rvv));
  }
};

template <>
struct VecConvert<int16_t, 1, uint8_t, 1> {
  static inline VectorizedN<int16_t, 1> apply(
      const VectorizedN<uint8_t, 1>& src) {
    vuint8_rvv v = src[0];
    vuint8x16_rvv lo = __builtin_shufflevector(
        v, v, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return Vectorized<int16_t>(__builtin_convertvector(lo, vint16_rvv));
  }
};

template <>
struct VecConvert<int16_t, 1, int8_t, 1> {
  static inline VectorizedN<int16_t, 1> apply(
      const VectorizedN<int8_t, 1>& src) {
    vint8_rvv v = src[0];
    vint8x16_rvv lo = __builtin_shufflevector(
        v, v, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return Vectorized<int16_t>(__builtin_convertvector(lo, vint16_rvv));
  }
};

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
