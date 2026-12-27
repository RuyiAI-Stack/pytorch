#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec_base.h>

#if defined(CPU_CAPABILITY_RVV)
#include <ATen/cpu/vec/rvv/rvv_helper.h>
#include <ATen/cpu/vec/rvv/vec_bfloat16.h>
#include <ATen/cpu/vec/rvv/vec_complex.h>
#include <ATen/cpu/vec/rvv/vec_convert_rvv.h>
#include <ATen/cpu/vec/rvv/vec_double.h>
#include <ATen/cpu/vec/rvv/vec_float.h>
#include <ATen/cpu/vec/rvv/vec_half.h>
#include <ATen/cpu/vec/rvv/vec_int.h>
#include <ATen/cpu/vec/rvv/vec_mask_rvv.h>
#include <ATen/cpu/vec/rvv/vec_qint.h>
#endif

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ CAST (RVV) ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#define ATEN_RVV_DEFINE_CAST_PAIR(T1, V1, T2, V2)                 \
  template <>                                                     \
  inline Vectorized<T1> cast<T1, T2>(const Vectorized<T2>& src) { \
    return rvv_bitcast<V1>(V2(src));                              \
  }                                                               \
  template <>                                                     \
  inline Vectorized<T2> cast<T2, T1>(const Vectorized<T1>& src) { \
    return rvv_bitcast<V2>(V1(src));                              \
  }

ATEN_RVV_DEFINE_CAST_PAIR(float, vfloat32_rvv, double, vfloat64_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(float, vfloat32_rvv, int64_t, vint64_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(float, vfloat32_rvv, int32_t, vint32_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(float, vfloat32_rvv, int16_t, vint16_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(float, vfloat32_rvv, int8_t, vint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(float, vfloat32_rvv, uint8_t, vuint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(double, vfloat64_rvv, int64_t, vint64_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(double, vfloat64_rvv, int32_t, vint32_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(double, vfloat64_rvv, int16_t, vint16_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(double, vfloat64_rvv, int8_t, vint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(double, vfloat64_rvv, uint8_t, vuint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int64_t, vint64_rvv, int32_t, vint32_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int64_t, vint64_rvv, int16_t, vint16_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int64_t, vint64_rvv, int8_t, vint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int64_t, vint64_rvv, uint8_t, vuint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int32_t, vint32_rvv, int16_t, vint16_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int32_t, vint32_rvv, int8_t, vint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int32_t, vint32_rvv, uint8_t, vuint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int16_t, vint16_rvv, int8_t, vint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int16_t, vint16_rvv, uint8_t, vuint8_rvv)
ATEN_RVV_DEFINE_CAST_PAIR(int8_t, vint8_rvv, uint8_t, vuint8_rvv)

#undef ATEN_RVV_DEFINE_CAST_PAIR

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ GATHER ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

template <int64_t scale = 1>
std::enable_if_t<
    scale == 1 || scale == 2 || scale == 4 || scale == 8,
    Vectorized<
        double>> inline gather(const double* base_addr, const Vectorized<int64_t>& vindex) {
  __at_align__ int64_t idx[4];
  __at_align__ double out[4];
  vindex.store(idx);
  const auto* base_bytes = reinterpret_cast<const char*>(base_addr);
  for (int i = 0; i < 4; ++i) {
    std::memcpy(&out[i], base_bytes + idx[i] * scale, sizeof(double));
  }
  return Vectorized<double>::loadu(out);
}

template <int64_t scale = 1>
std::enable_if_t<
    scale == 1 || scale == 2 || scale == 4 || scale == 8,
    Vectorized<
        float>> inline gather(const float* base_addr, const Vectorized<int32_t>& vindex) {
  __at_align__ int32_t idx[8];
  __at_align__ float out[8];
  vindex.store(idx);
  const auto* base_bytes = reinterpret_cast<const char*>(base_addr);
  for (int i = 0; i < 8; ++i) {
    std::memcpy(
        &out[i],
        base_bytes + static_cast<int64_t>(idx[i]) * scale,
        sizeof(float));
  }
  return Vectorized<float>::loadu(out);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ MASK GATHER ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

template <int64_t scale = 1>
std::
    enable_if_t<scale == 1 || scale == 2 || scale == 4 || scale == 8, Vectorized<double>> inline mask_gather(
        const Vectorized<double>& src,
        const double* base_addr,
        const Vectorized<int64_t>& vindex,
        const Vectorized<double>& mask) {
  __at_align__ double out[4];
  __at_align__ int64_t idx[4];
  __at_align__ int64_t m[4];
  src.store(out);
  vindex.store(idx);
  rvv_store<vint64_rvv, int64_t>(
      m, rvv_bitcast<vint64_rvv>(vfloat64_rvv(mask)), 4);
  const auto* base_bytes = reinterpret_cast<const char*>(base_addr);
  for (int i = 0; i < 4; ++i) {
    if (m[i] < 0) {
      std::memcpy(&out[i], base_bytes + idx[i] * scale, sizeof(double));
    }
  }
  return Vectorized<double>::loadu(out);
}

template <int64_t scale = 1>
std::
    enable_if_t<scale == 1 || scale == 2 || scale == 4 || scale == 8, Vectorized<float>> inline mask_gather(
        const Vectorized<float>& src,
        const float* base_addr,
        const Vectorized<int32_t>& vindex,
        const Vectorized<float>& mask) {
  __at_align__ float out[8];
  __at_align__ int32_t idx[8];
  __at_align__ int32_t m[8];
  src.store(out);
  vindex.store(idx);
  rvv_store<vint32_rvv, int32_t>(
      m, rvv_bitcast<vint32_rvv>(vfloat32_rvv(mask)), 8);
  const auto* base_bytes = reinterpret_cast<const char*>(base_addr);
  for (int i = 0; i < 8; ++i) {
    if (m[i] < 0) {
      std::memcpy(
          &out[i],
          base_bytes + static_cast<int64_t>(idx[i]) * scale,
          sizeof(float));
    }
  }
  return Vectorized<float>::loadu(out);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ CONVERT ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

template <>
Vectorized<int64_t> inline convert_to_int_of_same_size<double>(
    const Vectorized<double>& src) {
  return rvv_cvt_rtz_f64_i64(vfloat64_rvv(src));
}

template <>
Vectorized<int32_t> inline convert_to_int_of_same_size<float>(
    const Vectorized<float>& src) {
  return rvv_cvt_rtz_f32_i32(vfloat32_rvv(src));
}

template <>
Vectorized<double> inline convert_to_fp_of_same_size<double>(
    const Vectorized<int64_t>& src) {
  return __builtin_convertvector(vint64_rvv(src), vfloat64_rvv);
}

template <>
Vectorized<float> inline convert_to_fp_of_same_size<float>(
    const Vectorized<int32_t>& src) {
  return __builtin_convertvector(vint32_rvv(src), vfloat32_rvv);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ INTERLEAVE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

template <>
std::pair<Vectorized<double>, Vectorized<double>> inline interleave2<double>(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  vfloat64_rvv va = a;
  vfloat64_rvv vb = b;
  return std::make_pair(
      Vectorized<double>(__builtin_shufflevector(va, vb, 0, 4, 1, 5)),
      Vectorized<double>(__builtin_shufflevector(va, vb, 2, 6, 3, 7)));
}

template <>
std::pair<Vectorized<int64_t>, Vectorized<int64_t>> inline interleave2<int64_t>(
    const Vectorized<int64_t>& a,
    const Vectorized<int64_t>& b) {
  vint64_rvv va = a;
  vint64_rvv vb = b;
  return std::make_pair(
      Vectorized<int64_t>(__builtin_shufflevector(va, vb, 0, 4, 1, 5)),
      Vectorized<int64_t>(__builtin_shufflevector(va, vb, 2, 6, 3, 7)));
}

template <>
std::pair<Vectorized<float>, Vectorized<float>> inline interleave2<float>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  vfloat32_rvv va = a;
  vfloat32_rvv vb = b;
  return std::make_pair(
      Vectorized<float>(
          __builtin_shufflevector(va, vb, 0, 8, 1, 9, 2, 10, 3, 11)),
      Vectorized<float>(
          __builtin_shufflevector(va, vb, 4, 12, 5, 13, 6, 14, 7, 15)));
}

template <>
std::pair<Vectorized<int32_t>, Vectorized<int32_t>> inline interleave2<int32_t>(
    const Vectorized<int32_t>& a,
    const Vectorized<int32_t>& b) {
  vint32_rvv va = a;
  vint32_rvv vb = b;
  return std::make_pair(
      Vectorized<int32_t>(
          __builtin_shufflevector(va, vb, 0, 8, 1, 9, 2, 10, 3, 11)),
      Vectorized<int32_t>(
          __builtin_shufflevector(va, vb, 4, 12, 5, 13, 6, 14, 7, 15)));
}

template <>
std::pair<Vectorized<int16_t>, Vectorized<int16_t>> inline interleave2<int16_t>(
    const Vectorized<int16_t>& a,
    const Vectorized<int16_t>& b) {
  vint16_rvv va = a;
  vint16_rvv vb = b;
  return std::make_pair(
      Vectorized<int16_t>(__builtin_shufflevector(
          va, vb, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23)),
      Vectorized<int16_t>(__builtin_shufflevector(
          va,
          vb,
          8,
          24,
          9,
          25,
          10,
          26,
          11,
          27,
          12,
          28,
          13,
          29,
          14,
          30,
          15,
          31)));
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ DEINTERLEAVE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

template <>
std::pair<Vectorized<double>, Vectorized<double>> inline deinterleave2<double>(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  vfloat64_rvv va = a;
  vfloat64_rvv vb = b;
  return std::make_pair(
      Vectorized<double>(__builtin_shufflevector(va, vb, 0, 2, 4, 6)),
      Vectorized<double>(__builtin_shufflevector(va, vb, 1, 3, 5, 7)));
}

template <>
std::pair<Vectorized<int64_t>, Vectorized<int64_t>> inline deinterleave2<
    int64_t>(const Vectorized<int64_t>& a, const Vectorized<int64_t>& b) {
  vint64_rvv va = a;
  vint64_rvv vb = b;
  return std::make_pair(
      Vectorized<int64_t>(__builtin_shufflevector(va, vb, 0, 2, 4, 6)),
      Vectorized<int64_t>(__builtin_shufflevector(va, vb, 1, 3, 5, 7)));
}

template <>
std::pair<Vectorized<float>, Vectorized<float>> inline deinterleave2<float>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  vfloat32_rvv va = a;
  vfloat32_rvv vb = b;
  return std::make_pair(
      Vectorized<float>(
          __builtin_shufflevector(va, vb, 0, 2, 4, 6, 8, 10, 12, 14)),
      Vectorized<float>(
          __builtin_shufflevector(va, vb, 1, 3, 5, 7, 9, 11, 13, 15)));
}

template <>
std::pair<Vectorized<int32_t>, Vectorized<int32_t>> inline deinterleave2<
    int32_t>(const Vectorized<int32_t>& a, const Vectorized<int32_t>& b) {
  vint32_rvv va = a;
  vint32_rvv vb = b;
  return std::make_pair(
      Vectorized<int32_t>(
          __builtin_shufflevector(va, vb, 0, 2, 4, 6, 8, 10, 12, 14)),
      Vectorized<int32_t>(
          __builtin_shufflevector(va, vb, 1, 3, 5, 7, 9, 11, 13, 15)));
}

template <>
std::pair<Vectorized<int16_t>, Vectorized<int16_t>> inline deinterleave2<
    int16_t>(const Vectorized<int16_t>& a, const Vectorized<int16_t>& b) {
  vint16_rvv va = a;
  vint16_rvv vb = b;
  return std::make_pair(
      Vectorized<int16_t>(__builtin_shufflevector(
          va, vb, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)),
      Vectorized<int16_t>(__builtin_shufflevector(
          va, vb, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)));
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ FLIP ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

template <>
inline Vectorized<double> flip(const Vectorized<double>& v) {
  vfloat64_rvv x = v;
  return __builtin_shufflevector(x, x, 3, 2, 1, 0);
}

template <>
inline Vectorized<int64_t> flip(const Vectorized<int64_t>& v) {
  vint64_rvv x = v;
  return __builtin_shufflevector(x, x, 3, 2, 1, 0);
}

template <>
inline Vectorized<float> flip(const Vectorized<float>& v) {
  vfloat32_rvv x = v;
  return __builtin_shufflevector(x, x, 7, 6, 5, 4, 3, 2, 1, 0);
}

template <>
inline Vectorized<int32_t> flip(const Vectorized<int32_t>& v) {
  vint32_rvv x = v;
  return __builtin_shufflevector(x, x, 7, 6, 5, 4, 3, 2, 1, 0);
}

template <>
inline Vectorized<int16_t> flip(const Vectorized<int16_t>& v) {
  vint16_rvv x = v;
  return __builtin_shufflevector(
      x, x, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
}

template <>
inline Vectorized<int8_t> flip(const Vectorized<int8_t>& v) {
  vint8_rvv x = v;
  return __builtin_shufflevector(
      x,
      x,
      31,
      30,
      29,
      28,
      27,
      26,
      25,
      24,
      23,
      22,
      21,
      20,
      19,
      18,
      17,
      16,
      15,
      14,
      13,
      12,
      11,
      10,
      9,
      8,
      7,
      6,
      5,
      4,
      3,
      2,
      1,
      0);
}

template <>
inline Vectorized<uint8_t> flip(const Vectorized<uint8_t>& v) {
  vuint8_rvv x = v;
  return __builtin_shufflevector(
      x,
      x,
      31,
      30,
      29,
      28,
      27,
      26,
      25,
      24,
      23,
      22,
      21,
      20,
      19,
      18,
      17,
      16,
      15,
      14,
      13,
      12,
      11,
      10,
      9,
      8,
      7,
      6,
      5,
      4,
      3,
      2,
      1,
      0);
}

inline Vectorized<bool> operator&&(
    const Vectorized<bool>& self,
    const Vectorized<bool>& other) {
  vuint8_rvv a = rvv_loadu<vuint8_rvv, uint8_t>(self.as_bytes(), 32);
  vuint8_rvv b = rvv_loadu<vuint8_rvv, uint8_t>(other.as_bytes(), 32);
  Vectorized<bool> ret;
  rvv_store<vuint8_rvv, uint8_t>(ret, a & b, 32);
  return ret;
}

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
