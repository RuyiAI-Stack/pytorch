#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>
#include <ATen/cpu/vec/rvv/vec_convert_rvv.h>
#include <ATen/cpu/vec/vec_mask.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <int N>
struct VecMaskCast<float, N, int, N> {
  static inline VecMask<float, N> apply(const VecMask<int, N>& vec_mask) {
    VectorizedN<float, N> result;
    for (int i = 0; i < N; ++i) {
      result[i] = rvv_bitcast<vfloat32_rvv>(vint32_rvv(vec_mask[i]));
    }
    return result;
  }
};

template <int N>
struct VecMaskCast<int, N, float, N> {
  static inline VecMask<int, N> apply(const VecMask<float, N>& vec_mask) {
    VectorizedN<int, N> result;
    for (int i = 0; i < N; ++i) {
      result[i] = rvv_bitcast<vint32_rvv>(vfloat32_rvv(vec_mask[i]));
    }
    return result;
  }
};

template <int N>
struct VecMaskCast<int64_t, N, double, N> {
  static inline VecMask<int64_t, N> apply(const VecMask<double, N>& vec_mask) {
    VectorizedN<int64_t, N> result;
    for (int i = 0; i < N; ++i) {
      result[i] = rvv_bitcast<vint64_rvv>(vfloat64_rvv(vec_mask[i]));
    }
    return result;
  }
};

template <int N>
struct VecMaskCast<double, N, int64_t, N> {
  static inline VecMask<double, N> apply(const VecMask<int64_t, N>& vec_mask) {
    VectorizedN<double, N> result;
    for (int i = 0; i < N; ++i) {
      result[i] = rvv_bitcast<vfloat64_rvv>(vint64_rvv(vec_mask[i]));
    }
    return result;
  }
};

template <int dst_n, typename mask_t, int mask_n>
struct VecMaskCast<
    int64_t,
    dst_n,
    mask_t,
    mask_n,
    typename std::enable_if_t<
        (dst_n == 2 * mask_n) &&
            (std::is_same_v<mask_t, float> || std::is_same_v<mask_t, int>),
        void>> {
  static inline VecMask<int64_t, dst_n> apply(
      const VecMask<mask_t, mask_n>& vec_mask) {
    VectorizedN<int64_t, dst_n> result;
    auto int_mask = vec_mask.template cast<int, mask_n>();
    for (int i = 0; i < mask_n; ++i) {
      auto int64_vec =
          convert<int64_t, 2, int, 1>(VectorizedN<int, 1>(int_mask[i]));
      result[2 * i] = int64_vec[0];
      result[2 * i + 1] = int64_vec[1];
    }
    return VecMask<int64_t, dst_n>(result);
  }
};

template <typename dst_t, int dst_n, int mask_n>
struct VecMaskCast<
    dst_t,
    dst_n,
    int64_t,
    mask_n,
    typename std::enable_if_t<
        (mask_n == 2 * dst_n) &&
            (std::is_same_v<dst_t, float> || std::is_same_v<dst_t, int>),
        void>> {
  static inline VecMask<dst_t, dst_n> apply(
      const VecMask<int64_t, mask_n>& vec_mask) {
    VectorizedN<int, dst_n> result;
    VectorizedN<int64_t, 2> int64_vec;
    for (int i = 0; i < dst_n; ++i) {
      int64_vec[0] = vec_mask[2 * i];
      int64_vec[1] = vec_mask[2 * i + 1];
      result[i] = convert<int, 1, int64_t, 2>(int64_vec);
    }
    return VecMask<int, dst_n>(result).template cast<dst_t, dst_n>();
  }
};

template <>
struct VecMaskCast<double, 2, float, 1> {
  static inline VecMask<double, 2> apply(const VecMask<float, 1>& vec_mask) {
    auto int64_mask = VecMaskCast<int64_t, 2, float, 1>::apply(vec_mask);
    return VecMaskCast<double, 2, int64_t, 2>::apply(int64_mask);
  }
};

template <>
struct VecMaskCast<float, 1, double, 2> {
  static inline VecMask<float, 1> apply(const VecMask<double, 2>& vec_mask) {
    auto int64_mask = VecMaskCast<int64_t, 2, double, 2>::apply(vec_mask);
    return VecMaskCast<float, 1, int64_t, 2>::apply(int64_mask);
  }
};

// Explicit VecMaskCheck specializations for 16-bit, 32-bit, and 64-bit mask
// types (avoiding NaN equality pitfalls on float/double bitcast(-1) masks).
#define ATEN_RVV_DEFINE_VEC_MASK_CHECK(                                        \
    T, VecT, IntVecT, SplatZeroFn, MovemaskFn, kLanes, kFullMask)              \
  template <int N>                                                             \
  struct VecMaskCheck<T, N> {                                                  \
    static inline bool all_zero(const VectorizedN<T, N>& vec_mask) {           \
      for (int i = 0; i < N; ++i) {                                            \
        IntVecT iv = rvv_bitcast<IntVecT>(VecT(vec_mask[i]));                  \
        if (MovemaskFn(iv != SplatZeroFn(0)) != 0) {                           \
          return false;                                                        \
        }                                                                      \
      }                                                                        \
      return true;                                                             \
    }                                                                          \
    static inline bool is_masked(const VectorizedN<T, N>& vec_mask, int idx) { \
      if (idx < 0) {                                                           \
        return false;                                                          \
      }                                                                        \
      int vec_idx = idx / kLanes;                                              \
      int lane_idx = idx % kLanes;                                             \
      if (vec_idx >= N) {                                                      \
        return false;                                                          \
      }                                                                        \
      IntVecT iv = rvv_bitcast<IntVecT>(VecT(vec_mask[vec_idx]));              \
      return (MovemaskFn(iv != SplatZeroFn(0)) & (1 << lane_idx)) != 0;        \
    }                                                                          \
    static inline bool all_masked(const VectorizedN<T, N>& vec_mask) {         \
      for (int i = 0; i < N; ++i) {                                            \
        IntVecT iv = rvv_bitcast<IntVecT>(VecT(vec_mask[i]));                  \
        if (MovemaskFn(iv != SplatZeroFn(0)) != kFullMask) {                   \
          return false;                                                        \
        }                                                                      \
      }                                                                        \
      return true;                                                             \
    }                                                                          \
  };

ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    float,
    vfloat32_rvv,
    vint32_rvv,
    rvv_splat_i32,
    rvv_movemask_32,
    8,
    0xff)
ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    int32_t,
    vint32_rvv,
    vint32_rvv,
    rvv_splat_i32,
    rvv_movemask_32,
    8,
    0xff)
ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    double,
    vfloat64_rvv,
    vint64_rvv,
    rvv_splat_i64,
    rvv_movemask_64,
    4,
    0x0f)
ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    int64_t,
    vint64_rvv,
    vint64_rvv,
    rvv_splat_i64,
    rvv_movemask_64,
    4,
    0x0f)
ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    int16_t,
    vint16_rvv,
    vint16_rvv,
    rvv_splat_i16,
    rvv_movemask_16,
    16,
    0xffff)
ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    BFloat16,
    vuint16_rvv,
    vint16_rvv,
    rvv_splat_i16,
    rvv_movemask_16,
    16,
    0xffff)
ATEN_RVV_DEFINE_VEC_MASK_CHECK(
    Half,
    vuint16_rvv,
    vint16_rvv,
    rvv_splat_i16,
    rvv_movemask_16,
    16,
    0xffff)

#undef ATEN_RVV_DEFINE_VEC_MASK_CHECK

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
