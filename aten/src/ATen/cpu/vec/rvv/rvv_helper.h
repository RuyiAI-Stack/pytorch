#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <c10/util/TypeCast.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

// 256-bit (32-byte) fixed-size vector types lowered by GCC/Clang directly to
// RVV vector registers across all VLEN >= 128 (LMUL=2 on VLEN=128, LMUL=1 on
// VLEN=256, LMUL=1/2 on VLEN>=512) without stack arrays.
using vfloat32_rvv = float __attribute__((vector_size(32)));
using vfloat64_rvv = double __attribute__((vector_size(32)));
using vint64_rvv = int64_t __attribute__((vector_size(32)));
using vuint64_rvv = uint64_t __attribute__((vector_size(32)));
using vint32_rvv = int32_t __attribute__((vector_size(32)));
using vuint32_rvv = uint32_t __attribute__((vector_size(32)));
using vint16_rvv = int16_t __attribute__((vector_size(32)));
using vuint16_rvv = uint16_t __attribute__((vector_size(32)));
using vint8_rvv = int8_t __attribute__((vector_size(32)));
using vuint8_rvv = uint8_t __attribute__((vector_size(32)));

// Sub-vector helper types for 128-bit / 64-bit widening and narrowing steps.
using vfloat32x4_rvv = float __attribute__((vector_size(16)));
using vint32x4_rvv = int32_t __attribute__((vector_size(16)));
using vuint32x4_rvv = uint32_t __attribute__((vector_size(16)));
using vint16x8_rvv = int16_t __attribute__((vector_size(16)));
using vuint16x8_rvv = uint16_t __attribute__((vector_size(16)));
using vint8x16_rvv = int8_t __attribute__((vector_size(16)));
using vuint8x16_rvv = uint8_t __attribute__((vector_size(16)));
using vint8x8_rvv = int8_t __attribute__((vector_size(8)));
using vuint8x8_rvv = uint8_t __attribute__((vector_size(8)));

template <typename Dst, typename Src>
constexpr __FORCE_INLINE Dst rvv_bitcast(Src x) {
  static_assert(sizeof(Dst) == 32 && sizeof(Src) == 32);
#if defined(__clang__)
  return (Dst)x;
#else
  return __builtin_bit_cast(Dst, x);
#endif
}

template <typename Dst, typename Src>
constexpr __FORCE_INLINE Dst rvv_bitcast16(Src x) {
  static_assert(sizeof(Dst) == 16 && sizeof(Src) == 16);
#if defined(__clang__)
  return (Dst)x;
#else
  return __builtin_bit_cast(Dst, x);
#endif
}

template <typename Vec, typename T>
__FORCE_INLINE Vec rvv_loadu(const void* ptr, int64_t count) {
  static_assert(sizeof(Vec) == 32);
  constexpr int64_t kLanes = 32 / sizeof(T);
  if (count >= kLanes) {
#if !defined(__clang__)
    // On GCC, aligned memcpy lowers to native-SEW vle{8,16,32,64}.v without
    // toggling vtype to e8 inside float32/float64 loops.
    if ((reinterpret_cast<uintptr_t>(ptr) % alignof(T)) == 0) {
      Vec v;
      std::memcpy(&v, __builtin_assume_aligned(ptr, alignof(T)), 32);
      return v;
    }
#endif
    // In RVV 1.0, unit-stride byte loads (vle8.v) have 1-byte alignment and
    // identical little-endian register layout across all SEW and VLEN >= 128,
    // avoiding Clang -mstrict-align lbu scalarization and unaligned traps.
    typedef vuint8_rvv VecByteAligned __attribute__((aligned(1)));
    static_assert(alignof(VecByteAligned) == 1);
    return rvv_bitcast<Vec>(*reinterpret_cast<const VecByteAligned*>(ptr));
  }
  if (count <= 0) {
    return Vec{};
  }
  const size_t nbytes = static_cast<size_t>(count) * sizeof(T);
  __at_align__ uint8_t tmp[32] = {};
  vuint8m2_t part =
      __riscv_vle8_v_u8m2(reinterpret_cast<const uint8_t*>(ptr), nbytes);
  __riscv_vse8_v_u8m2(tmp, part, nbytes);
  return *reinterpret_cast<const Vec*>(tmp);
}

template <typename Vec, typename T>
__FORCE_INLINE void rvv_store(void* ptr, Vec v, int64_t count) {
  static_assert(sizeof(Vec) == 32);
  constexpr int64_t kLanes = 32 / sizeof(T);
  if (count >= kLanes) {
#if !defined(__clang__)
    if ((reinterpret_cast<uintptr_t>(ptr) % alignof(T)) == 0) {
      std::memcpy(__builtin_assume_aligned(ptr, alignof(T)), &v, 32);
      return;
    }
#endif
    typedef vuint8_rvv VecByteAligned __attribute__((aligned(1)));
    static_assert(alignof(VecByteAligned) == 1);
    *reinterpret_cast<VecByteAligned*>(ptr) = rvv_bitcast<vuint8_rvv>(v);
    return;
  }
  if (count <= 0) {
    return;
  }
  const size_t nbytes = static_cast<size_t>(count) * sizeof(T);
  __at_align__ uint8_t tmp[32];
  *reinterpret_cast<Vec*>(tmp) = v;
  vuint8m2_t part = __riscv_vle8_v_u8m2(tmp, nbytes);
  __riscv_vse8_v_u8m2(reinterpret_cast<uint8_t*>(ptr), part, nbytes);
}

template <typename Vec, typename SignedVec>
__FORCE_INLINE Vec rvv_blendv(Vec a, Vec b, Vec mask) {
  return (rvv_bitcast<SignedVec>(mask) < 0) ? b : a;
}

template <int64_t mask>
__FORCE_INLINE vfloat32_rvv rvv_blend_f32(vfloat32_rvv a, vfloat32_rvv b) {
  constexpr vint32_rvv m = {
      (mask & (1LL << 0)) ? -1 : 0,
      (mask & (1LL << 1)) ? -1 : 0,
      (mask & (1LL << 2)) ? -1 : 0,
      (mask & (1LL << 3)) ? -1 : 0,
      (mask & (1LL << 4)) ? -1 : 0,
      (mask & (1LL << 5)) ? -1 : 0,
      (mask & (1LL << 6)) ? -1 : 0,
      (mask & (1LL << 7)) ? -1 : 0};
  return (m < 0) ? b : a;
}

template <int64_t mask>
__FORCE_INLINE vfloat64_rvv rvv_blend_f64(vfloat64_rvv a, vfloat64_rvv b) {
  constexpr vint64_rvv m = {
      (mask & (1LL << 0)) ? -1 : 0,
      (mask & (1LL << 1)) ? -1 : 0,
      (mask & (1LL << 2)) ? -1 : 0,
      (mask & (1LL << 3)) ? -1 : 0};
  return (m < 0) ? b : a;
}

template <uint64_t mask, typename Vec, typename SignedVec>
__FORCE_INLINE Vec rvv_blend_16(Vec a, Vec b) {
  constexpr SignedVec m = {
      (mask & (1ULL << 0)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 1)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 2)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 3)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 4)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 5)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 6)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 7)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 8)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 9)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 10)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 11)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 12)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 13)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 14)) ? int16_t(-1) : int16_t(0),
      (mask & (1ULL << 15)) ? int16_t(-1) : int16_t(0)};
  return (m < 0) ? b : a;
}

template <uint64_t mask, typename Vec, typename SignedVec>
__FORCE_INLINE Vec rvv_blend_8(Vec a, Vec b) {
  constexpr SignedVec m = {
      (mask & (1ULL << 0)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 1)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 2)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 3)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 4)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 5)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 6)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 7)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 8)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 9)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 10)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 11)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 12)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 13)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 14)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 15)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 16)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 17)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 18)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 19)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 20)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 21)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 22)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 23)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 24)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 25)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 26)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 27)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 28)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 29)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 30)) ? int8_t(-1) : int8_t(0),
      (mask & (1ULL << 31)) ? int8_t(-1) : int8_t(0)};
  return (m < 0) ? b : a;
}

__FORCE_INLINE vfloat32_rvv rvv_splat_f32(float v) {
  return vfloat32_rvv{v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vfloat64_rvv rvv_splat_f64(double v) {
  return vfloat64_rvv{v, v, v, v};
}

__FORCE_INLINE vint32_rvv rvv_splat_i32(int32_t v) {
  return vint32_rvv{v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vuint32_rvv rvv_splat_u32(uint32_t v) {
  return vuint32_rvv{v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vint64_rvv rvv_splat_i64(int64_t v) {
  return vint64_rvv{v, v, v, v};
}

__FORCE_INLINE vuint64_rvv rvv_splat_u64(uint64_t v) {
  return vuint64_rvv{v, v, v, v};
}

__FORCE_INLINE vint16_rvv rvv_splat_i16(int16_t v) {
  return vint16_rvv{v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vuint16_rvv rvv_splat_u16(uint16_t v) {
  return vuint16_rvv{v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vint8_rvv rvv_splat_i8(int8_t v) {
  return vint8_rvv{v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v,
                   v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vuint8_rvv rvv_splat_u8(uint8_t v) {
  return vuint8_rvv{v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v,
                    v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v};
}

__FORCE_INLINE vfloat32_rvv rvv_abs_f32(vfloat32_rvv x) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(x) & rvv_splat_u32(0x7fffffffU));
}

__FORCE_INLINE vfloat64_rvv rvv_abs_f64(vfloat64_rvv x) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(x) & rvv_splat_u64(0x7fffffffffffffffULL));
}

__FORCE_INLINE vfloat32_rvv
rvv_copysign_f32(vfloat32_rvv mag, vfloat32_rvv sgn) {
  const vuint32_rvv mmask = rvv_splat_u32(0x7fffffffU);
  const vuint32_rvv smask = rvv_splat_u32(0x80000000U);
  return rvv_bitcast<vfloat32_rvv>(
      (rvv_bitcast<vuint32_rvv>(mag) & mmask) |
      (rvv_bitcast<vuint32_rvv>(sgn) & smask));
}

__FORCE_INLINE vfloat64_rvv
rvv_copysign_f64(vfloat64_rvv mag, vfloat64_rvv sgn) {
  const vuint64_rvv mmask = rvv_splat_u64(0x7fffffffffffffffULL);
  const vuint64_rvv smask = rvv_splat_u64(0x8000000000000000ULL);
  return rvv_bitcast<vfloat64_rvv>(
      (rvv_bitcast<vuint64_rvv>(mag) & mmask) |
      (rvv_bitcast<vuint64_rvv>(sgn) & smask));
}

__FORCE_INLINE vfloat32_rvv rvv_sqrt_f32(vfloat32_rvv x) {
#if defined(__clang__)
  return __builtin_elementwise_sqrt(x);
#else
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vfloat32m2_t vx =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&x), vl);
  vfloat32_rvv r;
  __riscv_vse32_v_f32m2(
      reinterpret_cast<float*>(&r), __riscv_vfsqrt_v_f32m2(vx, vl), vl);
  return r;
#endif
}

__FORCE_INLINE vfloat64_rvv rvv_sqrt_f64(vfloat64_rvv x) {
#if defined(__clang__)
  return __builtin_elementwise_sqrt(x);
#else
  const size_t vl = __riscv_vsetvl_e64m2(4);
  vfloat64m2_t vx =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&x), vl);
  vfloat64_rvv r;
  __riscv_vse64_v_f64m2(
      reinterpret_cast<double*>(&r), __riscv_vfsqrt_v_f64m2(vx, vl), vl);
  return r;
#endif
}

#if defined(__clang__)
__FORCE_INLINE vfloat32_rvv
rvv_fma_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  return __builtin_elementwise_fma(a, b, c);
}
__FORCE_INLINE vfloat32_rvv
rvv_fms_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  return __builtin_elementwise_fma(a, b, -c);
}
__FORCE_INLINE vfloat32_rvv
rvv_fnma_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  return __builtin_elementwise_fma(-a, b, c);
}
__FORCE_INLINE vfloat32_rvv
rvv_fnms_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  return __builtin_elementwise_fma(-a, b, -c);
}
__FORCE_INLINE vfloat64_rvv
rvv_fma_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  return __builtin_elementwise_fma(a, b, c);
}
__FORCE_INLINE vfloat64_rvv
rvv_fms_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  return __builtin_elementwise_fma(a, b, -c);
}
__FORCE_INLINE vfloat64_rvv
rvv_fnma_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  return __builtin_elementwise_fma(-a, b, c);
}
__FORCE_INLINE vfloat64_rvv
rvv_fnms_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  return __builtin_elementwise_fma(-a, b, -c);
}
#else
// Emit RVV single-rounding FMA intrinsics directly on GCC (compatible with
// GCC 13/14/15 BLKmode vector_size(32) as well as GCC 16+, and guaranteeing
// fused single-rounding even when callers compile with -ffp-contract=off).
__FORCE_INLINE vfloat32_rvv
rvv_fma_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vfloat32m2_t va =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&a), vl);
  vfloat32m2_t vb =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&b), vl);
  vfloat32m2_t vc =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&c), vl);
  vfloat32_rvv r;
  __riscv_vse32_v_f32m2(
      reinterpret_cast<float*>(&r),
      __riscv_vfmacc_vv_f32m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat32_rvv
rvv_fms_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vfloat32m2_t va =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&a), vl);
  vfloat32m2_t vb =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&b), vl);
  vfloat32m2_t vc =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&c), vl);
  vfloat32_rvv r;
  __riscv_vse32_v_f32m2(
      reinterpret_cast<float*>(&r),
      __riscv_vfmsac_vv_f32m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat32_rvv
rvv_fnma_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vfloat32m2_t va =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&a), vl);
  vfloat32m2_t vb =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&b), vl);
  vfloat32m2_t vc =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&c), vl);
  vfloat32_rvv r;
  __riscv_vse32_v_f32m2(
      reinterpret_cast<float*>(&r),
      __riscv_vfnmsac_vv_f32m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat32_rvv
rvv_fnms_f32(vfloat32_rvv a, vfloat32_rvv b, vfloat32_rvv c) {
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vfloat32m2_t va =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&a), vl);
  vfloat32m2_t vb =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&b), vl);
  vfloat32m2_t vc =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&c), vl);
  vfloat32_rvv r;
  __riscv_vse32_v_f32m2(
      reinterpret_cast<float*>(&r),
      __riscv_vfnmacc_vv_f32m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat64_rvv
rvv_fma_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  const size_t vl = __riscv_vsetvl_e64m2(4);
  vfloat64m2_t va =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&a), vl);
  vfloat64m2_t vb =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&b), vl);
  vfloat64m2_t vc =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&c), vl);
  vfloat64_rvv r;
  __riscv_vse64_v_f64m2(
      reinterpret_cast<double*>(&r),
      __riscv_vfmacc_vv_f64m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat64_rvv
rvv_fms_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  const size_t vl = __riscv_vsetvl_e64m2(4);
  vfloat64m2_t va =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&a), vl);
  vfloat64m2_t vb =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&b), vl);
  vfloat64m2_t vc =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&c), vl);
  vfloat64_rvv r;
  __riscv_vse64_v_f64m2(
      reinterpret_cast<double*>(&r),
      __riscv_vfmsac_vv_f64m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat64_rvv
rvv_fnma_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  const size_t vl = __riscv_vsetvl_e64m2(4);
  vfloat64m2_t va =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&a), vl);
  vfloat64m2_t vb =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&b), vl);
  vfloat64m2_t vc =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&c), vl);
  vfloat64_rvv r;
  __riscv_vse64_v_f64m2(
      reinterpret_cast<double*>(&r),
      __riscv_vfnmsac_vv_f64m2(vc, va, vb, vl),
      vl);
  return r;
}
__FORCE_INLINE vfloat64_rvv
rvv_fnms_f64(vfloat64_rvv a, vfloat64_rvv b, vfloat64_rvv c) {
  const size_t vl = __riscv_vsetvl_e64m2(4);
  vfloat64m2_t va =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&a), vl);
  vfloat64m2_t vb =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&b), vl);
  vfloat64m2_t vc =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&c), vl);
  vfloat64_rvv r;
  __riscv_vse64_v_f64m2(
      reinterpret_cast<double*>(&r),
      __riscv_vfnmacc_vv_f64m2(vc, va, vb, vl),
      vl);
  return r;
}
#endif

// Branchless IEEE-754 rounding in default RNE mode without modifying frm CSR.
__FORCE_INLINE vfloat32_rvv rvv_round_f32(vfloat32_rvv x) {
  const vfloat32_rvv magic = rvv_splat_f32(0x1.0p23f);
  vfloat32_rvv ax = rvv_abs_f32(x);
  vfloat32_rvv r = rvv_copysign_f32((ax + magic) - magic, x);
  return (ax < magic) ? r : x;
}

__FORCE_INLINE vfloat32_rvv rvv_floor_f32(vfloat32_rvv x) {
  const vfloat32_rvv magic = rvv_splat_f32(0x1.0p23f);
  const vfloat32_rvv one = rvv_splat_f32(1.0f);
  vfloat32_rvv ax = rvv_abs_f32(x);
  vfloat32_rvv r = rvv_copysign_f32((ax + magic) - magic, x);
  vfloat32_rvv adj = rvv_copysign_f32((r > x) ? (r - one) : r, x);
  return (ax < magic) ? adj : x;
}

__FORCE_INLINE vfloat32_rvv rvv_ceil_f32(vfloat32_rvv x) {
  const vfloat32_rvv magic = rvv_splat_f32(0x1.0p23f);
  const vfloat32_rvv one = rvv_splat_f32(1.0f);
  vfloat32_rvv ax = rvv_abs_f32(x);
  vfloat32_rvv r = rvv_copysign_f32((ax + magic) - magic, x);
  vfloat32_rvv adj = rvv_copysign_f32((r < x) ? (r + one) : r, x);
  return (ax < magic) ? adj : x;
}

__FORCE_INLINE vfloat32_rvv rvv_trunc_f32(vfloat32_rvv x) {
  const vfloat32_rvv magic = rvv_splat_f32(0x1.0p23f);
  const vfloat32_rvv one = rvv_splat_f32(1.0f);
  vfloat32_rvv ax = rvv_abs_f32(x);
  vfloat32_rvv r = (ax + magic) - magic;
  vfloat32_rvv fl = (r > ax) ? (r - one) : r;
  return (ax < magic) ? rvv_copysign_f32(fl, x) : x;
}

__FORCE_INLINE vfloat64_rvv rvv_round_f64(vfloat64_rvv x) {
  const vfloat64_rvv magic = rvv_splat_f64(0x1.0p52);
  vfloat64_rvv ax = rvv_abs_f64(x);
  vfloat64_rvv r = rvv_copysign_f64((ax + magic) - magic, x);
  return (ax < magic) ? r : x;
}

__FORCE_INLINE vfloat64_rvv rvv_floor_f64(vfloat64_rvv x) {
  const vfloat64_rvv magic = rvv_splat_f64(0x1.0p52);
  const vfloat64_rvv one = rvv_splat_f64(1.0);
  vfloat64_rvv ax = rvv_abs_f64(x);
  vfloat64_rvv r = rvv_copysign_f64((ax + magic) - magic, x);
  vfloat64_rvv adj = rvv_copysign_f64((r > x) ? (r - one) : r, x);
  return (ax < magic) ? adj : x;
}

__FORCE_INLINE vfloat64_rvv rvv_ceil_f64(vfloat64_rvv x) {
  const vfloat64_rvv magic = rvv_splat_f64(0x1.0p52);
  const vfloat64_rvv one = rvv_splat_f64(1.0);
  vfloat64_rvv ax = rvv_abs_f64(x);
  vfloat64_rvv r = rvv_copysign_f64((ax + magic) - magic, x);
  vfloat64_rvv adj = rvv_copysign_f64((r < x) ? (r + one) : r, x);
  return (ax < magic) ? adj : x;
}

__FORCE_INLINE vfloat64_rvv rvv_trunc_f64(vfloat64_rvv x) {
  const vfloat64_rvv magic = rvv_splat_f64(0x1.0p52);
  const vfloat64_rvv one = rvv_splat_f64(1.0);
  vfloat64_rvv ax = rvv_abs_f64(x);
  vfloat64_rvv r = (ax + magic) - magic;
  vfloat64_rvv fl = (r > ax) ? (r - one) : r;
  return (ax < magic) ? rvv_copysign_f64(fl, x) : x;
}

// Extract bitmask (lane i -> bit i) from all-ones/all-zeros lane masks.
__FORCE_INLINE int rvv_movemask_32(vint32_rvv mask) {
  const vuint32_rvv bits = {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
  vuint32_rvv m = (mask < 0) ? bits : rvv_splat_u32(0);
  m |= __builtin_shufflevector(m, m, 4, 5, 6, 7, 0, 1, 2, 3);
  m |= __builtin_shufflevector(m, m, 2, 3, 0, 1, 6, 7, 4, 5);
  m |= __builtin_shufflevector(m, m, 1, 0, 3, 2, 5, 4, 7, 6);
  uint32_t res;
  std::memcpy(&res, &m, sizeof(res));
  return static_cast<int>(res);
}

__FORCE_INLINE int rvv_movemask_64(vint64_rvv mask) {
  const vuint64_rvv bits = {1ULL, 2ULL, 4ULL, 8ULL};
  vuint64_rvv m = (mask < 0) ? bits : rvv_splat_u64(0);
  m |= __builtin_shufflevector(m, m, 2, 3, 0, 1);
  m |= __builtin_shufflevector(m, m, 1, 0, 3, 2);
  uint64_t res;
  std::memcpy(&res, &m, sizeof(res));
  return static_cast<int>(res);
}

__FORCE_INLINE int rvv_movemask_16(vint16_rvv mask) {
  const vuint16_rvv bits = {
      1U << 0,
      1U << 1,
      1U << 2,
      1U << 3,
      1U << 4,
      1U << 5,
      1U << 6,
      1U << 7,
      1U << 8,
      1U << 9,
      1U << 10,
      1U << 11,
      1U << 12,
      1U << 13,
      1U << 14,
      1U << 15};
  vuint16_rvv m = (mask < 0) ? bits : rvv_splat_u16(0);
  m |= __builtin_shufflevector(
      m, m, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
  m |= __builtin_shufflevector(
      m, m, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
  m |= __builtin_shufflevector(
      m, m, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
  m |= __builtin_shufflevector(
      m, m, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
  uint16_t res;
  std::memcpy(&res, &m, sizeof(res));
  return static_cast<int>(res);
}

__FORCE_INLINE int rvv_movemask(vint32_rvv mask) {
  return rvv_movemask_32(mask);
}

__FORCE_INLINE int rvv_movemask(vint64_rvv mask) {
  return rvv_movemask_64(mask);
}

__FORCE_INLINE int rvv_movemask(vint16_rvv mask) {
  return rvv_movemask_16(mask);
}

__FORCE_INLINE int rvv_movemask(vint8_rvv mask) {
  __at_align__ int8_t tmp[32];
  rvv_store<vint8_rvv, int8_t>(tmp, mask, 32);
  uint32_t m = 0;
  for (int i = 0; i < 32; ++i) {
    if (tmp[i] < 0) {
      m |= (1U << i);
    }
  }
  return static_cast<int>(m);
}

// NaN-propagating IEEE-754 maximum / minimum helpers.
__FORCE_INLINE vfloat32_rvv rvv_max_nan_f32(vfloat32_rvv a, vfloat32_rvv b) {
  vint32_rvv unord = (a != a) | (b != b);
  vfloat32_rvv mx = (a > b) ? a : b;
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(mx) | rvv_bitcast<vuint32_rvv>(unord));
}

__FORCE_INLINE vfloat32_rvv rvv_min_nan_f32(vfloat32_rvv a, vfloat32_rvv b) {
  vint32_rvv unord = (a != a) | (b != b);
  vfloat32_rvv mn = (a < b) ? a : b;
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(mn) | rvv_bitcast<vuint32_rvv>(unord));
}

__FORCE_INLINE vfloat64_rvv rvv_max_nan_f64(vfloat64_rvv a, vfloat64_rvv b) {
  vint64_rvv unord = (a != a) | (b != b);
  vfloat64_rvv mx = (a > b) ? a : b;
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(mx) | rvv_bitcast<vuint64_rvv>(unord));
}

__FORCE_INLINE vfloat64_rvv rvv_min_nan_f64(vfloat64_rvv a, vfloat64_rvv b) {
  vint64_rvv unord = (a != a) | (b != b);
  vfloat64_rvv mn = (a < b) ? a : b;
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(mn) | rvv_bitcast<vuint64_rvv>(unord));
}

// Fast <= 2-ULP Cody-Waite exp(x) preserving subnormals, Inf, and NaN.
__FORCE_INLINE vfloat32_rvv rvv_exp_u20(vfloat32_rvv values) {
  const vfloat32_rvv c1 = rvv_splat_f32(0.999999701f);
  const vfloat32_rvv c2 = rvv_splat_f32(0.499991506f);
  const vfloat32_rvv c3 = rvv_splat_f32(0.166676521f);
  const vfloat32_rvv c4 = rvv_splat_f32(0.0418978221f);
  const vfloat32_rvv c5 = rvv_splat_f32(0.00828929059f);
  const vfloat32_rvv log2ef =
      rvv_bitcast<vfloat32_rvv>(rvv_splat_u32(0x3fb8aa3bU));
  const vfloat32_rvv half = rvv_splat_f32(0.5f);
  const vfloat32_rvv one = rvv_splat_f32(1.0f);
  const vfloat32_rvv ln2_hi =
      rvv_bitcast<vfloat32_rvv>(rvv_splat_u32(0x3f317218U));
  const vfloat32_rvv ln2_lo = rvv_splat_f32(-0x1.05c61p-29f);
  const vfloat32_rvv exp_min = rvv_splat_f32(-104.0f);
  const vfloat32_rvv ln_flt_max =
      rvv_bitcast<vfloat32_rvv>(rvv_splat_u32(0x42b17218U));
  const vuint32_rvv u127 = rvv_splat_u32(0x7fU);

  vint32_rvv zero_mask = values < exp_min;
  // Preserve NaN when clamping above ln(FLT_MAX): for NaN, values > ln_flt_max
  // is false, so values is selected and NaN propagates naturally.
  vfloat32_rvv clamped = (values > ln_flt_max) ? ln_flt_max : values;
  vfloat32_rvv src = rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(clamped) & ~rvv_bitcast<vuint32_rvv>(zero_mask));

  vfloat32_rvv fx = rvv_floor_f32(rvv_fma_f32(src, log2ef, half));
  vfloat32_rvv poly = rvv_fnma_f32(fx, ln2_hi, src);
  poly = rvv_fnma_f32(fx, ln2_lo, poly);

  vfloat32_rvv res = rvv_fma_f32(poly, c5, c4);
  res = rvv_fma_f32(poly, res, c3);
  res = rvv_fma_f32(poly, res, c2);
  res = rvv_fma_f32(poly, res, c1);
  res = rvv_fma_f32(poly, res, one);

  // Branchless two-factor scaling 2^n = 2^n1 * 2^n2 handles normal, subnormal
  // (-150 <= n <= -126), and boundary n == 128 exponents identically without
  // vrgather shuffles or scalar branches, while propagating NaN in res.
  vint32_rvv n = __builtin_convertvector(fx, vint32_rvv);
  vint32_rvv n1 = n >> 1;
  vint32_rvv n2 = n - n1;
  vfloat32_rvv p1 =
      rvv_bitcast<vfloat32_rvv>((rvv_bitcast<vuint32_rvv>(n1) + u127) << 23);
  vfloat32_rvv p2 =
      rvv_bitcast<vfloat32_rvv>((rvv_bitcast<vuint32_rvv>(n2) + u127) << 23);
  vfloat32_rvv scaled = (res * p1) * p2;
  // Overflowing finite inputs (> ln_flt_max) return +Inf while NaN stays NaN.
  vint32_rvv inf_mask = values > ln_flt_max;
  const vfloat32_rvv pos_inf =
      rvv_splat_f32(std::numeric_limits<float>::infinity());
  scaled = (inf_mask < 0) ? pos_inf : scaled;
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(scaled) & ~rvv_bitcast<vuint32_rvv>(zero_mask));
}

// Pure-register 16x uint16 <-> 2x (8x uint32) unpack/pack helpers without
// cross-size vector shuffles that spill to the stack on GCC.
__FORCE_INLINE void rvv_unpack_u16_to_u32x2(
    vuint16_rvv a,
    vuint32_rvv& lo,
    vuint32_rvv& hi) {
#if defined(__clang__)
  vuint16x8_rvv alo = __builtin_shufflevector(a, a, 0, 1, 2, 3, 4, 5, 6, 7);
  vuint16x8_rvv ahi =
      __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15);
  lo = __builtin_convertvector(alo, vuint32_rvv);
  hi = __builtin_convertvector(ahi, vuint32_rvv);
#else
  const uint16_t* p = reinterpret_cast<const uint16_t*>(&a);
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vuint16m1_t vlo = __riscv_vle16_v_u16m1(p, vl);
  vuint16m1_t vhi = __riscv_vle16_v_u16m1(p + 8, vl);
  __riscv_vse32_v_u32m2(
      reinterpret_cast<uint32_t*>(&lo), __riscv_vzext_vf2_u32m2(vlo, vl), vl);
  __riscv_vse32_v_u32m2(
      reinterpret_cast<uint32_t*>(&hi), __riscv_vzext_vf2_u32m2(vhi, vl), vl);
#endif
}

__FORCE_INLINE vuint16_rvv
rvv_pack_u32x2_to_u16(vuint32_rvv lo, vuint32_rvv hi) {
#if defined(__clang__)
  vuint16x8_rvv o0 = __builtin_convertvector(lo, vuint16x8_rvv);
  vuint16x8_rvv o1 = __builtin_convertvector(hi, vuint16x8_rvv);
  return __builtin_shufflevector(
      o0, o1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
  vuint16_rvv res;
  uint16_t* dst = reinterpret_cast<uint16_t*>(&res);
  const size_t vl = __riscv_vsetvl_e16m1(8);
  vuint32m2_t vlo =
      __riscv_vle32_v_u32m2(reinterpret_cast<const uint32_t*>(&lo), vl);
  vuint32m2_t vhi =
      __riscv_vle32_v_u32m2(reinterpret_cast<const uint32_t*>(&hi), vl);
  __riscv_vse16_v_u16m1(dst, __riscv_vncvt_x_x_w_u16m1(vlo, vl), vl);
  __riscv_vse16_v_u16m1(dst + 8, __riscv_vncvt_x_x_w_u16m1(vhi, vl), vl);
  return res;
#endif
}

// Vectorized BFloat16 <-> FP32 conversions (8 or 16 lanes).
__FORCE_INLINE vfloat32_rvv rvv_cvtbf16_fp32_8(vuint16x8_rvv a) {
  vuint32_rvv u32 = __builtin_convertvector(a, vuint32_rvv) << 16;
  return rvv_bitcast<vfloat32_rvv>(u32);
}

__FORCE_INLINE void rvv_cvtbf16_fp32_16(
    vuint16_rvv a,
    vfloat32_rvv& o1,
    vfloat32_rvv& o2) {
  vuint32_rvv u1, u2;
  rvv_unpack_u16_to_u32x2(a, u1, u2);
  o1 = rvv_bitcast<vfloat32_rvv>(u1 << 16);
  o2 = rvv_bitcast<vfloat32_rvv>(u2 << 16);
}

__FORCE_INLINE vuint32_rvv rvv_cvtfp32_to_bf16_u32(vfloat32_rvv src) {
  vuint32_rvv u = rvv_bitcast<vuint32_rvv>(src);
  vint32_rvv is_nan = src != src;
  vuint32_rvv lsb = (u >> 16) & rvv_splat_u32(1U);
  vuint32_rvv rounded = (u + rvv_splat_u32(0x7fffU) + lsb) >> 16;
  return (is_nan < 0) ? rvv_splat_u32(0x7fc0U) : rounded;
}

__FORCE_INLINE vuint16x8_rvv rvv_cvtfp32_bf16_8(vfloat32_rvv src) {
  return __builtin_convertvector(rvv_cvtfp32_to_bf16_u32(src), vuint16x8_rvv);
}

__FORCE_INLINE vuint16_rvv rvv_cvtfp32_bf16_16(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_pack_u32x2_to_u16(
      rvv_cvtfp32_to_bf16_u32(a), rvv_cvtfp32_to_bf16_u32(b));
}

// Vectorized IEEE-754 Half (FP16) <-> FP32 conversions (bit-exact with c10,
// works on base -march=rv64gcv without requiring Zvfh).
__FORCE_INLINE vfloat32_rvv rvv_cvtfp16_u32_to_fp32(vuint32_rvv u16_in_u32) {
  vuint32_rvv w = u16_in_u32 << 16;
  vuint32_rvv sign = w & rvv_splat_u32(0x80000000U);
  vuint32_rvv two_w = w + w;

  vfloat32_rvv norm =
      rvv_bitcast<vfloat32_rvv>((two_w >> 4) + rvv_splat_u32(0xE0U << 23)) *
      rvv_splat_f32(0x1.0p-112f);
  vfloat32_rvv denorm =
      rvv_bitcast<vfloat32_rvv>((two_w >> 17) | rvv_splat_u32(126U << 23)) -
      rvv_splat_f32(0.5f);

  vuint32_rvv mag = (two_w < rvv_splat_u32(1U << 27))
      ? rvv_bitcast<vuint32_rvv>(denorm)
      : rvv_bitcast<vuint32_rvv>(norm);
  return rvv_bitcast<vfloat32_rvv>(sign | mag);
}

__FORCE_INLINE vfloat32_rvv rvv_cvtfp16_fp32_8(vuint16x8_rvv a) {
  return rvv_cvtfp16_u32_to_fp32(__builtin_convertvector(a, vuint32_rvv));
}

__FORCE_INLINE void rvv_cvtfp16_fp32_16(
    vuint16_rvv a,
    vfloat32_rvv& o1,
    vfloat32_rvv& o2) {
  vuint32_rvv u1, u2;
  rvv_unpack_u16_to_u32x2(a, u1, u2);
  o1 = rvv_cvtfp16_u32_to_fp32(u1);
  o2 = rvv_cvtfp16_u32_to_fp32(u2);
}

__FORCE_INLINE vuint32_rvv rvv_cvtfp32_to_fp16_u32(vfloat32_rvv f) {
  vfloat32_rvv fab = rvv_abs_f32(f);
  vfloat32_rvv scaled = fab * rvv_splat_f32(0x1.0p+112f);
  vfloat32_rvv base = scaled * rvv_splat_f32(0x1.0p-110f);

  vuint32_rvv w = rvv_bitcast<vuint32_rvv>(f);
  vuint32_rvv shl1_w = w + w;
  vuint32_rvv sign = w & rvv_splat_u32(0x80000000U);
  vuint32_rvv bias = shl1_w & rvv_splat_u32(0xFF000000U);
  const vuint32_rvv min_bias = rvv_splat_u32(0x71000000U);
  bias = (bias < min_bias) ? min_bias : bias;

  base = rvv_bitcast<vfloat32_rvv>((bias >> 1) + rvv_splat_u32(0x07800000U)) +
      base;
  vuint32_rvv bits = rvv_bitcast<vuint32_rvv>(base);
  vuint32_rvv exp_bits = (bits >> 13) & rvv_splat_u32(0x00007C00U);
  vuint32_rvv mant_bits = bits & rvv_splat_u32(0x00000FFFU);
  vuint32_rvv nonsign = exp_bits + mant_bits;
  vuint32_rvv body =
      (shl1_w > rvv_splat_u32(0xFF000000U)) ? rvv_splat_u32(0x7E00U) : nonsign;
  return (sign >> 16) | body;
}

__FORCE_INLINE vuint16x8_rvv rvv_cvtfp32_fp16_8(vfloat32_rvv f) {
  return __builtin_convertvector(rvv_cvtfp32_to_fp16_u32(f), vuint16x8_rvv);
}

__FORCE_INLINE vuint16_rvv rvv_cvtfp32_fp16_16(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_pack_u32x2_to_u16(
      rvv_cvtfp32_to_fp16_u32(a), rvv_cvtfp32_to_fp16_u32(b));
}

__FORCE_INLINE vuint16_rvv
rvv_merge_compare_result(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_pack_u32x2_to_u16(
      rvv_bitcast<vuint32_rvv>(a) >> 16, rvv_bitcast<vuint32_rvv>(b) >> 16);
}

// Pure-register vector-length-agnostic FP64 -> FP16 / BF16 conversions using
// RVV hardware round-to-odd (vfncvt.rod.f.f.w) so narrowing rounds only once
// without stack bounce or fixed-8-lane shuffles across all VLEN >= 128.
__FORCE_INLINE vuint16m1_t rvv_cvtfp32m2_to_fp16m1(vfloat32m2_t f, size_t vl) {
  vfloat32m2_t fab = __riscv_vfabs_v_f32m2(f, vl);
  vfloat32m2_t scaled = __riscv_vfmul_vf_f32m2(fab, 0x1.0p+112f, vl);
  vfloat32m2_t base = __riscv_vfmul_vf_f32m2(scaled, 0x1.0p-110f, vl);

  vuint32m2_t w = __riscv_vreinterpret_v_f32m2_u32m2(f);
  vuint32m2_t shl1_w = __riscv_vadd_vv_u32m2(w, w, vl);
  vuint32m2_t sign = __riscv_vand_vx_u32m2(w, 0x80000000U, vl);
  vuint32m2_t bias = __riscv_vand_vx_u32m2(shl1_w, 0xFF000000U, vl);
  bias = __riscv_vmaxu_vx_u32m2(bias, 0x71000000U, vl);

  vuint32m2_t bias_adj = __riscv_vadd_vx_u32m2(
      __riscv_vsrl_vx_u32m2(bias, 1, vl), 0x07800000U, vl);
  base = __riscv_vfadd_vv_f32m2(
      __riscv_vreinterpret_v_u32m2_f32m2(bias_adj), base, vl);

  vuint32m2_t bits = __riscv_vreinterpret_v_f32m2_u32m2(base);
  vuint32m2_t exp_bits = __riscv_vand_vx_u32m2(
      __riscv_vsrl_vx_u32m2(bits, 13, vl), 0x00007C00U, vl);
  vuint32m2_t mant_bits = __riscv_vand_vx_u32m2(bits, 0x00000FFFU, vl);
  vuint32m2_t nonsign = __riscv_vadd_vv_u32m2(exp_bits, mant_bits, vl);
  vbool16_t is_nan = __riscv_vmsgtu_vx_u32m2_b16(shl1_w, 0xFF000000U, vl);
  vuint32m2_t body = __riscv_vmerge_vxm_u32m2(nonsign, 0x7E00U, is_nan, vl);
  vuint32m2_t res32 =
      __riscv_vor_vv_u32m2(__riscv_vsrl_vx_u32m2(sign, 16, vl), body, vl);
  return __riscv_vncvt_x_x_w_u16m1(res32, vl);
}

__FORCE_INLINE vuint16m1_t rvv_cvtfp32m2_to_bf16m1(vfloat32m2_t f, size_t vl) {
  vuint32m2_t u = __riscv_vreinterpret_v_f32m2_u32m2(f);
  vbool16_t is_nan = __riscv_vmfne_vv_f32m2_b16(f, f, vl);
  vuint32m2_t lsb =
      __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(u, 16, vl), 1U, vl);
  vuint32m2_t rounded = __riscv_vsrl_vx_u32m2(
      __riscv_vadd_vv_u32m2(__riscv_vadd_vx_u32m2(u, 0x7fffU, vl), lsb, vl),
      16,
      vl);
  vuint32m2_t out32 = __riscv_vmerge_vxm_u32m2(rounded, 0x7fc0U, is_nan, vl);
  return __riscv_vncvt_x_x_w_u16m1(out32, vl);
}

inline void rvv_convert_f64_to_fp16(const double* src, Half* dst, int64_t n) {
  auto* dst_u16 = reinterpret_cast<uint16_t*>(dst);
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(src) % alignof(double)) == 0) &&
      ((reinterpret_cast<uintptr_t>(dst_u16) % alignof(uint16_t)) == 0);
  int64_t i = 0;
  if (aligned) {
    while (i < n) {
      size_t vl = __riscv_vsetvl_e64m4(static_cast<size_t>(n - i));
      vfloat64m4_t d = __riscv_vle64_v_f64m4(src + i, vl);
      vfloat32m2_t f = __riscv_vfncvt_rod_f_f_w_f32m2(d, vl);
      __riscv_vse16_v_u16m1(dst_u16 + i, rvv_cvtfp32m2_to_fp16m1(f, vl), vl);
      i += static_cast<int64_t>(vl);
    }
  } else {
    while (i < n) {
      size_t vl = __riscv_vsetvl_e64m4(static_cast<size_t>(n - i));
      vuint8m4_t raw = __riscv_vle8_v_u8m4(
          reinterpret_cast<const uint8_t*>(src + i), vl * sizeof(double));
      vfloat32m2_t f = __riscv_vfncvt_rod_f_f_w_f32m2(
          __riscv_vreinterpret_v_u64m4_f64m4(
              __riscv_vreinterpret_v_u8m4_u64m4(raw)),
          vl);
      vuint16m1_t out16 = rvv_cvtfp32m2_to_fp16m1(f, vl);
      __riscv_vse8_v_u8m1(
          reinterpret_cast<uint8_t*>(dst_u16 + i),
          __riscv_vreinterpret_v_u16m1_u8m1(out16),
          vl * sizeof(uint16_t));
      i += static_cast<int64_t>(vl);
    }
  }
}

inline void rvv_convert_f64_to_bf16(
    const double* src,
    BFloat16* dst,
    int64_t n) {
  auto* dst_u16 = reinterpret_cast<uint16_t*>(dst);
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(src) % alignof(double)) == 0) &&
      ((reinterpret_cast<uintptr_t>(dst_u16) % alignof(uint16_t)) == 0);
  int64_t i = 0;
  if (aligned) {
    while (i < n) {
      size_t vl = __riscv_vsetvl_e64m4(static_cast<size_t>(n - i));
      vfloat64m4_t d = __riscv_vle64_v_f64m4(src + i, vl);
      vfloat32m2_t f = __riscv_vfncvt_rod_f_f_w_f32m2(d, vl);
      __riscv_vse16_v_u16m1(dst_u16 + i, rvv_cvtfp32m2_to_bf16m1(f, vl), vl);
      i += static_cast<int64_t>(vl);
    }
  } else {
    while (i < n) {
      size_t vl = __riscv_vsetvl_e64m4(static_cast<size_t>(n - i));
      vuint8m4_t raw = __riscv_vle8_v_u8m4(
          reinterpret_cast<const uint8_t*>(src + i), vl * sizeof(double));
      vfloat32m2_t f = __riscv_vfncvt_rod_f_f_w_f32m2(
          __riscv_vreinterpret_v_u64m4_f64m4(
              __riscv_vreinterpret_v_u8m4_u64m4(raw)),
          vl);
      vuint16m1_t out16 = rvv_cvtfp32m2_to_bf16m1(f, vl);
      __riscv_vse8_v_u8m1(
          reinterpret_cast<uint8_t*>(dst_u16 + i),
          __riscv_vreinterpret_v_u16m1_u8m1(out16),
          vl * sizeof(uint16_t));
      i += static_cast<int64_t>(vl);
    }
  }
}

// UB-free float32 -> int32_t and float64 -> int64_t truncating vector casts
// matching RISC-V vfcvt.rtz.x.f.v semantics (INT_MIN for < -2^(N-1), INT_MAX
// for >= +2^(N-1) or NaN) without LLVM fptosi poison on NaN/Inf/out-of-range.
__FORCE_INLINE vint32_rvv rvv_cvt_rtz_f32_i32(vfloat32_rvv x) {
#if !defined(__clang__)
  const size_t vl = __riscv_vsetvl_e32m2(8);
  vfloat32m2_t vx =
      __riscv_vle32_v_f32m2(reinterpret_cast<const float*>(&x), vl);
  vint32_rvv r;
  __riscv_vse32_v_i32m2(
      reinterpret_cast<int32_t*>(&r),
      __riscv_vfcvt_rtz_x_f_v_i32m2(vx, vl),
      vl);
  return r;
#else
  constexpr float kMinI32 = -2147483648.0f; // -2^31 (exact in float32)
  constexpr float kUpperI32 = 2147483648.0f; // +2^31 (exact in float32)
  const vint32_rvv is_nan = (x != x);
  const vint32_rvv hi_sat = (x >= rvv_splat_f32(kUpperI32)) | is_nan;
  const vint32_rvv lo_sat = (x < rvv_splat_f32(kMinI32));
  const vfloat32_rvv safe = ((hi_sat | lo_sat) < 0) ? rvv_splat_f32(0.0f) : x;
  vint32_rvv cvt = __builtin_convertvector(safe, vint32_rvv);
  cvt = (lo_sat < 0) ? rvv_splat_i32(std::numeric_limits<int32_t>::min()) : cvt;
  cvt = (hi_sat < 0) ? rvv_splat_i32(std::numeric_limits<int32_t>::max()) : cvt;
  return cvt;
#endif
}

__FORCE_INLINE vint64_rvv rvv_cvt_rtz_f64_i64(vfloat64_rvv x) {
#if !defined(__clang__)
  const size_t vl = __riscv_vsetvl_e64m2(4);
  vfloat64m2_t vx =
      __riscv_vle64_v_f64m2(reinterpret_cast<const double*>(&x), vl);
  vint64_rvv r;
  __riscv_vse64_v_i64m2(
      reinterpret_cast<int64_t*>(&r),
      __riscv_vfcvt_rtz_x_f_v_i64m2(vx, vl),
      vl);
  return r;
#else
  constexpr double kMinI64 = -9223372036854775808.0; // -2^63 (exact in float64)
  constexpr double kUpperI64 =
      9223372036854775808.0; // +2^63 (exact in float64)
  const vint64_rvv is_nan = (x != x);
  const vint64_rvv hi_sat = (x >= rvv_splat_f64(kUpperI64)) | is_nan;
  const vint64_rvv lo_sat = (x < rvv_splat_f64(kMinI64));
  const vfloat64_rvv safe = ((hi_sat | lo_sat) < 0) ? rvv_splat_f64(0.0) : x;
  vint64_rvv cvt = __builtin_convertvector(safe, vint64_rvv);
  cvt = (lo_sat < 0) ? rvv_splat_i64(std::numeric_limits<int64_t>::min()) : cvt;
  cvt = (hi_sat < 0) ? rvv_splat_i64(std::numeric_limits<int64_t>::max()) : cvt;
  return cvt;
#endif
}

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
