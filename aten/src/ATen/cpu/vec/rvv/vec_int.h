#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

struct Vectorizedi {};

namespace rvv_detail {

template <int64_t mask>
__FORCE_INLINE vint64_rvv rvv_blend_i64(vint64_rvv a, vint64_rvv b) {
  constexpr vint64_rvv m = {
      (mask & (1LL << 0)) ? -1 : 0,
      (mask & (1LL << 1)) ? -1 : 0,
      (mask & (1LL << 2)) ? -1 : 0,
      (mask & (1LL << 3)) ? -1 : 0};
  return (m < 0) ? b : a;
}

template <int64_t mask>
__FORCE_INLINE vint32_rvv rvv_blend_i32(vint32_rvv a, vint32_rvv b) {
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

// Pure-register UB-free integer vector division matching RISC-V vdiv.vv /
// vdivu.vv semantics (x / 0 -> all-ones, signed INT_MIN / -1 -> INT_MIN)
// without LLVM sdiv/udiv poison or stack spills.
template <typename T, typename Vec, typename SignedVec>
__FORCE_INLINE Vec rvv_safe_int_div(Vec a, Vec b) {
  const Vec zero{};
  const Vec one = zero + static_cast<T>(1);
  const SignedVec is_zero = (b == zero);
  if constexpr (std::is_signed_v<T>) {
    const Vec min_v = zero + std::numeric_limits<T>::min();
    const Vec neg1_v = zero + static_cast<T>(-1);
    const SignedVec is_ovf = (a == min_v) & (b == neg1_v);
    const Vec safe_b = ((is_zero | is_ovf) < 0) ? one : b;
    return (a / safe_b) | is_zero;
  } else {
    const Vec safe_b = (is_zero < 0) ? one : b;
    return (a / safe_b) | rvv_bitcast<Vec>(is_zero);
  }
}

} // namespace rvv_detail

#define ATEN_RVV_DEFINE_VEC_INT(                                            \
    T, VecT, SignedVecT, UnsignedVecT, SplatFn, kLanes)                     \
  template <>                                                               \
  struct is_vec_specialized_for<T> : std::bool_constant<true> {};           \
                                                                            \
  template <>                                                               \
  class Vectorized<T> : public Vectorizedi {                                \
   private:                                                                 \
    VecT values;                                                            \
                                                                            \
   public:                                                                  \
    using value_type = T;                                                   \
    using size_type = int;                                                  \
    using internal_vec_type = VecT;                                         \
    static constexpr size_type size() {                                     \
      return kLanes;                                                        \
    }                                                                       \
    Vectorized() : values(SplatFn(0)) {}                                    \
    Vectorized(VecT v) : values(v) {}                                       \
    Vectorized(T val) : values(SplatFn(val)) {}                             \
    template <                                                              \
        typename... Args,                                                   \
        typename = std::enable_if_t<(sizeof...(Args) == kLanes)>>           \
    Vectorized(Args... vals) : values{static_cast<T>(vals)...} {}           \
    Vectorized(const T (&arr)[kLanes]) {                                    \
      values = rvv_loadu<VecT, T>(arr, kLanes);                             \
    }                                                                       \
    operator VecT() const {                                                 \
      return values;                                                        \
    }                                                                       \
    template <uint64_t mask>                                                \
    static Vectorized<T> blend(                                             \
        const Vectorized<T>& a,                                             \
        const Vectorized<T>& b) {                                           \
      if constexpr (kLanes == 4) {                                          \
        return rvv_detail::rvv_blend_i64<static_cast<int64_t>(mask)>(       \
            a.values, b.values);                                            \
      } else if constexpr (kLanes == 8) {                                   \
        return rvv_detail::rvv_blend_i32<static_cast<int64_t>(mask)>(       \
            a.values, b.values);                                            \
      } else if constexpr (kLanes == 16) {                                  \
        return rvv_blend_16<mask, VecT, SignedVecT>(a.values, b.values);    \
      } else {                                                              \
        return rvv_blend_8<mask, VecT, SignedVecT>(a.values, b.values);     \
      }                                                                     \
    }                                                                       \
    static Vectorized<T> blendv(                                            \
        const Vectorized<T>& a,                                             \
        const Vectorized<T>& b,                                             \
        const Vectorized<T>& mask) {                                        \
      return rvv_blendv<VecT, SignedVecT>(a.values, b.values, mask.values); \
    }                                                                       \
    template <typename step_t>                                              \
    static Vectorized<T> arange(                                            \
        T base = 0,                                                         \
        step_t step = static_cast<step_t>(1)) {                             \
      __at_align__ T buf[kLanes];                                           \
      for (int i = 0; i < kLanes; ++i) {                                    \
        buf[i] = static_cast<T>(base + i * step);                           \
      }                                                                     \
      return rvv_loadu<VecT, T>(buf, kLanes);                               \
    }                                                                       \
    static Vectorized<T> set(                                               \
        const Vectorized<T>& a,                                             \
        const Vectorized<T>& b,                                             \
        int64_t count = size()) {                                           \
      if (count <= 0) {                                                     \
        return a;                                                           \
      }                                                                     \
      if (count >= kLanes) {                                                \
        return b;                                                           \
      }                                                                     \
      __at_align__ T buf_a[kLanes];                                         \
      __at_align__ T buf_b[kLanes];                                         \
      a.store(buf_a);                                                       \
      b.store(buf_b);                                                       \
      for (int64_t i = 0; i < count; ++i) {                                 \
        buf_a[i] = buf_b[i];                                                \
      }                                                                     \
      return loadu(buf_a);                                                  \
    }                                                                       \
    static Vectorized<T> loadu(const void* ptr, int64_t count = size()) {   \
      return rvv_loadu<VecT, T>(ptr, count);                                \
    }                                                                       \
    void store(void* ptr, int64_t count = size()) const {                   \
      rvv_store<VecT, T>(ptr, values, count);                               \
    }                                                                       \
    const T& operator[](int idx) const = delete;                            \
    T& operator[](int idx) = delete;                                        \
    Vectorized<T> abs() const {                                             \
      if constexpr (std::is_unsigned_v<T>) {                                \
        return *this;                                                       \
      } else {                                                              \
        VecT zero = SplatFn(0);                                             \
        UnsignedVecT uv = rvv_bitcast<UnsignedVecT>(values);                \
        VecT neg_v = rvv_bitcast<VecT>(UnsignedVecT{} - uv);                \
        return (values < zero) ? neg_v : values;                            \
      }                                                                     \
    }                                                                       \
    Vectorized<T> real() const {                                            \
      return *this;                                                         \
    }                                                                       \
    Vectorized<T> imag() const {                                            \
      return Vectorized<T>(0);                                              \
    }                                                                       \
    Vectorized<T> conj() const {                                            \
      return *this;                                                         \
    }                                                                       \
    Vectorized<T> neg() const {                                             \
      UnsignedVecT uv = rvv_bitcast<UnsignedVecT>(values);                  \
      return rvv_bitcast<VecT>(UnsignedVecT{} - uv);                        \
    }                                                                       \
    int zero_mask() const {                                                 \
      SignedVecT cmp = (values == SplatFn(0));                              \
      return rvv_movemask(cmp);                                             \
    }                                                                       \
    Vectorized<T> operator==(const Vectorized<T>& other) const {            \
      return rvv_bitcast<VecT>(values == other.values);                     \
    }                                                                       \
    Vectorized<T> operator!=(const Vectorized<T>& other) const {            \
      return rvv_bitcast<VecT>(values != other.values);                     \
    }                                                                       \
    Vectorized<T> operator<(const Vectorized<T>& other) const {             \
      return rvv_bitcast<VecT>(values < other.values);                      \
    }                                                                       \
    Vectorized<T> operator<=(const Vectorized<T>& other) const {            \
      return rvv_bitcast<VecT>(values <= other.values);                     \
    }                                                                       \
    Vectorized<T> operator>(const Vectorized<T>& other) const {             \
      return rvv_bitcast<VecT>(values > other.values);                      \
    }                                                                       \
    Vectorized<T> operator>=(const Vectorized<T>& other) const {            \
      return rvv_bitcast<VecT>(values >= other.values);                     \
    }                                                                       \
    Vectorized<T> eq(const Vectorized<T>& other) const;                     \
    Vectorized<T> ne(const Vectorized<T>& other) const;                     \
    Vectorized<T> gt(const Vectorized<T>& other) const;                     \
    Vectorized<T> ge(const Vectorized<T>& other) const;                     \
    Vectorized<T> lt(const Vectorized<T>& other) const;                     \
    Vectorized<T> le(const Vectorized<T>& other) const;                     \
  };                                                                        \
                                                                            \
  template <>                                                               \
  Vectorized<T> inline operator+(                                           \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    return VecT(a) + VecT(b);                                               \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline operator-(                                           \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    return VecT(a) - VecT(b);                                               \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline operator*(                                           \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    return VecT(a) * VecT(b);                                               \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline operator/(                                           \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    return rvv_detail::rvv_safe_int_div<T, VecT, SignedVecT>(a, b);         \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline maximum(                                             \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    VecT va = a;                                                            \
    VecT vb = b;                                                            \
    return (va > vb) ? va : vb;                                             \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline minimum(                                             \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    VecT va = a;                                                            \
    VecT vb = b;                                                            \
    return (va < vb) ? va : vb;                                             \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline clamp(                                               \
      const Vectorized<T>& a,                                               \
      const Vectorized<T>& min_val,                                         \
      const Vectorized<T>& max_val) {                                       \
    return minimum(max_val, maximum(min_val, a));                           \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline clamp_max(                                           \
      const Vectorized<T>& a, const Vectorized<T>& max_val) {               \
    return minimum(max_val, a);                                             \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline clamp_min(                                           \
      const Vectorized<T>& a, const Vectorized<T>& min_val) {               \
    return maximum(min_val, a);                                             \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline operator<<(                                          \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    constexpr T kBits = static_cast<T>(sizeof(T) * CHAR_BIT);               \
    UnsignedVecT ub = rvv_bitcast<UnsignedVecT>(VecT(b));                   \
    UnsignedVecT lim = rvv_bitcast<UnsignedVecT>(SplatFn(kBits));           \
    VecT shifted = VecT(a) << VecT(b);                                      \
    return (ub >= lim) ? SplatFn(0) : shifted;                              \
  }                                                                         \
  template <>                                                               \
  Vectorized<T> inline operator>>(                                          \
      const Vectorized<T>& a, const Vectorized<T>& b) {                     \
    if constexpr (std::is_signed_v<T>) {                                    \
      constexpr T kMax = static_cast<T>(sizeof(T) * CHAR_BIT - 1);          \
      UnsignedVecT ub = rvv_bitcast<UnsignedVecT>(VecT(b));                 \
      UnsignedVecT lim = rvv_bitcast<UnsignedVecT>(SplatFn(kMax));          \
      UnsignedVecT clamped = (ub > lim) ? lim : ub;                         \
      return VecT(a) >> rvv_bitcast<VecT>(clamped);                         \
    } else {                                                                \
      constexpr T kBits = static_cast<T>(sizeof(T) * CHAR_BIT);             \
      UnsignedVecT ub = rvv_bitcast<UnsignedVecT>(VecT(b));                 \
      UnsignedVecT lim = rvv_bitcast<UnsignedVecT>(SplatFn(kBits));         \
      VecT shifted = VecT(a) >> VecT(b);                                    \
      return (ub >= lim) ? SplatFn(0) : shifted;                            \
    }                                                                       \
  }

ATEN_RVV_DEFINE_VEC_INT(
    int64_t,
    vint64_rvv,
    vint64_rvv,
    vuint64_rvv,
    rvv_splat_i64,
    4)
ATEN_RVV_DEFINE_VEC_INT(
    int32_t,
    vint32_rvv,
    vint32_rvv,
    vuint32_rvv,
    rvv_splat_i32,
    8)
ATEN_RVV_DEFINE_VEC_INT(
    int16_t,
    vint16_rvv,
    vint16_rvv,
    vuint16_rvv,
    rvv_splat_i16,
    16)
ATEN_RVV_DEFINE_VEC_INT(
    int8_t,
    vint8_rvv,
    vint8_rvv,
    vuint8_rvv,
    rvv_splat_i8,
    32)
ATEN_RVV_DEFINE_VEC_INT(
    uint8_t,
    vuint8_rvv,
    vint8_rvv,
    vuint8_rvv,
    rvv_splat_u8,
    32)

#undef ATEN_RVV_DEFINE_VEC_INT

template <
    class T,
    typename std::
        enable_if_t<std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
inline Vectorized<T> operator&(const Vectorized<T>& a, const Vectorized<T>& b) {
  using VecT = typename Vectorized<T>::internal_vec_type;
  return VecT(a) & VecT(b);
}

template <
    class T,
    typename std::
        enable_if_t<std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
inline Vectorized<T> operator|(const Vectorized<T>& a, const Vectorized<T>& b) {
  using VecT = typename Vectorized<T>::internal_vec_type;
  return VecT(a) | VecT(b);
}

template <
    class T,
    typename std::
        enable_if_t<std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
inline Vectorized<T> operator^(const Vectorized<T>& a, const Vectorized<T>& b) {
  using VecT = typename Vectorized<T>::internal_vec_type;
  return VecT(a) ^ VecT(b);
}

template <
    class T,
    typename std::
        enable_if_t<std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
inline Vectorized<T> operator~(const Vectorized<T>& a) {
  using VecT = typename Vectorized<T>::internal_vec_type;
  return ~VecT(a);
}

#define ATEN_RVV_DEFINE_INT_CMP_METHODS(T)                               \
  inline Vectorized<T> Vectorized<T>::eq(const Vectorized<T>& o) const { \
    return (*this == o) & Vectorized<T>(1);                              \
  }                                                                      \
  inline Vectorized<T> Vectorized<T>::ne(const Vectorized<T>& o) const { \
    return (*this != o) & Vectorized<T>(1);                              \
  }                                                                      \
  inline Vectorized<T> Vectorized<T>::gt(const Vectorized<T>& o) const { \
    return (*this > o) & Vectorized<T>(1);                               \
  }                                                                      \
  inline Vectorized<T> Vectorized<T>::ge(const Vectorized<T>& o) const { \
    return (*this >= o) & Vectorized<T>(1);                              \
  }                                                                      \
  inline Vectorized<T> Vectorized<T>::lt(const Vectorized<T>& o) const { \
    return (*this < o) & Vectorized<T>(1);                               \
  }                                                                      \
  inline Vectorized<T> Vectorized<T>::le(const Vectorized<T>& o) const { \
    return (*this <= o) & Vectorized<T>(1);                              \
  }

ATEN_RVV_DEFINE_INT_CMP_METHODS(int64_t)
ATEN_RVV_DEFINE_INT_CMP_METHODS(int32_t)
ATEN_RVV_DEFINE_INT_CMP_METHODS(int16_t)
ATEN_RVV_DEFINE_INT_CMP_METHODS(int8_t)
ATEN_RVV_DEFINE_INT_CMP_METHODS(uint8_t)

#undef ATEN_RVV_DEFINE_INT_CMP_METHODS

template <typename T>
std::enable_if_t<
    !(std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>),
    Vectorized<
        int32_t>> inline convert_to_int32(const T* ptr, int count = Vectorized<int32_t>::size()) {
  return Vectorized<int32_t>::loadu(ptr, count);
}

template <typename T>
std::
    enable_if_t<std::is_same_v<T, int8_t>, Vectorized<int32_t>> inline convert_to_int32(
        const int8_t* ptr,
        int count = Vectorized<int32_t>::size()) {
  __at_align__ int8_t tmp[8] = {};
  int n = std::clamp(count, 0, 8);
  if (n > 0) {
    std::memcpy(tmp, ptr, static_cast<size_t>(n));
  }
  vint8x8_rvv v8 = *reinterpret_cast<const vint8x8_rvv*>(tmp);
  return __builtin_convertvector(v8, vint32_rvv);
}

template <typename T>
std::
    enable_if_t<std::is_same_v<T, uint8_t>, Vectorized<int32_t>> inline convert_to_int32(
        const uint8_t* ptr,
        int count = Vectorized<int32_t>::size()) {
  __at_align__ uint8_t tmp[8] = {};
  int n = std::clamp(count, 0, 8);
  if (n > 0) {
    std::memcpy(tmp, ptr, static_cast<size_t>(n));
  }
  vuint8x8_rvv v8 = *reinterpret_cast<const vuint8x8_rvv*>(tmp);
  return __builtin_convertvector(v8, vint32_rvv);
}

template <>
inline void convert(const int32_t* src, float* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<int32_t>::size();
       i += Vectorized<int32_t>::size()) {
    vint32_rvv vi = Vectorized<int32_t>::loadu(src + i);
    Vectorized<float>(__builtin_convertvector(vi, vfloat32_rvv)).store(dst + i);
  }
  for (; i < n; ++i) {
    dst[i] = static_cast<float>(src[i]);
  }
}

template <>
inline void convert(const float* src, int32_t* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<float>::size(); i += Vectorized<float>::size()) {
    vfloat32_rvv vf = Vectorized<float>::loadu(src + i);
    Vectorized<int32_t>(rvv_cvt_rtz_f32_i32(vf)).store(dst + i);
  }
  if (i < n) {
    vfloat32_rvv vf = Vectorized<float>::loadu(src + i, n - i);
    Vectorized<int32_t>(rvv_cvt_rtz_f32_i32(vf)).store(dst + i, n - i);
  }
}

template <>
inline void convert(const int64_t* src, double* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<int64_t>::size();
       i += Vectorized<int64_t>::size()) {
    vint64_rvv vi = Vectorized<int64_t>::loadu(src + i);
    Vectorized<double>(__builtin_convertvector(vi, vfloat64_rvv))
        .store(dst + i);
  }
  for (; i < n; ++i) {
    dst[i] = static_cast<double>(src[i]);
  }
}

template <>
inline void convert(const double* src, int64_t* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<double>::size(); i += Vectorized<double>::size()) {
    vfloat64_rvv vf = Vectorized<double>::loadu(src + i);
    Vectorized<int64_t>(rvv_cvt_rtz_f64_i64(vf)).store(dst + i);
  }
  if (i < n) {
    vfloat64_rvv vf = Vectorized<double>::loadu(src + i, n - i);
    Vectorized<int64_t>(rvv_cvt_rtz_f64_i64(vf)).store(dst + i, n - i);
  }
}

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
