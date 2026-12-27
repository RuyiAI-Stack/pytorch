#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <>
struct is_vec_specialized_for<float> : std::bool_constant<true> {};

template <>
class Vectorized<float> {
 private:
  vfloat32_rvv values;

 public:
  using value_type = float;
  using size_type = int;
  static constexpr size_type size() {
    return 8;
  }
  Vectorized() : values(rvv_splat_f32(0.0f)) {}
  Vectorized(vfloat32_rvv v) : values(v) {}
  Vectorized(float val) : values(rvv_splat_f32(val)) {}
  Vectorized(
      float val1,
      float val2,
      float val3,
      float val4,
      float val5,
      float val6,
      float val7,
      float val8)
      : values{val1, val2, val3, val4, val5, val6, val7, val8} {}
  Vectorized(const float (&arr)[8])
      : Vectorized(
            arr[0],
            arr[1],
            arr[2],
            arr[3],
            arr[4],
            arr[5],
            arr[6],
            arr[7]) {}
  operator vfloat32_rvv() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<float> blend(
      const Vectorized<float>& a,
      const Vectorized<float>& b) {
    return rvv_blend_f32<mask>(a.values, b.values);
  }
  static Vectorized<float> blendv(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      const Vectorized<float>& mask) {
    return rvv_blendv<vfloat32_rvv, vint32_rvv>(
        a.values, b.values, mask.values);
  }
  template <typename step_t>
  static Vectorized<float> arange(
      float base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<float>(
        base,
        base + step,
        base + 2 * step,
        base + 3 * step,
        base + 4 * step,
        base + 5 * step,
        base + 6 * step,
        base + 7 * step);
  }
  static Vectorized<float> set(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1:
        return blend<1>(a, b);
      case 2:
        return blend<3>(a, b);
      case 3:
        return blend<7>(a, b);
      case 4:
        return blend<15>(a, b);
      case 5:
        return blend<31>(a, b);
      case 6:
        return blend<63>(a, b);
      case 7:
        return blend<127>(a, b);
    }
    return (count < 0) ? a : b;
  }
  static Vectorized<float> loadu(const void* ptr, int64_t count = size()) {
    return rvv_loadu<vfloat32_rvv, float>(ptr, count);
  }
  void store(void* ptr, int64_t count = size()) const {
    rvv_store<vfloat32_rvv, float>(ptr, values, count);
  }
  const float& operator[](int idx) const = delete;
  float& operator[](int idx) = delete;
  int zero_mask() const {
    return rvv_movemask_32(values == rvv_splat_f32(0.0f));
  }
  Vectorized<float> isnan() const {
    return rvv_bitcast<vfloat32_rvv>(values != values);
  }
  bool has_inf_nan() const {
    const vuint32_rvv exp_mask = rvv_splat_u32(0x7f800000U);
    vint32_rvv is_nonfinite =
        (rvv_bitcast<vuint32_rvv>(values) & exp_mask) == exp_mask;
    return rvv_movemask_32(is_nonfinite) != 0;
  }
  Vectorized<float> map(float (*const f)(float)) const {
    __at_align__ float tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  Vectorized<float> map2(
      const Vectorized<float>& b,
      float (*const f)(float, float)) const {
    __at_align__ float tmp_a[size()];
    __at_align__ float tmp_b[size()];
    store(tmp_a);
    b.store(tmp_b);
    for (const auto i : c10::irange(size())) {
      tmp_a[i] = f(tmp_a[i], tmp_b[i]);
    }
    return loadu(tmp_a);
  }
  Vectorized<float> or_nan_if(const Vectorized<float>& mask) const {
    vint32_rvv m = rvv_bitcast<vint32_rvv>(mask.values) != rvv_splat_i32(0);
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(values) | rvv_bitcast<vuint32_rvv>(m));
  }
  Vectorized<float> abs() const {
    return rvv_abs_f32(values);
  }
  Vectorized<float> angle() const {
    const vfloat32_rvv zero_vec = rvv_splat_f32(0.0f);
    const vfloat32_rvv pi_vec = rvv_splat_f32(c10::pi<float>);
    const vfloat32_rvv nan_vec =
        rvv_splat_f32(std::numeric_limits<float>::quiet_NaN());
    vfloat32_rvv ang =
        (rvv_bitcast<vint32_rvv>(values) < 0) ? pi_vec : zero_vec;
    return ((values != values) < 0) ? nan_vec : ang;
  }
  Vectorized<float> real() const {
    return *this;
  }
  Vectorized<float> imag() const {
    return Vectorized<float>(0.0f);
  }
  Vectorized<float> conj() const {
    return *this;
  }
  Vectorized<float> acos() const {
    return map(std::acos);
  }
  Vectorized<float> acosh() const {
    return map(std::acosh);
  }
  Vectorized<float> asin() const {
    return map(std::asin);
  }
  Vectorized<float> asinh() const {
    return map(std::asinh);
  }
  Vectorized<float> atan() const {
    return map(std::atan);
  }
  Vectorized<float> atanh() const {
    return map(std::atanh);
  }
  Vectorized<float> atan2(const Vectorized<float>& b) const {
    return map2(b, std::atan2);
  }
  Vectorized<float> copysign(const Vectorized<float>& sign) const {
    return rvv_copysign_f32(values, sign.values);
  }
  Vectorized<float> erf() const {
    return map(std::erf);
  }
  Vectorized<float> erfc() const {
    return map(std::erfc);
  }
  Vectorized<float> erfinv() const {
    return map(calc_erfinv);
  }
  Vectorized<float> exp() const {
    return map(std::exp);
  }
  Vectorized<float> exp2() const {
    return map(std::exp2);
  }
  Vectorized<float> expm1() const {
    return map(std::expm1);
  }
  Vectorized<float> exp_u20() const {
    return rvv_exp_u20(values);
  }
  Vectorized<float> fexp_u20() const {
    return rvv_exp_u20(values);
  }
  Vectorized<float> fmod(const Vectorized<float>& q) const {
    return map2(q, std::fmod);
  }
  Vectorized<float> log() const {
    return map(std::log);
  }
  Vectorized<float> log2() const {
    return map(std::log2);
  }
  Vectorized<float> log10() const {
    return map(std::log10);
  }
  Vectorized<float> log1p() const {
    return map(std::log1p);
  }
  Vectorized<float> frac() const;
  Vectorized<float> sin() const {
    return map(std::sin);
  }
  Vectorized<float> sinh() const {
    return map(std::sinh);
  }
  Vectorized<float> cos() const {
    return map(std::cos);
  }
  Vectorized<float> cosh() const {
    return map(std::cosh);
  }
  Vectorized<float> ceil() const {
    return rvv_ceil_f32(values);
  }
  Vectorized<float> floor() const {
    return rvv_floor_f32(values);
  }
  Vectorized<float> hypot(const Vectorized<float>& b) const {
    return map2(b, std::hypot);
  }
  Vectorized<float> i0() const {
    return map(calc_i0);
  }
  Vectorized<float> i0e() const {
    return map(calc_i0e);
  }
  Vectorized<float> digamma() const {
    return map(calc_digamma);
  }
  Vectorized<float> igamma(const Vectorized<float>& x) const {
    return map2(x, calc_igamma);
  }
  Vectorized<float> igammac(const Vectorized<float>& x) const {
    return map2(x, calc_igammac);
  }
  Vectorized<float> neg() const {
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(values) ^ rvv_splat_u32(0x80000000U));
  }
  Vectorized<float> nextafter(const Vectorized<float>& b) const {
    return map2(b, std::nextafter);
  }
  Vectorized<float> round() const {
    return rvv_round_f32(values);
  }
  Vectorized<float> tan() const {
    return map(std::tan);
  }
  Vectorized<float> tanh() const {
    return map(std::tanh);
  }
  Vectorized<float> trunc() const {
    return rvv_trunc_f32(values);
  }
  Vectorized<float> lgamma() const {
    return map(std::lgamma);
  }
  Vectorized<float> sqrt() const {
    return rvv_sqrt_f32(values);
  }
  Vectorized<float> reciprocal() const {
    return rvv_splat_f32(1.0f) / values;
  }
  Vectorized<float> rsqrt() const {
    return rvv_splat_f32(1.0f) / rvv_sqrt_f32(values);
  }
  Vectorized<float> pow(const Vectorized<float>& b) const {
    return map2(b, std::pow);
  }
  float reduce_add() const {
    vfloat32_rvv v = values;
    v += __builtin_shufflevector(v, v, 4, 5, 6, 7, 0, 1, 2, 3);
    v += __builtin_shufflevector(v, v, 2, 3, 0, 1, 6, 7, 4, 5);
    v += __builtin_shufflevector(v, v, 1, 0, 3, 2, 5, 4, 7, 6);
    float res;
    std::memcpy(&res, &v, sizeof(res));
    return res;
  }
  float reduce_max() const {
    vfloat32_rvv v = values;
    v = rvv_max_nan_f32(
        v, __builtin_shufflevector(v, v, 4, 5, 6, 7, 0, 1, 2, 3));
    v = rvv_max_nan_f32(
        v, __builtin_shufflevector(v, v, 2, 3, 0, 1, 6, 7, 4, 5));
    v = rvv_max_nan_f32(
        v, __builtin_shufflevector(v, v, 1, 0, 3, 2, 5, 4, 7, 6));
    float res;
    std::memcpy(&res, &v, sizeof(res));
    return res;
  }
  Vectorized<float> operator==(const Vectorized<float>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values == other.values);
  }
  Vectorized<float> operator!=(const Vectorized<float>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values != other.values);
  }
  Vectorized<float> operator<(const Vectorized<float>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values < other.values);
  }
  Vectorized<float> operator<=(const Vectorized<float>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values <= other.values);
  }
  Vectorized<float> operator>(const Vectorized<float>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values > other.values);
  }
  Vectorized<float> operator>=(const Vectorized<float>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values >= other.values);
  }

  Vectorized<float> eq(const Vectorized<float>& other) const;
  Vectorized<float> ne(const Vectorized<float>& other) const;
  Vectorized<float> gt(const Vectorized<float>& other) const;
  Vectorized<float> ge(const Vectorized<float>& other) const;
  Vectorized<float> lt(const Vectorized<float>& other) const;
  Vectorized<float> le(const Vectorized<float>& other) const;
};

template <>
Vectorized<float> inline operator+(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return vfloat32_rvv(a) + vfloat32_rvv(b);
}

template <>
Vectorized<float> inline operator-(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return vfloat32_rvv(a) - vfloat32_rvv(b);
}

template <>
Vectorized<float> inline operator*(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return vfloat32_rvv(a) * vfloat32_rvv(b);
}

template <>
Vectorized<float> inline operator/(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return vfloat32_rvv(a) / vfloat32_rvv(b);
}

inline Vectorized<float> Vectorized<float>::frac() const {
  return *this - this->trunc();
}

template <>
Vectorized<float> inline maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return rvv_max_nan_f32(a, b);
}

template <>
Vectorized<float> inline minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return rvv_min_nan_f32(a, b);
}

template <>
Vectorized<float> inline clamp(
    const Vectorized<float>& a,
    const Vectorized<float>& min,
    const Vectorized<float>& max) {
  vfloat32_rvv va = a;
  vfloat32_rvv vmin = min;
  vfloat32_rvv vmax = max;
  vfloat32_rvv lo = (vmin > va) ? vmin : va;
  return (vmax < lo) ? vmax : lo;
}

template <>
Vectorized<float> inline clamp_max(
    const Vectorized<float>& a,
    const Vectorized<float>& max) {
  vfloat32_rvv va = a;
  vfloat32_rvv vmax = max;
  return (vmax < va) ? vmax : va;
}

template <>
Vectorized<float> inline clamp_min(
    const Vectorized<float>& a,
    const Vectorized<float>& min) {
  vfloat32_rvv va = a;
  vfloat32_rvv vmin = min;
  return (vmin > va) ? vmin : va;
}

template <>
Vectorized<float> inline operator&(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(a)) &
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(b)));
}

template <>
Vectorized<float> inline operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(a)) |
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(b)));
}

template <>
Vectorized<float> inline operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(a)) ^
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(b)));
}

inline Vectorized<float> Vectorized<float>::eq(
    const Vectorized<float>& other) const {
  return (*this == other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::ne(
    const Vectorized<float>& other) const {
  return (*this != other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::gt(
    const Vectorized<float>& other) const {
  return (*this > other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::ge(
    const Vectorized<float>& other) const {
  return (*this >= other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::lt(
    const Vectorized<float>& other) const {
  return (*this < other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::le(
    const Vectorized<float>& other) const {
  return (*this <= other) & Vectorized<float>(1.0f);
}

template <>
inline void convert(const float* src, float* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<float>::size(); i += Vectorized<float>::size()) {
    Vectorized<float>::loadu(src + i).store(dst + i);
  }
  for (; i < n; ++i) {
    dst[i] = src[i];
  }
}

template <>
Vectorized<float> inline fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return rvv_fma_f32(a, b, c);
}

template <>
Vectorized<float> inline fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return rvv_fnma_f32(a, b, c);
}

template <>
Vectorized<float> inline fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return rvv_fms_f32(a, b, c);
}

template <>
Vectorized<float> inline fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return rvv_fnms_f32(a, b, c);
}

inline void transpose_block(at::vec::VectorizedN<float, 8>& input) {
  vfloat32_rvv t0[8];
  t0[0] = __builtin_shufflevector(
      vfloat32_rvv(input[0]), vfloat32_rvv(input[1]), 0, 8, 1, 9, 4, 12, 5, 13);
  t0[1] = __builtin_shufflevector(
      vfloat32_rvv(input[0]),
      vfloat32_rvv(input[1]),
      2,
      10,
      3,
      11,
      6,
      14,
      7,
      15);
  t0[2] = __builtin_shufflevector(
      vfloat32_rvv(input[2]), vfloat32_rvv(input[3]), 0, 8, 1, 9, 4, 12, 5, 13);
  t0[3] = __builtin_shufflevector(
      vfloat32_rvv(input[2]),
      vfloat32_rvv(input[3]),
      2,
      10,
      3,
      11,
      6,
      14,
      7,
      15);
  t0[4] = __builtin_shufflevector(
      vfloat32_rvv(input[4]), vfloat32_rvv(input[5]), 0, 8, 1, 9, 4, 12, 5, 13);
  t0[5] = __builtin_shufflevector(
      vfloat32_rvv(input[4]),
      vfloat32_rvv(input[5]),
      2,
      10,
      3,
      11,
      6,
      14,
      7,
      15);
  t0[6] = __builtin_shufflevector(
      vfloat32_rvv(input[6]), vfloat32_rvv(input[7]), 0, 8, 1, 9, 4, 12, 5, 13);
  t0[7] = __builtin_shufflevector(
      vfloat32_rvv(input[6]),
      vfloat32_rvv(input[7]),
      2,
      10,
      3,
      11,
      6,
      14,
      7,
      15);

  vfloat32_rvv t1[8];
  t1[0] = __builtin_shufflevector(t0[0], t0[2], 0, 1, 8, 9, 4, 5, 12, 13);
  t1[1] = __builtin_shufflevector(t0[0], t0[2], 2, 3, 10, 11, 6, 7, 14, 15);
  t1[2] = __builtin_shufflevector(t0[1], t0[3], 0, 1, 8, 9, 4, 5, 12, 13);
  t1[3] = __builtin_shufflevector(t0[1], t0[3], 2, 3, 10, 11, 6, 7, 14, 15);
  t1[4] = __builtin_shufflevector(t0[4], t0[6], 0, 1, 8, 9, 4, 5, 12, 13);
  t1[5] = __builtin_shufflevector(t0[4], t0[6], 2, 3, 10, 11, 6, 7, 14, 15);
  t1[6] = __builtin_shufflevector(t0[5], t0[7], 0, 1, 8, 9, 4, 5, 12, 13);
  t1[7] = __builtin_shufflevector(t0[5], t0[7], 2, 3, 10, 11, 6, 7, 14, 15);

  input[0] = __builtin_shufflevector(t1[0], t1[4], 0, 1, 2, 3, 8, 9, 10, 11);
  input[1] = __builtin_shufflevector(t1[1], t1[5], 0, 1, 2, 3, 8, 9, 10, 11);
  input[2] = __builtin_shufflevector(t1[2], t1[6], 0, 1, 2, 3, 8, 9, 10, 11);
  input[3] = __builtin_shufflevector(t1[3], t1[7], 0, 1, 2, 3, 8, 9, 10, 11);
  input[4] = __builtin_shufflevector(t1[0], t1[4], 4, 5, 6, 7, 12, 13, 14, 15);
  input[5] = __builtin_shufflevector(t1[1], t1[5], 4, 5, 6, 7, 12, 13, 14, 15);
  input[6] = __builtin_shufflevector(t1[2], t1[6], 4, 5, 6, 7, 12, 13, 14, 15);
  input[7] = __builtin_shufflevector(t1[3], t1[7], 4, 5, 6, 7, 12, 13, 14, 15);
}

template <>
inline void transpose_mxn<float, 8, 8>(
    const float* src,
    int64_t ld_src,
    float* dst,
    int64_t ld_dst) {
  at::vec::VectorizedN<float, 8> input;
  for (int i = 0; i < 8; ++i) {
    input[i] = Vectorized<float>::loadu(&src[i * ld_src]);
  }
  transpose_block(input);
  for (int i = 0; i < 8; ++i) {
    input[i].store(&dst[i * ld_dst]);
  }
}

template <>
inline void transpose_mxn<float, 16, 16>(
    const float* src,
    int64_t ld_src,
    float* dst,
    int64_t ld_dst) {
  transpose_mxn<float, 8, 8>(src, ld_src, dst, ld_dst);
  transpose_mxn<float, 8, 8>(src + 8, ld_src, dst + 8 * ld_dst, ld_dst);
  transpose_mxn<float, 8, 8>(src + 8 * ld_src, ld_src, dst + 8, ld_dst);
  transpose_mxn<float, 8, 8>(
      src + 8 * ld_src + 8, ld_src, dst + 8 * ld_dst + 8, ld_dst);
}

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
