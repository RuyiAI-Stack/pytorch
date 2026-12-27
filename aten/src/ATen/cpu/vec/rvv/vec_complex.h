#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>
#include <ATen/cpu/vec/rvv/vec_double.h>
#include <ATen/cpu/vec/rvv/vec_float.h>
#include <c10/util/complex.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <>
struct is_vec_specialized_for<c10::complex<float>> : std::bool_constant<true> {
};

template <>
class Vectorized<c10::complex<float>> {
 private:
  vfloat32_rvv values;

 public:
  using value_type = c10::complex<float>;
  using size_type = int;
  static constexpr size_type size() {
    return 4;
  }
  Vectorized() : values(rvv_splat_f32(0.0f)) {}
  Vectorized(vfloat32_rvv v) : values(v) {}
  Vectorized(c10::complex<float> val)
      : values{
            val.real(),
            val.imag(),
            val.real(),
            val.imag(),
            val.real(),
            val.imag(),
            val.real(),
            val.imag()} {}
  Vectorized(
      c10::complex<float> val1,
      c10::complex<float> val2,
      c10::complex<float> val3,
      c10::complex<float> val4)
      : values{
            val1.real(),
            val1.imag(),
            val2.real(),
            val2.imag(),
            val3.real(),
            val3.imag(),
            val4.real(),
            val4.imag()} {}
  Vectorized(const c10::complex<float> (&arr)[4])
      : Vectorized(arr[0], arr[1], arr[2], arr[3]) {}
  operator vfloat32_rvv() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<c10::complex<float>> blend(
      const Vectorized<c10::complex<float>>& a,
      const Vectorized<c10::complex<float>>& b) {
    static_assert(mask > -1 && mask < 16, "Unexpected mask range");
    constexpr int64_t expanded = ((mask & 1) ? 0x03 : 0) |
        ((mask & 2) ? 0x0C : 0) | ((mask & 4) ? 0x30 : 0) |
        ((mask & 8) ? 0xC0 : 0);
    return rvv_blend_f32<expanded>(a.values, b.values);
  }
  static Vectorized<c10::complex<float>> blendv(
      const Vectorized<c10::complex<float>>& a,
      const Vectorized<c10::complex<float>>& b,
      const Vectorized<c10::complex<float>>& mask) {
    vfloat32_rvv m = __builtin_shufflevector(
        mask.values, mask.values, 0, 0, 2, 2, 4, 4, 6, 6);
    return rvv_blendv<vfloat32_rvv, vint32_rvv>(a.values, b.values, m);
  }
  template <typename step_t>
  static Vectorized<c10::complex<float>> arange(
      c10::complex<float> base = 0.,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<c10::complex<float>>(
        base,
        base + step,
        base + c10::complex<float>(2) * step,
        base + c10::complex<float>(3) * step);
  }
  static Vectorized<c10::complex<float>> set(
      const Vectorized<c10::complex<float>>& a,
      const Vectorized<c10::complex<float>>& b,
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
    }
    return (count < 0) ? a : b;
  }
  static Vectorized<c10::complex<float>> loadu(
      const void* ptr,
      int64_t count = size()) {
    const int64_t clamped = std::clamp<int64_t>(count, 0, size());
    return rvv_loadu<vfloat32_rvv, float>(ptr, 2 * clamped);
  }
  void store(void* ptr, int64_t count = size()) const {
    const int64_t clamped = std::clamp<int64_t>(count, 0, size());
    rvv_store<vfloat32_rvv, float>(ptr, values, 2 * clamped);
  }
  const c10::complex<float>& operator[](int idx) const = delete;
  c10::complex<float>& operator[](int idx) = delete;

  Vectorized<c10::complex<float>> map(
      c10::complex<float> (*const f)(const c10::complex<float>&)) const {
    __at_align__ c10::complex<float> tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
#if defined(__GNUC__) && !defined(__clang__)
  __attribute__((optimize("fp-contract=off")))
#endif
  vfloat32_rvv abs_2_() const {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    vfloat32_rvv sq = values * values;
    vfloat32_rvv re2 = __builtin_shufflevector(sq, sq, 0, 0, 2, 2, 4, 4, 6, 6);
    vfloat32_rvv im2 = __builtin_shufflevector(sq, sq, 1, 1, 3, 3, 5, 5, 7, 7);
    return re2 + im2;
  }
  vfloat32_rvv abs_() const {
    vfloat32_rvv re =
        __builtin_shufflevector(values, values, 0, 0, 2, 2, 4, 4, 6, 6);
    vfloat32_rvv im =
        __builtin_shufflevector(values, values, 1, 1, 3, 3, 5, 5, 7, 7);
    return Vectorized<float>(re).hypot(Vectorized<float>(im));
  }
  Vectorized<c10::complex<float>> abs() const {
    const vuint32_rvv real_mask = {
        0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U};
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(abs_()) & real_mask);
  }
  Vectorized<c10::complex<float>> angle() const {
    vfloat32_rvv re =
        __builtin_shufflevector(values, values, 0, 0, 2, 2, 4, 4, 6, 6);
    vfloat32_rvv im =
        __builtin_shufflevector(values, values, 1, 1, 3, 3, 5, 5, 7, 7);
    vfloat32_rvv ang = Vectorized<float>(im).atan2(Vectorized<float>(re));
    const vuint32_rvv real_mask = {
        0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U};
    return rvv_bitcast<vfloat32_rvv>(rvv_bitcast<vuint32_rvv>(ang) & real_mask);
  }
  Vectorized<c10::complex<float>> sgn() const {
    __at_align__ c10::complex<float> tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = at::native::sgn_impl(tmp[i]);
    }
    return loadu(tmp);
  }
  vfloat32_rvv real_() const {
    const vuint32_rvv real_mask = {
        0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U};
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(values) & real_mask);
  }
  Vectorized<c10::complex<float>> real() const {
    return real_();
  }
  vfloat32_rvv imag_() const {
    const vuint32_rvv imag_mask = {
        0U, 0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU, 0U, 0xffffffffU};
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(values) & imag_mask);
  }
  Vectorized<c10::complex<float>> imag() const {
    vfloat32_rvv im = imag_();
    return __builtin_shufflevector(im, im, 1, 0, 3, 2, 5, 4, 7, 6);
  }
  vfloat32_rvv conj_() const {
    const vuint32_rvv sign_mask = {
        0U, 0x80000000U, 0U, 0x80000000U, 0U, 0x80000000U, 0U, 0x80000000U};
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(values) ^ sign_mask);
  }
  Vectorized<c10::complex<float>> conj() const {
    return conj_();
  }
  Vectorized<c10::complex<float>> log() const {
    return map(std::log);
  }
  Vectorized<c10::complex<float>> log2() const {
    return vfloat32_rvv(log()) / rvv_splat_f32(std::log(2.0f));
  }
  Vectorized<c10::complex<float>> log10() const {
    return vfloat32_rvv(log()) / rvv_splat_f32(std::log(10.0f));
  }
  Vectorized<c10::complex<float>> log1p() const {
    return map(std::log1p);
  }
  Vectorized<c10::complex<float>> asin() const {
    return map(std::asin);
  }
  Vectorized<c10::complex<float>> acos() const {
    return map(std::acos);
  }
  Vectorized<c10::complex<float>> atan() const {
    return map(std::atan);
  }
  Vectorized<c10::complex<float>> atanh() const {
    return map(std::atanh);
  }
  Vectorized<c10::complex<float>> asinh() const {
    return map(std::asinh);
  }
  Vectorized<c10::complex<float>> acosh() const {
    return map(std::acosh);
  }
  Vectorized<c10::complex<float>> exp() const {
    return map(std::exp);
  }
  Vectorized<c10::complex<float>> exp2() const {
    Vectorized<c10::complex<float>> scaled =
        values * rvv_splat_f32(c10::ln_2<float>);
    return scaled.exp();
  }
  Vectorized<c10::complex<float>> expm1() const {
    return map(std::expm1);
  }
  Vectorized<c10::complex<float>> sin() const {
    return map(std::sin);
  }
  Vectorized<c10::complex<float>> sinh() const {
    return map(std::sinh);
  }
  Vectorized<c10::complex<float>> cos() const {
    return map(std::cos);
  }
  Vectorized<c10::complex<float>> cosh() const {
    return map(std::cosh);
  }
  Vectorized<c10::complex<float>> ceil() const {
    return rvv_ceil_f32(values);
  }
  Vectorized<c10::complex<float>> floor() const {
    return rvv_floor_f32(values);
  }
  Vectorized<c10::complex<float>> neg() const {
    return rvv_bitcast<vfloat32_rvv>(
        rvv_bitcast<vuint32_rvv>(values) ^ rvv_splat_u32(0x80000000U));
  }
  Vectorized<c10::complex<float>> round() const {
    return rvv_round_f32(values);
  }
  Vectorized<c10::complex<float>> tan() const {
    return map(std::tan);
  }
  Vectorized<c10::complex<float>> tanh() const {
    return map(std::tanh);
  }
  Vectorized<c10::complex<float>> trunc() const {
    return rvv_trunc_f32(values);
  }
  Vectorized<c10::complex<float>> sqrt() const {
    return map(std::sqrt);
  }
  Vectorized<c10::complex<float>> reciprocal() const {
    __at_align__ c10::complex<float> tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = c10::complex<float>(1) / tmp[i];
    }
    return loadu(tmp);
  }
  Vectorized<c10::complex<float>> rsqrt() const {
    return sqrt().reciprocal();
  }
  Vectorized<c10::complex<float>> pow(
      const Vectorized<c10::complex<float>>& exp) const {
    __at_align__ c10::complex<float> x_tmp[size()];
    __at_align__ c10::complex<float> y_tmp[size()];
    store(x_tmp);
    exp.store(y_tmp);
    for (const auto i : c10::irange(size())) {
      x_tmp[i] = std::pow(x_tmp[i], y_tmp[i]);
    }
    return loadu(x_tmp);
  }
  Vectorized<c10::complex<float>> operator==(
      const Vectorized<c10::complex<float>>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values == other.values);
  }
  Vectorized<c10::complex<float>> operator!=(
      const Vectorized<c10::complex<float>>& other) const {
    return rvv_bitcast<vfloat32_rvv>(values != other.values);
  }
  Vectorized<c10::complex<float>> operator<(
      const Vectorized<c10::complex<float>>&) const = delete;
  Vectorized<c10::complex<float>> operator<=(
      const Vectorized<c10::complex<float>>&) const = delete;
  Vectorized<c10::complex<float>> operator>(
      const Vectorized<c10::complex<float>>&) const = delete;
  Vectorized<c10::complex<float>> operator>=(
      const Vectorized<c10::complex<float>>&) const = delete;

  Vectorized<c10::complex<float>> eq(
      const Vectorized<c10::complex<float>>& other) const;
  Vectorized<c10::complex<float>> ne(
      const Vectorized<c10::complex<float>>& other) const;
};

template <>
Vectorized<c10::complex<float>> inline operator+(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return vfloat32_rvv(a) + vfloat32_rvv(b);
}

template <>
Vectorized<c10::complex<float>> inline operator-(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return vfloat32_rvv(a) - vfloat32_rvv(b);
}

template <>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
Vectorized<c10::complex<float>> inline operator*(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
  // (a + bi) * (c + di) = (ac - bd) + (ad - (-bc))i without FMA contraction
  vfloat32_rvv va = vfloat32_rvv(a);
  vfloat32_rvv vb = vfloat32_rvv(b);
  const vuint32_rvv sign_odd = {
      0U, 0x80000000U, 0U, 0x80000000U, 0U, 0x80000000U, 0U, 0x80000000U};
  vfloat32_rvv ac_bd = va * vb;
  vfloat32_rvv d_c = __builtin_shufflevector(vb, vb, 1, 0, 3, 2, 5, 4, 7, 6);
  vfloat32_rvv d_negc =
      rvv_bitcast<vfloat32_rvv>(rvv_bitcast<vuint32_rvv>(d_c) ^ sign_odd);
  vfloat32_rvv ad_negbc = va * d_negc;
  vfloat32_rvv lhs =
      __builtin_shufflevector(ac_bd, ad_negbc, 0, 8, 2, 10, 4, 12, 6, 14);
  vfloat32_rvv rhs =
      __builtin_shufflevector(ac_bd, ad_negbc, 1, 9, 3, 11, 5, 13, 7, 15);
  return lhs - rhs;
}

template <>
Vectorized<c10::complex<float>> inline operator/(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  __at_align__ c10::complex<float> ta[4];
  __at_align__ c10::complex<float> tb[4];
  __at_align__ c10::complex<float> out[4];
  a.store(ta);
  b.store(tb);
  for (int i = 0; i < 4; ++i) {
    out[i] = ta[i] / tb[i];
  }
  return Vectorized<c10::complex<float>>::loadu(out);
}

template <>
Vectorized<c10::complex<float>> inline maximum(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  vfloat32_rvv abs_a = a.abs_2_();
  vfloat32_rvv abs_b = b.abs_2_();
  vint32_rvv mask = abs_a < abs_b;
  vfloat32_rvv mx = (mask < 0) ? vfloat32_rvv(b) : vfloat32_rvv(a);
  vint32_rvv unord = (abs_a != abs_a) | (abs_b != abs_b);
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(mx) | rvv_bitcast<vuint32_rvv>(unord));
}

template <>
Vectorized<c10::complex<float>> inline minimum(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  vfloat32_rvv abs_a = a.abs_2_();
  vfloat32_rvv abs_b = b.abs_2_();
  vint32_rvv mask = abs_a > abs_b;
  vfloat32_rvv mn = (mask < 0) ? vfloat32_rvv(b) : vfloat32_rvv(a);
  vint32_rvv unord = (abs_a != abs_a) | (abs_b != abs_b);
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(mn) | rvv_bitcast<vuint32_rvv>(unord));
}

template <>
Vectorized<c10::complex<float>> inline operator&(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(a)) &
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(b)));
}

template <>
Vectorized<c10::complex<float>> inline operator|(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(a)) |
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(b)));
}

template <>
Vectorized<c10::complex<float>> inline operator^(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return rvv_bitcast<vfloat32_rvv>(
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(a)) ^
      rvv_bitcast<vuint32_rvv>(vfloat32_rvv(b)));
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::eq(
    const Vectorized<c10::complex<float>>& other) const {
  auto eq_v = (*this == other);
  return (eq_v.real() & eq_v.imag()) &
      Vectorized<c10::complex<float>>(rvv_splat_f32(1.0f));
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::ne(
    const Vectorized<c10::complex<float>>& other) const {
  auto ne_v = (*this != other);
  return (ne_v.real() | ne_v.imag()) &
      Vectorized<c10::complex<float>>(rvv_splat_f32(1.0f));
}

// ~~~~~~~~~~~~~~~~~~~~~~~ Vectorized<c10::complex<double>> ~~~~~~~~~~~~~~~~~~~~

template <>
struct is_vec_specialized_for<c10::complex<double>> : std::bool_constant<true> {
};

template <>
class Vectorized<c10::complex<double>> {
 private:
  vfloat64_rvv values;

 public:
  using value_type = c10::complex<double>;
  using size_type = int;
  static constexpr size_type size() {
    return 2;
  }
  Vectorized() : values(rvv_splat_f64(0.0)) {}
  Vectorized(vfloat64_rvv v) : values(v) {}
  Vectorized(c10::complex<double> val)
      : values{val.real(), val.imag(), val.real(), val.imag()} {}
  Vectorized(c10::complex<double> val1, c10::complex<double> val2)
      : values{val1.real(), val1.imag(), val2.real(), val2.imag()} {}
  Vectorized(const c10::complex<double> (&arr)[2])
      : Vectorized(arr[0], arr[1]) {}
  operator vfloat64_rvv() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<c10::complex<double>> blend(
      const Vectorized<c10::complex<double>>& a,
      const Vectorized<c10::complex<double>>& b) {
    static_assert(mask > -1 && mask < 4, "Unexpected mask value");
    constexpr int64_t expanded =
        ((mask & 1) ? 0x03 : 0) | ((mask & 2) ? 0x0C : 0);
    return rvv_blend_f64<expanded>(a.values, b.values);
  }
  static Vectorized<c10::complex<double>> blendv(
      const Vectorized<c10::complex<double>>& a,
      const Vectorized<c10::complex<double>>& b,
      const Vectorized<c10::complex<double>>& mask) {
    vfloat64_rvv m =
        __builtin_shufflevector(mask.values, mask.values, 0, 0, 2, 2);
    return rvv_blendv<vfloat64_rvv, vint64_rvv>(a.values, b.values, m);
  }
  template <typename step_t>
  static Vectorized<c10::complex<double>> arange(
      c10::complex<double> base = 0.,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<c10::complex<double>>(base, base + step);
  }
  static Vectorized<c10::complex<double>> set(
      const Vectorized<c10::complex<double>>& a,
      const Vectorized<c10::complex<double>>& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1:
        return blend<1>(a, b);
    }
    return (count < 0) ? a : b;
  }
  static Vectorized<c10::complex<double>> loadu(
      const void* ptr,
      int64_t count = size()) {
    const int64_t clamped = std::clamp<int64_t>(count, 0, size());
    return rvv_loadu<vfloat64_rvv, double>(ptr, 2 * clamped);
  }
  void store(void* ptr, int64_t count = size()) const {
    const int64_t clamped = std::clamp<int64_t>(count, 0, size());
    rvv_store<vfloat64_rvv, double>(ptr, values, 2 * clamped);
  }
  const c10::complex<double>& operator[](int idx) const = delete;
  c10::complex<double>& operator[](int idx) = delete;

  Vectorized<c10::complex<double>> map(
      c10::complex<double> (*const f)(const c10::complex<double>&)) const {
    __at_align__ c10::complex<double> tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
#if defined(__GNUC__) && !defined(__clang__)
  __attribute__((optimize("fp-contract=off")))
#endif
  vfloat64_rvv abs_2_() const {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    vfloat64_rvv sq = values * values;
    vfloat64_rvv re2 = __builtin_shufflevector(sq, sq, 0, 0, 2, 2);
    vfloat64_rvv im2 = __builtin_shufflevector(sq, sq, 1, 1, 3, 3);
    return re2 + im2;
  }
  vfloat64_rvv abs_() const {
    vfloat64_rvv re = __builtin_shufflevector(values, values, 0, 0, 2, 2);
    vfloat64_rvv im = __builtin_shufflevector(values, values, 1, 1, 3, 3);
    return Vectorized<double>(re).hypot(Vectorized<double>(im));
  }
  Vectorized<c10::complex<double>> abs() const {
    const vuint64_rvv real_mask = {
        0xffffffffffffffffULL, 0ULL, 0xffffffffffffffffULL, 0ULL};
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(abs_()) & real_mask);
  }
  Vectorized<c10::complex<double>> angle() const {
    vfloat64_rvv re = __builtin_shufflevector(values, values, 0, 0, 2, 2);
    vfloat64_rvv im = __builtin_shufflevector(values, values, 1, 1, 3, 3);
    vfloat64_rvv ang = Vectorized<double>(im).atan2(Vectorized<double>(re));
    const vuint64_rvv real_mask = {
        0xffffffffffffffffULL, 0ULL, 0xffffffffffffffffULL, 0ULL};
    return rvv_bitcast<vfloat64_rvv>(rvv_bitcast<vuint64_rvv>(ang) & real_mask);
  }
  Vectorized<c10::complex<double>> sgn() const {
    __at_align__ c10::complex<double> tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = at::native::sgn_impl(tmp[i]);
    }
    return loadu(tmp);
  }
  vfloat64_rvv real_() const {
    const vuint64_rvv real_mask = {
        0xffffffffffffffffULL, 0ULL, 0xffffffffffffffffULL, 0ULL};
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(values) & real_mask);
  }
  Vectorized<c10::complex<double>> real() const {
    return real_();
  }
  vfloat64_rvv imag_() const {
    const vuint64_rvv imag_mask = {
        0ULL, 0xffffffffffffffffULL, 0ULL, 0xffffffffffffffffULL};
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(values) & imag_mask);
  }
  Vectorized<c10::complex<double>> imag() const {
    vfloat64_rvv im = imag_();
    return __builtin_shufflevector(im, im, 1, 0, 3, 2);
  }
  vfloat64_rvv conj_() const {
    const vuint64_rvv sign_mask = {
        0ULL, 0x8000000000000000ULL, 0ULL, 0x8000000000000000ULL};
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(values) ^ sign_mask);
  }
  Vectorized<c10::complex<double>> conj() const {
    return conj_();
  }
  Vectorized<c10::complex<double>> log() const {
    return map(std::log);
  }
  Vectorized<c10::complex<double>> log2() const {
    return vfloat64_rvv(log()) / rvv_splat_f64(std::log(2.0));
  }
  Vectorized<c10::complex<double>> log10() const {
    return vfloat64_rvv(log()) / rvv_splat_f64(std::log(10.0));
  }
  Vectorized<c10::complex<double>> log1p() const {
    return map(std::log1p);
  }
  Vectorized<c10::complex<double>> asin() const {
    return map(std::asin);
  }
  Vectorized<c10::complex<double>> acos() const {
    return map(std::acos);
  }
  Vectorized<c10::complex<double>> atan() const {
    return map(std::atan);
  }
  Vectorized<c10::complex<double>> atanh() const {
    return map(std::atanh);
  }
  Vectorized<c10::complex<double>> asinh() const {
    return map(std::asinh);
  }
  Vectorized<c10::complex<double>> acosh() const {
    return map(std::acosh);
  }
  Vectorized<c10::complex<double>> exp() const {
    return map(std::exp);
  }
  Vectorized<c10::complex<double>> exp2() const {
    Vectorized<c10::complex<double>> scaled =
        values * rvv_splat_f64(c10::ln_2<double>);
    return scaled.exp();
  }
  Vectorized<c10::complex<double>> expm1() const {
    return map(std::expm1);
  }
  Vectorized<c10::complex<double>> sin() const {
    return map(std::sin);
  }
  Vectorized<c10::complex<double>> sinh() const {
    return map(std::sinh);
  }
  Vectorized<c10::complex<double>> cos() const {
    return map(std::cos);
  }
  Vectorized<c10::complex<double>> cosh() const {
    return map(std::cosh);
  }
  Vectorized<c10::complex<double>> ceil() const {
    return rvv_ceil_f64(values);
  }
  Vectorized<c10::complex<double>> floor() const {
    return rvv_floor_f64(values);
  }
  Vectorized<c10::complex<double>> neg() const {
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(values) ^
        rvv_splat_u64(0x8000000000000000ULL));
  }
  Vectorized<c10::complex<double>> round() const {
    return rvv_round_f64(values);
  }
  Vectorized<c10::complex<double>> tan() const {
    return map(std::tan);
  }
  Vectorized<c10::complex<double>> tanh() const {
    return map(std::tanh);
  }
  Vectorized<c10::complex<double>> trunc() const {
    return rvv_trunc_f64(values);
  }
  Vectorized<c10::complex<double>> sqrt() const {
    return map(std::sqrt);
  }
  Vectorized<c10::complex<double>> reciprocal() const {
    __at_align__ c10::complex<double> tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = c10::complex<double>(1) / tmp[i];
    }
    return loadu(tmp);
  }
  Vectorized<c10::complex<double>> rsqrt() const {
    return sqrt().reciprocal();
  }
  Vectorized<c10::complex<double>> pow(
      const Vectorized<c10::complex<double>>& exp) const {
    __at_align__ c10::complex<double> x_tmp[size()];
    __at_align__ c10::complex<double> y_tmp[size()];
    store(x_tmp);
    exp.store(y_tmp);
    for (const auto i : c10::irange(size())) {
      x_tmp[i] = std::pow(x_tmp[i], y_tmp[i]);
    }
    return loadu(x_tmp);
  }
  Vectorized<c10::complex<double>> operator==(
      const Vectorized<c10::complex<double>>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values == other.values);
  }
  Vectorized<c10::complex<double>> operator!=(
      const Vectorized<c10::complex<double>>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values != other.values);
  }
  Vectorized<c10::complex<double>> operator<(
      const Vectorized<c10::complex<double>>&) const = delete;
  Vectorized<c10::complex<double>> operator<=(
      const Vectorized<c10::complex<double>>&) const = delete;
  Vectorized<c10::complex<double>> operator>(
      const Vectorized<c10::complex<double>>&) const = delete;
  Vectorized<c10::complex<double>> operator>=(
      const Vectorized<c10::complex<double>>&) const = delete;

  Vectorized<c10::complex<double>> eq(
      const Vectorized<c10::complex<double>>& other) const;
  Vectorized<c10::complex<double>> ne(
      const Vectorized<c10::complex<double>>& other) const;
};

template <>
Vectorized<c10::complex<double>> inline operator+(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  return vfloat64_rvv(a) + vfloat64_rvv(b);
}

template <>
Vectorized<c10::complex<double>> inline operator-(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  return vfloat64_rvv(a) - vfloat64_rvv(b);
}

template <>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
Vectorized<c10::complex<double>> inline operator*(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
  vfloat64_rvv va = vfloat64_rvv(a);
  vfloat64_rvv vb = vfloat64_rvv(b);
  const vuint64_rvv sign_odd = {
      0ULL, 0x8000000000000000ULL, 0ULL, 0x8000000000000000ULL};
  vfloat64_rvv ac_bd = va * vb;
  vfloat64_rvv d_c = __builtin_shufflevector(vb, vb, 1, 0, 3, 2);
  vfloat64_rvv d_negc =
      rvv_bitcast<vfloat64_rvv>(rvv_bitcast<vuint64_rvv>(d_c) ^ sign_odd);
  vfloat64_rvv ad_negbc = va * d_negc;
  vfloat64_rvv lhs = __builtin_shufflevector(ac_bd, ad_negbc, 0, 4, 2, 6);
  vfloat64_rvv rhs = __builtin_shufflevector(ac_bd, ad_negbc, 1, 5, 3, 7);
  return lhs - rhs;
}

template <>
Vectorized<c10::complex<double>> inline operator/(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  __at_align__ c10::complex<double> ta[2];
  __at_align__ c10::complex<double> tb[2];
  __at_align__ c10::complex<double> out[2];
  a.store(ta);
  b.store(tb);
  for (int i = 0; i < 2; ++i) {
    out[i] = ta[i] / tb[i];
  }
  return Vectorized<c10::complex<double>>::loadu(out);
}

template <>
Vectorized<c10::complex<double>> inline maximum(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  vfloat64_rvv abs_a = a.abs_2_();
  vfloat64_rvv abs_b = b.abs_2_();
  vint64_rvv mask = abs_a < abs_b;
  vfloat64_rvv mx = (mask < 0) ? vfloat64_rvv(b) : vfloat64_rvv(a);
  vint64_rvv unord = (abs_a != abs_a) | (abs_b != abs_b);
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(mx) | rvv_bitcast<vuint64_rvv>(unord));
}

template <>
Vectorized<c10::complex<double>> inline minimum(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  vfloat64_rvv abs_a = a.abs_2_();
  vfloat64_rvv abs_b = b.abs_2_();
  vint64_rvv mask = abs_a > abs_b;
  vfloat64_rvv mn = (mask < 0) ? vfloat64_rvv(b) : vfloat64_rvv(a);
  vint64_rvv unord = (abs_a != abs_a) | (abs_b != abs_b);
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(mn) | rvv_bitcast<vuint64_rvv>(unord));
}

template <>
Vectorized<c10::complex<double>> inline operator&(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(a)) &
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(b)));
}

template <>
Vectorized<c10::complex<double>> inline operator|(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(a)) |
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(b)));
}

template <>
Vectorized<c10::complex<double>> inline operator^(
    const Vectorized<c10::complex<double>>& a,
    const Vectorized<c10::complex<double>>& b) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(a)) ^
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(b)));
}

inline Vectorized<c10::complex<double>> Vectorized<c10::complex<double>>::eq(
    const Vectorized<c10::complex<double>>& other) const {
  auto eq_v = (*this == other);
  return (eq_v.real() & eq_v.imag()) &
      Vectorized<c10::complex<double>>(rvv_splat_f64(1.0));
}

inline Vectorized<c10::complex<double>> Vectorized<c10::complex<double>>::ne(
    const Vectorized<c10::complex<double>>& other) const {
  auto ne_v = (*this != other);
  return (ne_v.real() | ne_v.imag()) &
      Vectorized<c10::complex<double>>(rvv_splat_f64(1.0));
}

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
