#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <>
struct is_vec_specialized_for<double> : std::bool_constant<true> {};

template <>
class Vectorized<double> {
 private:
  vfloat64_rvv values;

 public:
  using value_type = double;
  using size_type = int;
  static constexpr size_type size() {
    return 4;
  }
  Vectorized() : values(rvv_splat_f64(0.0)) {}
  Vectorized(vfloat64_rvv v) : values(v) {}
  Vectorized(double val) : values(rvv_splat_f64(val)) {}
  Vectorized(double val1, double val2, double val3, double val4)
      : values{val1, val2, val3, val4} {}
  Vectorized(const double (&arr)[4])
      : Vectorized(arr[0], arr[1], arr[2], arr[3]) {}
  operator vfloat64_rvv() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<double> blend(
      const Vectorized<double>& a,
      const Vectorized<double>& b) {
    return rvv_blend_f64<mask>(a.values, b.values);
  }
  static Vectorized<double> blendv(
      const Vectorized<double>& a,
      const Vectorized<double>& b,
      const Vectorized<double>& mask) {
    return rvv_blendv<vfloat64_rvv, vint64_rvv>(
        a.values, b.values, mask.values);
  }
  template <typename step_t>
  static Vectorized<double> arange(
      double base = 0.,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<double>(
        base, base + step, base + 2 * step, base + 3 * step);
  }
  static Vectorized<double> set(
      const Vectorized<double>& a,
      const Vectorized<double>& b,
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
  static Vectorized<double> loadu(const void* ptr, int64_t count = size()) {
    return rvv_loadu<vfloat64_rvv, double>(ptr, count);
  }
  void store(void* ptr, int64_t count = size()) const {
    rvv_store<vfloat64_rvv, double>(ptr, values, count);
  }
  const double& operator[](int idx) const = delete;
  double& operator[](int idx) = delete;
  int zero_mask() const {
    return rvv_movemask_64(values == rvv_splat_f64(0.0));
  }
  Vectorized<double> isnan() const {
    return rvv_bitcast<vfloat64_rvv>(values != values);
  }
  bool has_inf_nan() const {
    const vuint64_rvv exp_mask = rvv_splat_u64(0x7ff0000000000000ULL);
    vint64_rvv is_nonfinite =
        (rvv_bitcast<vuint64_rvv>(values) & exp_mask) == exp_mask;
    return rvv_movemask_64(is_nonfinite) != 0;
  }
  Vectorized<double> map(double (*const f)(double)) const {
    __at_align__ double tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  Vectorized<double> map2(
      const Vectorized<double>& b,
      double (*const f)(double, double)) const {
    __at_align__ double tmp_a[size()];
    __at_align__ double tmp_b[size()];
    store(tmp_a);
    b.store(tmp_b);
    for (const auto i : c10::irange(size())) {
      tmp_a[i] = f(tmp_a[i], tmp_b[i]);
    }
    return loadu(tmp_a);
  }
  Vectorized<double> or_nan_if(const Vectorized<double>& mask) const {
    vint64_rvv m = rvv_bitcast<vint64_rvv>(mask.values) != rvv_splat_i64(0);
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(values) | rvv_bitcast<vuint64_rvv>(m));
  }
  Vectorized<double> abs() const {
    return rvv_abs_f64(values);
  }
  Vectorized<double> angle() const {
    const vfloat64_rvv zero_vec = rvv_splat_f64(0.0);
    const vfloat64_rvv pi_vec = rvv_splat_f64(c10::pi<double>);
    const vfloat64_rvv nan_vec =
        rvv_splat_f64(std::numeric_limits<double>::quiet_NaN());
    vfloat64_rvv ang =
        (rvv_bitcast<vint64_rvv>(values) < 0) ? pi_vec : zero_vec;
    return ((values != values) < 0) ? nan_vec : ang;
  }
  Vectorized<double> real() const {
    return *this;
  }
  Vectorized<double> imag() const {
    return Vectorized<double>(0.0);
  }
  Vectorized<double> conj() const {
    return *this;
  }
  Vectorized<double> acos() const {
    return map(std::acos);
  }
  Vectorized<double> acosh() const {
    return map(std::acosh);
  }
  Vectorized<double> asin() const {
    return map(std::asin);
  }
  Vectorized<double> asinh() const {
    return map(std::asinh);
  }
  Vectorized<double> atan() const {
    return map(std::atan);
  }
  Vectorized<double> atanh() const {
    return map(std::atanh);
  }
  Vectorized<double> atan2(const Vectorized<double>& b) const {
    return map2(b, std::atan2);
  }
  Vectorized<double> copysign(const Vectorized<double>& sign) const {
    return rvv_copysign_f64(values, sign.values);
  }
  Vectorized<double> erf() const {
    return map(std::erf);
  }
  Vectorized<double> erfc() const {
    return map(std::erfc);
  }
  Vectorized<double> erfinv() const {
    return map(calc_erfinv);
  }
  Vectorized<double> exp() const {
    return map(std::exp);
  }
  Vectorized<double> exp2() const {
    return map(std::exp2);
  }
  Vectorized<double> expm1() const {
    return map(std::expm1);
  }
  Vectorized<double> exp_u20() const {
    return exp();
  }
  Vectorized<double> fexp_u20() const {
    return exp();
  }
  Vectorized<double> fmod(const Vectorized<double>& q) const {
    return map2(q, std::fmod);
  }
  Vectorized<double> hypot(const Vectorized<double>& b) const {
    return map2(b, std::hypot);
  }
  Vectorized<double> i0() const {
    return map(calc_i0);
  }
  Vectorized<double> i0e() const {
    return map(calc_i0e);
  }
  Vectorized<double> digamma() const {
    return map(calc_digamma);
  }
  Vectorized<double> igamma(const Vectorized<double>& x) const {
    return map2(x, calc_igamma);
  }
  Vectorized<double> igammac(const Vectorized<double>& x) const {
    return map2(x, calc_igammac);
  }
  Vectorized<double> log() const {
    return map(std::log);
  }
  Vectorized<double> log2() const {
    return map(std::log2);
  }
  Vectorized<double> log10() const {
    return map(std::log10);
  }
  Vectorized<double> log1p() const {
    return map(std::log1p);
  }
  Vectorized<double> sin() const {
    return map(std::sin);
  }
  Vectorized<double> sinh() const {
    return map(std::sinh);
  }
  Vectorized<double> cos() const {
    return map(std::cos);
  }
  Vectorized<double> cosh() const {
    return map(std::cosh);
  }
  Vectorized<double> ceil() const {
    return rvv_ceil_f64(values);
  }
  Vectorized<double> floor() const {
    return rvv_floor_f64(values);
  }
  Vectorized<double> frac() const;
  Vectorized<double> neg() const {
    return rvv_bitcast<vfloat64_rvv>(
        rvv_bitcast<vuint64_rvv>(values) ^
        rvv_splat_u64(0x8000000000000000ULL));
  }
  Vectorized<double> nextafter(const Vectorized<double>& b) const {
    return map2(b, std::nextafter);
  }
  Vectorized<double> round() const {
    return rvv_round_f64(values);
  }
  Vectorized<double> tan() const {
    return map(std::tan);
  }
  Vectorized<double> tanh() const {
    return map(std::tanh);
  }
  Vectorized<double> trunc() const {
    return rvv_trunc_f64(values);
  }
  Vectorized<double> lgamma() const {
    return map(std::lgamma);
  }
  Vectorized<double> sqrt() const {
    return rvv_sqrt_f64(values);
  }
  Vectorized<double> reciprocal() const {
    return rvv_splat_f64(1.0) / values;
  }
  Vectorized<double> rsqrt() const {
    return rvv_splat_f64(1.0) / rvv_sqrt_f64(values);
  }
  Vectorized<double> pow(const Vectorized<double>& b) const {
    return map2(b, std::pow);
  }
  double reduce_add() const {
    vfloat64_rvv v = values;
    v += __builtin_shufflevector(v, v, 2, 3, 0, 1);
    v += __builtin_shufflevector(v, v, 1, 0, 3, 2);
    double res;
    std::memcpy(&res, &v, sizeof(res));
    return res;
  }
  double reduce_max() const {
    vfloat64_rvv v = values;
    v = rvv_max_nan_f64(v, __builtin_shufflevector(v, v, 2, 3, 0, 1));
    v = rvv_max_nan_f64(v, __builtin_shufflevector(v, v, 1, 0, 3, 2));
    double res;
    std::memcpy(&res, &v, sizeof(res));
    return res;
  }
  Vectorized<double> operator==(const Vectorized<double>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values == other.values);
  }
  Vectorized<double> operator!=(const Vectorized<double>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values != other.values);
  }
  Vectorized<double> operator<(const Vectorized<double>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values < other.values);
  }
  Vectorized<double> operator<=(const Vectorized<double>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values <= other.values);
  }
  Vectorized<double> operator>(const Vectorized<double>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values > other.values);
  }
  Vectorized<double> operator>=(const Vectorized<double>& other) const {
    return rvv_bitcast<vfloat64_rvv>(values >= other.values);
  }

  Vectorized<double> eq(const Vectorized<double>& other) const;
  Vectorized<double> ne(const Vectorized<double>& other) const;
  Vectorized<double> lt(const Vectorized<double>& other) const;
  Vectorized<double> le(const Vectorized<double>& other) const;
  Vectorized<double> gt(const Vectorized<double>& other) const;
  Vectorized<double> ge(const Vectorized<double>& other) const;
};

template <>
Vectorized<double> inline operator+(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return vfloat64_rvv(a) + vfloat64_rvv(b);
}

template <>
Vectorized<double> inline operator-(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return vfloat64_rvv(a) - vfloat64_rvv(b);
}

template <>
Vectorized<double> inline operator*(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return vfloat64_rvv(a) * vfloat64_rvv(b);
}

template <>
Vectorized<double> inline operator/(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return vfloat64_rvv(a) / vfloat64_rvv(b);
}

inline Vectorized<double> Vectorized<double>::frac() const {
  return *this - this->trunc();
}

template <>
Vectorized<double> inline maximum(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return rvv_max_nan_f64(a, b);
}

template <>
Vectorized<double> inline minimum(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return rvv_min_nan_f64(a, b);
}

template <>
Vectorized<double> inline clamp(
    const Vectorized<double>& a,
    const Vectorized<double>& min,
    const Vectorized<double>& max) {
  vfloat64_rvv va = a;
  vfloat64_rvv vmin = min;
  vfloat64_rvv vmax = max;
  vfloat64_rvv lo = (vmin > va) ? vmin : va;
  return (vmax < lo) ? vmax : lo;
}

template <>
Vectorized<double> inline clamp_min(
    const Vectorized<double>& a,
    const Vectorized<double>& min) {
  vfloat64_rvv va = a;
  vfloat64_rvv vmin = min;
  return (vmin > va) ? vmin : va;
}

template <>
Vectorized<double> inline clamp_max(
    const Vectorized<double>& a,
    const Vectorized<double>& max) {
  vfloat64_rvv va = a;
  vfloat64_rvv vmax = max;
  return (vmax < va) ? vmax : va;
}

template <>
Vectorized<double> inline operator&(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(a)) &
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(b)));
}

template <>
Vectorized<double> inline operator|(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(a)) |
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(b)));
}

template <>
Vectorized<double> inline operator^(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return rvv_bitcast<vfloat64_rvv>(
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(a)) ^
      rvv_bitcast<vuint64_rvv>(vfloat64_rvv(b)));
}

inline Vectorized<double> Vectorized<double>::eq(
    const Vectorized<double>& other) const {
  return (*this == other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::ne(
    const Vectorized<double>& other) const {
  return (*this != other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::gt(
    const Vectorized<double>& other) const {
  return (*this > other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::ge(
    const Vectorized<double>& other) const {
  return (*this >= other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::lt(
    const Vectorized<double>& other) const {
  return (*this < other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::le(
    const Vectorized<double>& other) const {
  return (*this <= other) & Vectorized<double>(1.0);
}

template <>
inline void convert(const double* src, double* dst, int64_t n) {
  int64_t i = 0;
  for (; i <= n - Vectorized<double>::size(); i += Vectorized<double>::size()) {
    Vectorized<double>::loadu(src + i).store(dst + i);
  }
  for (; i < n; ++i) {
    dst[i] = src[i];
  }
}

template <>
Vectorized<double> inline fmadd(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return rvv_fma_f64(a, b, c);
}

template <>
Vectorized<double> inline fnmadd(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return rvv_fnma_f64(a, b, c);
}

template <>
Vectorized<double> inline fmsub(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return rvv_fms_f64(a, b, c);
}

template <>
Vectorized<double> inline fnmsub(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return rvv_fnms_f64(a, b, c);
}

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
