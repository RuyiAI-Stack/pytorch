#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>
#include <ATen/cpu/vec/rvv/vec_float.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

template <
    typename T,
    typename std::enable_if_t<is_reduced_floating_point_v<T>, int> = 0>
__FORCE_INLINE void rvv_cvt_to_fp32(
    vuint16_rvv a,
    vfloat32_rvv& o1,
    vfloat32_rvv& o2);

template <>
__FORCE_INLINE void rvv_cvt_to_fp32<BFloat16>(
    vuint16_rvv a,
    vfloat32_rvv& o1,
    vfloat32_rvv& o2) {
  rvv_cvtbf16_fp32_16(a, o1, o2);
}

template <>
__FORCE_INLINE void rvv_cvt_to_fp32<Half>(
    vuint16_rvv a,
    vfloat32_rvv& o1,
    vfloat32_rvv& o2) {
  rvv_cvtfp16_fp32_16(a, o1, o2);
}

template <
    typename T,
    typename std::enable_if_t<is_reduced_floating_point_v<T>, int> = 0>
__FORCE_INLINE vfloat32_rvv rvv_cvt_to_fp32_half(vuint16x8_rvv a);

template <>
__FORCE_INLINE vfloat32_rvv rvv_cvt_to_fp32_half<BFloat16>(vuint16x8_rvv a) {
  return rvv_cvtbf16_fp32_8(a);
}

template <>
__FORCE_INLINE vfloat32_rvv rvv_cvt_to_fp32_half<Half>(vuint16x8_rvv a) {
  return rvv_cvtfp16_fp32_8(a);
}

template <
    typename T,
    bool is_compare_op = false,
    typename std::enable_if_t<is_reduced_floating_point_v<T>, int> = 0>
__FORCE_INLINE vuint16_rvv rvv_cvt_from_fp32(vfloat32_rvv a, vfloat32_rvv b);

template <>
__FORCE_INLINE vuint16_rvv
rvv_cvt_from_fp32<BFloat16, false>(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_cvtfp32_bf16_16(a, b);
}

template <>
__FORCE_INLINE vuint16_rvv
rvv_cvt_from_fp32<BFloat16, true>(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_merge_compare_result(a, b);
}

template <>
__FORCE_INLINE vuint16_rvv
rvv_cvt_from_fp32<Half, false>(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_cvtfp32_fp16_16(a, b);
}

template <>
__FORCE_INLINE vuint16_rvv
rvv_cvt_from_fp32<Half, true>(vfloat32_rvv a, vfloat32_rvv b) {
  return rvv_merge_compare_result(a, b);
}

template <typename T>
class Vectorized16 {
  static_assert(
      is_reduced_floating_point_v<T>,
      "Support only float16 and bfloat16.");

 protected:
  vuint16_rvv values;

 public:
  using value_type = uint16_t;
  using size_type = int;
  static constexpr size_type size() {
    return 16;
  }
  Vectorized16() : values(rvv_splat_u16(0)) {}
  Vectorized16(vuint16_rvv v) : values(v) {}
  Vectorized16(T val) : values(rvv_splat_u16(val.x)) {}
  Vectorized16(
      T val1,
      T val2,
      T val3,
      T val4,
      T val5,
      T val6,
      T val7,
      T val8,
      T val9,
      T val10,
      T val11,
      T val12,
      T val13,
      T val14,
      T val15,
      T val16)
      : values{
            val1.x,
            val2.x,
            val3.x,
            val4.x,
            val5.x,
            val6.x,
            val7.x,
            val8.x,
            val9.x,
            val10.x,
            val11.x,
            val12.x,
            val13.x,
            val14.x,
            val15.x,
            val16.x} {}
  Vectorized16(const T (&arr)[16]) {
    values = rvv_loadu<vuint16_rvv, uint16_t>(arr, 16);
  }
  operator vuint16_rvv() const {
    return values;
  }
  T& operator[](int idx) = delete;
  const T& operator[](int idx) const = delete;

  int zero_mask() const {
    // Both +0.0 and -0.0 (0x0000 and 0x8000) are zero in FP16 and BF16.
    vint16_rvv cmp = ((values & rvv_splat_u16(0x7fffU)) == rvv_splat_u16(0));
    return rvv_movemask_16(cmp);
  }

  static Vectorized<T> loadu(const void* ptr, int64_t count = size()) {
    return rvv_loadu<vuint16_rvv, uint16_t>(ptr, count);
  }

  void store(void* ptr, int64_t count = size()) const {
    rvv_store<vuint16_rvv, uint16_t>(ptr, values, count);
  }

  template <int64_t mask>
  static Vectorized<T> blend(const Vectorized<T>& a, const Vectorized<T>& b) {
    return rvv_blend_16<static_cast<uint64_t>(mask), vuint16_rvv, vint16_rvv>(
        a.values, b.values);
  }

  static Vectorized<T> blendv(
      const Vectorized<T>& a,
      const Vectorized<T>& b,
      const Vectorized<T>& mask) {
    return rvv_blendv<vuint16_rvv, vint16_rvv>(a.values, b.values, mask.values);
  }

  template <typename step_t>
  static Vectorized<T> arange(
      T base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<T>(
        base,
        base + step,
        base + 2 * step,
        base + 3 * step,
        base + 4 * step,
        base + 5 * step,
        base + 6 * step,
        base + 7 * step,
        base + 8 * step,
        base + 9 * step,
        base + 10 * step,
        base + 11 * step,
        base + 12 * step,
        base + 13 * step,
        base + 14 * step,
        base + 15 * step);
  }

  static Vectorized<T> set(
      const Vectorized<T>& a,
      const Vectorized<T>& b,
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
      case 8:
        return blend<255>(a, b);
      case 9:
        return blend<511>(a, b);
      case 10:
        return blend<1023>(a, b);
      case 11:
        return blend<2047>(a, b);
      case 12:
        return blend<4095>(a, b);
      case 13:
        return blend<8191>(a, b);
      case 14:
        return blend<16383>(a, b);
      case 15:
        return blend<32767>(a, b);
    }
    return (count < 0) ? a : b;
  }

  template <typename Op>
  Vectorized<T> unary_fp32(Op op) const {
    vfloat32_rvv lo, hi;
    rvv_cvt_to_fp32<T>(values, lo, hi);
    Vectorized<float> vlo = op(Vectorized<float>(lo));
    Vectorized<float> vhi = op(Vectorized<float>(hi));
    return rvv_cvt_from_fp32<T>(vlo, vhi);
  }

  template <typename Op>
  Vectorized<T> binary_fp32(const Vectorized16<T>& b, Op op) const {
    vfloat32_rvv a_lo, a_hi, b_lo, b_hi;
    rvv_cvt_to_fp32<T>(values, a_lo, a_hi);
    rvv_cvt_to_fp32<T>(b.values, b_lo, b_hi);
    Vectorized<float> o1 = op(Vectorized<float>(a_lo), Vectorized<float>(b_lo));
    Vectorized<float> o2 = op(Vectorized<float>(a_hi), Vectorized<float>(b_hi));
    return rvv_cvt_from_fp32<T>(o1, o2);
  }

  Vectorized<T> isnan() const {
    vfloat32_rvv lo, hi;
    rvv_cvt_to_fp32<T>(values, lo, hi);
    return rvv_cvt_from_fp32<T, true>(
        Vectorized<float>(lo).isnan(), Vectorized<float>(hi).isnan());
  }

  bool has_inf_nan() const {
    vfloat32_rvv lo, hi;
    rvv_cvt_to_fp32<T>(values, lo, hi);
    return Vectorized<float>(lo).has_inf_nan() ||
        Vectorized<float>(hi).has_inf_nan();
  }

  Vectorized<T> map(T (*const f)(T)) const {
    __at_align__ T tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }

  Vectorized<T> abs() const {
    return values & rvv_splat_u16(0x7fffU);
  }
  Vectorized<T> angle() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.angle(); });
  }
  Vectorized<T> real() const {
    return *this;
  }
  Vectorized<T> imag() const {
    return Vectorized<T>(T(0));
  }
  Vectorized<T> conj() const {
    return *this;
  }
  Vectorized<T> acos() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.acos(); });
  }
  Vectorized<T> acosh() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.acosh(); });
  }
  Vectorized<T> asin() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.asin(); });
  }
  Vectorized<T> asinh() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.asinh(); });
  }
  Vectorized<T> atan() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.atan(); });
  }
  Vectorized<T> atanh() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.atanh(); });
  }
  Vectorized<T> atan2(const Vectorized<T>& b) const {
    return binary_fp32(
        b, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x.atan2(y);
        });
  }
  Vectorized<T> copysign(const Vectorized<T>& sign) const {
    return (values & rvv_splat_u16(0x7fffU)) |
        (sign.values & rvv_splat_u16(0x8000U));
  }
  Vectorized<T> erf() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.erf(); });
  }
  Vectorized<T> erfc() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.erfc(); });
  }
  Vectorized<T> erfinv() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.erfinv(); });
  }
  Vectorized<T> exp() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.exp(); });
  }
  Vectorized<T> exp2() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.exp2(); });
  }
  Vectorized<T> expm1() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.expm1(); });
  }
  Vectorized<T> exp_u20() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.exp_u20(); });
  }
  Vectorized<T> fexp_u20() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.fexp_u20(); });
  }
  Vectorized<T> fmod(const Vectorized<T>& q) const {
    return binary_fp32(
        q, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x.fmod(y);
        });
  }
  Vectorized<T> hypot(const Vectorized<T>& b) const {
    return binary_fp32(
        b, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x.hypot(y);
        });
  }
  Vectorized<T> i0() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.i0(); });
  }
  Vectorized<T> i0e() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.i0e(); });
  }
  Vectorized<T> digamma() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.digamma(); });
  }
  Vectorized<T> igamma(const Vectorized<T>& x) const {
    return binary_fp32(
        x, [](const Vectorized<float>& a, const Vectorized<float>& b) {
          return a.igamma(b);
        });
  }
  Vectorized<T> igammac(const Vectorized<T>& x) const {
    return binary_fp32(
        x, [](const Vectorized<float>& a, const Vectorized<float>& b) {
          return a.igammac(b);
        });
  }
  Vectorized<T> log() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.log(); });
  }
  Vectorized<T> log2() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.log2(); });
  }
  Vectorized<T> log10() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.log10(); });
  }
  Vectorized<T> log1p() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.log1p(); });
  }
  Vectorized<T> sin() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.sin(); });
  }
  Vectorized<T> sinh() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.sinh(); });
  }
  Vectorized<T> cos() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.cos(); });
  }
  Vectorized<T> cosh() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.cosh(); });
  }
  Vectorized<T> ceil() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.ceil(); });
  }
  Vectorized<T> floor() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.floor(); });
  }
  Vectorized<T> neg() const {
    return values ^ rvv_splat_u16(0x8000U);
  }
  Vectorized<T> nextafter(const Vectorized<T>& b) const {
    return binary_fp32(
        b, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x.nextafter(y);
        });
  }
  Vectorized<T> round() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.round(); });
  }
  Vectorized<T> tan() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.tan(); });
  }
  Vectorized<T> tanh() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.tanh(); });
  }
  Vectorized<T> trunc() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.trunc(); });
  }
  Vectorized<T> lgamma() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.lgamma(); });
  }
  Vectorized<T> sqrt() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.sqrt(); });
  }
  Vectorized<T> reciprocal() const {
    return unary_fp32(
        [](const Vectorized<float>& v) { return v.reciprocal(); });
  }
  Vectorized<T> rsqrt() const {
    return unary_fp32([](const Vectorized<float>& v) { return v.rsqrt(); });
  }
  Vectorized<T> pow(const Vectorized<T>& b) const {
    return binary_fp32(
        b, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x.pow(y);
        });
  }

 private:
  template <typename Op, typename VectorizedType>
  Vectorized<T> binary_compare(const VectorizedType& b, Op op) const {
    vfloat32_rvv a_lo, a_hi, b_lo, b_hi;
    rvv_cvt_to_fp32<T>(values, a_lo, a_hi);
    rvv_cvt_to_fp32<T>(b.values, b_lo, b_hi);
    Vectorized<float> o1 = op(Vectorized<float>(a_lo), Vectorized<float>(b_lo));
    Vectorized<float> o2 = op(Vectorized<float>(a_hi), Vectorized<float>(b_hi));
    return rvv_cvt_from_fp32<T, true>(o1, o2);
  }

 public:
  Vectorized<T> operator>(const Vectorized16<T>& other) const {
    return binary_compare(
        other, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x > y;
        });
  }
  Vectorized<T> operator<(const Vectorized16<T>& other) const {
    return binary_compare(
        other, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x < y;
        });
  }
  Vectorized<T> operator>=(const Vectorized16<T>& other) const {
    return binary_compare(
        other, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x >= y;
        });
  }
  Vectorized<T> operator<=(const Vectorized16<T>& other) const {
    return binary_compare(
        other, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x <= y;
        });
  }
  Vectorized<T> operator==(const Vectorized16<T>& other) const {
    return binary_compare(
        other, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x == y;
        });
  }
  Vectorized<T> operator!=(const Vectorized16<T>& other) const {
    return binary_compare(
        other, [](const Vectorized<float>& x, const Vectorized<float>& y) {
          return x != y;
        });
  }
};

template <typename T, typename Op>
__FORCE_INLINE Vectorized<T> rvv_binary_op_as_fp32(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    Op op) {
  vfloat32_rvv a_lo, a_hi, b_lo, b_hi;
  rvv_cvt_to_fp32<T>(vuint16_rvv(a), a_lo, a_hi);
  rvv_cvt_to_fp32<T>(vuint16_rvv(b), b_lo, b_hi);
  vfloat32_rvv o1 = op(a_lo, b_lo);
  vfloat32_rvv o2 = op(a_hi, b_hi);
  return rvv_cvt_from_fp32<T>(o1, o2);
}

#define ATEN_RVV_CONVERT_VECTORIZED_INIT(type, name)                      \
  inline std::tuple<Vectorized<float>, Vectorized<float>>                 \
  convert_##name##_float(const Vectorized<type>& a) {                     \
    vfloat32_rvv o1, o2;                                                  \
    rvv_cvt_to_fp32<type>(vuint16_rvv(a), o1, o2);                        \
    return std::make_tuple(Vectorized<float>(o1), Vectorized<float>(o2)); \
  }                                                                       \
  inline Vectorized<type> convert_float_##name(                           \
      const Vectorized<float>& a, const Vectorized<float>& b) {           \
    return rvv_cvt_from_fp32<type>(vfloat32_rvv(a), vfloat32_rvv(b));     \
  }

#define ATEN_RVV_LOAD_FP32_VECTORIZED_INIT(type, name)                        \
  inline void load_fp32_from_##name(const type* data, Vectorized<float>& o) { \
    __at_align__ uint16_t buf[8];                                             \
    std::memcpy(buf, data, sizeof(buf));                                      \
    vuint16x8_rvv raw = *reinterpret_cast<const vuint16x8_rvv*>(buf);         \
    o = rvv_cvt_to_fp32_half<type>(raw);                                      \
  }                                                                           \
  inline void load_fp32_from_##name(                                          \
      const type* data, Vectorized<float>& o1, Vectorized<float>& o2) {       \
    auto vec = Vectorized<type>::loadu(data);                                 \
    vfloat32_rvv v1, v2;                                                      \
    rvv_cvt_to_fp32<type>(vuint16_rvv(vec), v1, v2);                          \
    o1 = v1;                                                                  \
    o2 = v2;                                                                  \
  }

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
