#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/native/ReduceOps.h>
#include <ATen/native/ReduceAllOps.h>
#include <ATen/native/ReduceOpsUtils.h>

#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>

#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/cpu/zmath.h>
#include <c10/util/irange.h>
#include <cstddef>
#include <cstdint>
#include <functional>

#if (defined(CPU_CAPABILITY_RVV) || !defined(HAVE_RVV_CPU_DEFINITION)) && \
    defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#include <riscv_vector.h>
#endif

namespace at::native {
namespace {

using namespace vec;

template <typename scalar_t, typename func_t, typename vec_func_t>
inline void reduce_all_impl_vec(
    Tensor& output,
    const Tensor& input,
    const scalar_t ident_v,
    func_t op,
    vec_func_t vop) {
  using Vec = Vectorized<opmath_type<scalar_t>>;
  const int64_t input_numel = input.numel();
  auto input_data = input.const_data_ptr<scalar_t>();
  // NOTE: parallel_reduce not support bool type
  scalar_t result = at::parallel_reduce(0, input_numel, internal::GRAIN_SIZE, ident_v,
    [&](int64_t start, int64_t end, const scalar_t /*ident*/) -> scalar_t {
      scalar_t partial_out = vec::reduce_all<scalar_t>(
        [=](Vec x, Vec y) { return vop(x, y); },
        input_data + start,
        end - start);
      return partial_out;
    }, op);
  output.fill_(result);
}

// For operation not support in avx/avx2
template <typename scalar_t, typename func_t>
inline void reduce_all_impl(
    Tensor& output,
    const Tensor& input,
    const scalar_t ident_v,
    func_t op) {
  const int64_t input_numel = input.numel();
  auto input_data = input.const_data_ptr<scalar_t>();
  scalar_t result = at::parallel_reduce(0, input_numel, internal::GRAIN_SIZE, ident_v,
    [&](int64_t start, int64_t end, const scalar_t ident) -> scalar_t {
      scalar_t partial_out = ident;
      for (const auto i : c10::irange(start, end)) {
         partial_out = op(partial_out, input_data[i]);
      }
      return partial_out;
    }, op);
  output.fill_(result);
}

constexpr int64_t kBoolReduceChunk = 256;

template <bool is_min>
unsigned char reduce_bool_span(const unsigned char* data, int64_t len) {
  unsigned char result = is_min ? 1 : 0;
  for (int64_t offset = 0; offset < len; offset += kBoolReduceChunk) {
    const int64_t chunk = std::min<int64_t>(kBoolReduceChunk, len - offset);
    const unsigned char* ptr = data + offset;
    unsigned char block = is_min ? 1 : 0;
    // Byte min/max permits SIMD auto-vectorization within each chunk and
    // treats non-canonical nonzero bytes as true.
    for (const auto i : c10::irange(chunk)) {
      block = is_min ? std::min(block, ptr[i]) : std::max(block, ptr[i]);
    }
    if constexpr (is_min) {
      if (block == 0) {
        return 0;
      }
    } else {
      if (block != 0) {
        return 1;
      }
    }
    result = is_min ? std::min(result, block) : std::max(result, block);
  }
  return result != 0 ? 1 : 0;
}

template <bool is_min>
bool reduce_all_bool(const Tensor& input) {
  auto contig = input.expect_contiguous();
  const int64_t numel = contig->numel();
  if (numel == 0) {
    return is_min;
  }
  const auto* data =
      reinterpret_cast<const unsigned char*>(contig->const_data_ptr<bool>());
  const unsigned char ident = is_min ? 1 : 0;
  const unsigned char result = at::parallel_reduce(
      0,
      numel,
      internal::GRAIN_SIZE,
      ident,
      [&](int64_t start, int64_t end, unsigned char /*ident*/)
          -> unsigned char {
        return reduce_bool_span<is_min>(data + start, end - start);
      },
      [](unsigned char a, unsigned char b) -> unsigned char {
        return is_min ? std::min(a, b) : std::max(a, b);
      });
  return result != 0;
}

int64_t count_nonzero_bool_span(const uint8_t* ptr, int64_t n) {
#if (defined(CPU_CAPABILITY_RVV) || !defined(HAVE_RVV_CPU_DEFINITION)) && \
    defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
  int64_t count = 0;
  int64_t i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(n - i));
    vuint8m8_t v = __riscv_vle8_v_u8m8(ptr + i, vl);
    vbool1_t nz = __riscv_vmsne_vx_u8m8_b1(v, 0, vl);
    count += static_cast<int64_t>(__riscv_vcpop_m_b1(nz, vl));
    i += static_cast<int64_t>(vl);
  }
  return count;
#else
  int64_t c0 = 0;
  int64_t c1 = 0;
  int64_t c2 = 0;
  int64_t c3 = 0;
  int64_t i = 0;
  for (; i <= n - 4; i += 4) {
    c0 += (ptr[i] != 0);
    c1 += (ptr[i + 1] != 0);
    c2 += (ptr[i + 2] != 0);
    c3 += (ptr[i + 3] != 0);
  }
  for (; i < n; ++i) {
    c0 += (ptr[i] != 0);
  }
  return c0 + c1 + c2 + c3;
#endif
}

int64_t count_nonzero_bool_strided(
    const uint8_t* ptr,
    int64_t stride,
    int64_t n) {
  if (n <= 0) {
    return 0;
  }
  if (stride == 1) {
    return count_nonzero_bool_span(ptr, n);
  }
  if (stride == 0) {
    return (*ptr != 0) ? n : 0;
  }
#if (defined(CPU_CAPABILITY_RVV) || !defined(HAVE_RVV_CPU_DEFINITION)) && \
    defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
  int64_t count = 0;
  int64_t i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(n - i));
    vuint8m8_t v = __riscv_vlse8_v_u8m8(
        ptr + i * stride, static_cast<ptrdiff_t>(stride), vl);
    vbool1_t nz = __riscv_vmsne_vx_u8m8_b1(v, 0, vl);
    count += static_cast<int64_t>(__riscv_vcpop_m_b1(nz, vl));
    i += static_cast<int64_t>(vl);
  }
  return count;
#else
  int64_t count = 0;
  for (int64_t i = 0; i < n; ++i) {
    count += (ptr[i * stride] != 0);
  }
  return count;
#endif
}

int64_t sum_bool_all_kernel(const Tensor& input) {
  const int64_t numel = input.numel();
  if (numel <= 0) {
    return 0;
  }
  if (input.is_non_overlapping_and_dense()) {
    const auto* data =
        reinterpret_cast<const uint8_t*>(input.const_data_ptr<bool>());
    return at::parallel_reduce(
        0,
        numel,
        internal::GRAIN_SIZE,
        int64_t{0},
        [=](int64_t start, int64_t end, int64_t /*ident*/) -> int64_t {
          return count_nonzero_bool_span(data + start, end - start);
        },
        std::plus<>{});
  }
  const TensorIterator iter =
      TensorIteratorConfig().add_const_input(input).build();
  return at::parallel_reduce(
      0,
      iter.numel(),
      internal::GRAIN_SIZE,
      int64_t{0},
      [&iter](int64_t start, int64_t end, int64_t /*ident*/) -> int64_t {
        int64_t partial = 0;
        iter.serial_for_each(
            [&partial](
                char** data,
                const int64_t* strides,
                int64_t size0,
                int64_t size1) {
              const auto* ptr = reinterpret_cast<const uint8_t*>(data[0]);
              for (int64_t outer = 0; outer < size1; ++outer) {
                partial += count_nonzero_bool_strided(ptr, strides[0], size0);
                ptr += strides[1];
              }
            },
            {start, end});
        return partial;
      },
      std::plus<>{});
}

void min_all_kernel_impl(Tensor& result, const Tensor& input) {
  if (input.scalar_type() == ScalarType::Bool) {
    result.fill_(reduce_all_bool<true>(input));
  } else if(input.scalar_type() == ScalarType::Long) {
    // for int64_t, vectorized implementation have performance issue,
    // just use scalar path
    reduce_all_impl<int64_t>(result, input, upper_bound<int64_t>(),
      [=](int64_t a, int64_t b) -> int64_t { return min_impl(a, b); });
  } else {
    AT_DISPATCH_ALL_TYPES_AND2(kHalf, kBFloat16, input.scalar_type(), "min_all", [&] {
      using Vec = Vectorized<opmath_type<scalar_t>>;
      reduce_all_impl_vec<scalar_t>(result, input, upper_bound<scalar_t>(),
        [=] (scalar_t a , scalar_t b) -> scalar_t { return min_impl(a, b); },
        [=](Vec a, Vec b) -> Vec { return minimum(a, b); });
    });
  }
}

void max_all_kernel_impl(Tensor& result, const Tensor& input) {
  if (input.scalar_type() == ScalarType::Bool) {
    result.fill_(reduce_all_bool<false>(input));
  } else if (input.scalar_type() == ScalarType::Long) {
    // for int64_t, vectorized implementation have performance issue,
    // just use scalar path
    reduce_all_impl<int64_t>(result, input, lower_bound<int64_t>(),
      [=](int64_t a, int64_t b) -> int64_t { return max_impl(a, b); });
  } else {
    AT_DISPATCH_ALL_TYPES_AND2(kHalf, kBFloat16, input.scalar_type(), "max_all", [&] {
      using Vec = Vectorized<opmath_type<scalar_t>>;
      reduce_all_impl_vec<scalar_t>(result, input, lower_bound<scalar_t>(),
        [=] (scalar_t a , scalar_t b) -> scalar_t { return max_impl(a, b); },
        [=](Vec a, Vec b) -> Vec { return maximum(a, b); });
    });
  }
}

// For operation not support in avx/avx2
template <typename scalar_t, typename func_t1, typename func_t2>
inline void reduce_all_impl_two_outputs(
    Tensor& output1,
    Tensor& output2,
    const Tensor& input,
    const std::pair<scalar_t, scalar_t>& ident_v,
    func_t1 reduce_chunk_func,
    func_t2 reduce_acc_func) {
  using scalar_t_pair = std::pair<scalar_t, scalar_t>;
  const int64_t input_numel = input.numel();
  auto input_data = input.const_data_ptr<scalar_t>();
  scalar_t_pair result = at::parallel_reduce(0, input_numel, internal::GRAIN_SIZE, ident_v,
    [&](int64_t start, int64_t end, const scalar_t_pair& ident) -> scalar_t_pair {
      scalar_t_pair partial_out(ident);
      for (const auto i : c10::irange(start, end)) {
         partial_out = reduce_chunk_func(partial_out, input_data[i]);
      }
      return partial_out;
    },
    reduce_acc_func
  );
  output1.fill_(result.first);
  output2.fill_(result.second);
}

template <typename scalar_t, typename func_t, typename vec_func_t1, typename vec_func_t2>
inline void reduce_all_impl_vec_two_outputs(
    Tensor& output1,
    Tensor& output2,
    const Tensor& input,
    const std::pair<scalar_t, scalar_t>& ident_v,
    func_t reduce_acc_func,
    vec_func_t1 reduce_chunk_func1,
    vec_func_t2 reduce_chunk_func2) {
  using Vec = Vectorized<opmath_type<scalar_t>>;
  using scalar_t_pair = std::pair<scalar_t, scalar_t>;
  const int64_t input_numel = input.numel();
  auto input_data = input.const_data_ptr<scalar_t>();
  // NOTE: parallel_reduce not support bool type
  std::pair<scalar_t, scalar_t> result = at::parallel_reduce(0, input_numel, internal::GRAIN_SIZE, ident_v,
    [&](int64_t start, int64_t end, const scalar_t_pair& /* ident */) -> scalar_t_pair {
    scalar_t_pair partial_out = vec::reduce2_all<scalar_t>(
        [=](Vec x, Vec y) { return reduce_chunk_func1(x, y); },
        [=](Vec x, Vec y) { return reduce_chunk_func2(x, y); },
        input_data + start,
        end - start);
      return partial_out;
    },
    reduce_acc_func
  );
  output1.fill_(result.first);
  output2.fill_(result.second);
}

void aminmax_allreduce_kernel(
    const Tensor& input,
    Tensor& min_result,
    Tensor& max_result) {
  if (input.scalar_type() == ScalarType::Bool) {
    using byte_pair = std::pair<unsigned char, unsigned char>;
    auto contig = input.expect_contiguous();
    const int64_t numel = contig->numel();
    const auto* data =
        reinterpret_cast<const unsigned char*>(contig->const_data_ptr<bool>());
    const byte_pair result = at::parallel_reduce(
        0,
        numel,
        internal::GRAIN_SIZE,
        byte_pair(1, 0),
        [&](int64_t start, int64_t end, const byte_pair& ident) -> byte_pair {
          unsigned char min_val = ident.first;
          unsigned char max_val = ident.second;
          for (int64_t offset = start; offset < end;
               offset += kBoolReduceChunk) {
            const int64_t chunk =
                std::min<int64_t>(kBoolReduceChunk, end - offset);
            const unsigned char* ptr = data + offset;
            unsigned char block_min = 1;
            unsigned char block_max = 0;
            for (const auto i : c10::irange(chunk)) {
              block_min = std::min(block_min, ptr[i]);
              block_max = std::max(block_max, ptr[i]);
            }
            min_val = std::min(min_val, block_min);
            max_val = std::max(max_val, block_max);
            if (min_val == 0 && max_val != 0) {
              return byte_pair(0, 1);
            }
          }
          return byte_pair(min_val, max_val);
        },
        [](const byte_pair& a, const byte_pair& b) -> byte_pair {
          return byte_pair(
              std::min(a.first, b.first), std::max(a.second, b.second));
        });
    min_result.fill_(result.first != 0);
    max_result.fill_(result.second != 0);
  } else if (input.scalar_type() == ScalarType::Long) {
    // for int64_t, vectorized implementation have performance issue,
    // just use scalar path
    using int64_t_pair = std::pair<int64_t, int64_t>;
    reduce_all_impl_two_outputs<int64_t>(min_result, max_result, input,
      int64_t_pair(upper_bound<int64_t>(), lower_bound<int64_t>()),
      // reduce over chunk
      [=](int64_t_pair a, int64_t b) -> int64_t_pair {
        return int64_t_pair(min_impl(a.first, b), max_impl(a.second, b));
      },
      // combine two inputs
      [=](int64_t_pair a, int64_t_pair b) -> int64_t_pair {
        return int64_t_pair(min_impl(a.first, b.first), max_impl(a.second, b.second));
      }
    );
  } else {
    AT_DISPATCH_ALL_TYPES_AND2(kBFloat16, kHalf, input.scalar_type(), "aminmax_cpu", [&] {
      using Vec = Vectorized<opmath_type<scalar_t>>;
      using scalar_t_pair = std::pair<scalar_t, scalar_t>;
      reduce_all_impl_vec_two_outputs<scalar_t>(
        min_result,
        max_result,
        input,
        scalar_t_pair(upper_bound<scalar_t>(), lower_bound<scalar_t>()),
        [=] (scalar_t_pair a , scalar_t_pair b) -> scalar_t_pair {
          return scalar_t_pair(
            min_impl(a.first, b.first), max_impl(a.second, b.second));
        },
        [=](Vec a, Vec b) -> Vec { return minimum(a, b); },
        [=](Vec a, Vec b) -> Vec { return maximum(a, b); }
      );
    });
  }
}

} // namespace

REGISTER_DISPATCH(min_all_stub, &min_all_kernel_impl)
REGISTER_DISPATCH(max_all_stub, &max_all_kernel_impl)
REGISTER_DISPATCH(aminmax_allreduce_stub, &aminmax_allreduce_kernel)
REGISTER_DISPATCH(sum_bool_all_stub, &sum_bool_all_kernel)

} // namespace at::native
