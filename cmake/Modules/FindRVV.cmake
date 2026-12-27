# Check RISC-V Vector (RVV) extension availability for compile-time support.
# Gate probes to 64-bit RISC-V native or cross-compilation builds so non-RISC-V
# and 32-bit RISC-V Linux configures do not spawn unnecessary try-compiles.
if(CMAKE_SYSTEM_NAME MATCHES "Linux" AND
   (NOT CMAKE_SIZEOF_VOID_P OR CMAKE_SIZEOF_VOID_P EQUAL 8) AND
   ((CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv" AND
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv32") OR
    CMAKE_CXX_COMPILER_TARGET MATCHES "^riscv64" OR
    CMAKE_CXX_COMPILER MATCHES "riscv64" OR
    (NOT CMAKE_SYSTEM_PROCESSOR AND
     CMAKE_CXX_COMPILER MATCHES "riscv" AND
     NOT CMAKE_CXX_COMPILER MATCHES "riscv32")))
  include(CheckCXXSourceCompiles)
  message("-- <FindRVV>")

  # Require RVV intrinsics v0.12 or newer (__riscv_v_intrinsic >= 12000),
  # matching ATen's RVV kernel guards and oneDNN's RVV detection.
  set(RVV_CODE "
    #if !defined(__riscv) || !defined(__riscv_v)
    #error \"RISC-V vector extension (RVV) is not enabled\"
    #endif
    #if !defined(__riscv_v_intrinsic) || __riscv_v_intrinsic < 12000
    #error \"RISC-V V intrinsics v0.12 or newer is required\"
    #endif
    #include <riscv_vector.h>
    int main() {
      size_t vl = __riscv_vsetvl_e32m1(4);
      float a[4] = {1.f, 2.f, 3.f, 4.f};
      float b[4] = {5.f, 6.f, 7.f, 8.f};
      float c[4] = {0.f};
      vfloat32m1_t va = __riscv_vle32_v_f32m1(a, vl);
      vfloat32m1_t vb = __riscv_vle32_v_f32m1(b, vl);
      vfloat32m1_t vc = __riscv_vfadd_vv_f32m1(va, vb, vl);
      __riscv_vse32_v_f32m1(c, vc, vl);
      return (c[0] == 6.0f) ? 0 : -1;
    }
  ")

  # First check if user-supplied CXXFLAGS already enable RVV (e.g. tuned zvl).
  # Even when CXX_RVV_FLAGS is empty, CXX_RVV_FOUND remains TRUE so Codegen.cmake
  # builds the CPU_CAPABILITY_RVV dispatch unit (activating ATen/cpu/vec/rvv/).
  check_cxx_source_compiles("${RVV_CODE}" COMPILE_OUT_RVV_DEFAULT)
  if(COMPILE_OUT_RVV_DEFAULT)
    message("-- RVV already enabled by compiler flags.")
    set(CXX_RVV_FOUND TRUE)
    set(CXX_RVV_FLAGS "")
  else()
    set(RVV_TEST_FLAGS "-march=rv64gcv")
    set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} ${RVV_TEST_FLAGS}")
    # Compile-only probe so cross-compilation works without executing target binaries.
    check_cxx_source_compiles("${RVV_CODE}" COMPILE_OUT_RVV)
    set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
    if(COMPILE_OUT_RVV)
      message("-- RVV flags were set: ${RVV_TEST_FLAGS}")
      set(CXX_RVV_FOUND TRUE)
      set(CXX_RVV_FLAGS "${RVV_TEST_FLAGS}")
    else()
      message("-- RVV flags were NOT set.")
    endif()
  endif()
  message("-- </FindRVV>")
endif()
