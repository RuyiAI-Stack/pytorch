#include <ATen/cpu/Utils.h>
#if !defined(__s390x__ ) && !defined(__powerpc__)
#include <cpuinfo.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__riscv) && (__riscv_xlen == 64)
#include <cctype>
#include <cstdint>
#include <fstream>
#include <string_view>
#include <sys/auxv.h>
#endif
#endif

namespace at::cpu {

static constexpr const char* get_cpu_architecture() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#elif defined(__powerpc64__) || defined(__PPC64__)
  return "ppc64";
#elif defined(__s390x__)
  return "s390x";
#elif defined(__riscv) && (__riscv_xlen == 64)
  return "riscv64";
#else
  return "unknown";
#endif
}

std::unordered_map<std::string, c10::IValue> get_cpu_capabilities() {
  std::unordered_map<std::string, c10::IValue> capabilities;

  capabilities["architecture"] = std::string(get_cpu_architecture());
#if defined(__linux__) && defined(__riscv) && (__riscv_xlen == 64)
  const bool has_rvv = is_rvv_supported();
  capabilities["rvv"] = has_rvv;
  if (has_rvv) {
    unsigned long vlenb = 0;
    // Read unprivileged CSR vlenb (0xC22) via base Zicsr encoding so this
    // compiles even when ATen itself is built with -march=rv64gc.
    __asm__("csrr %0, 0xc22" : "=r"(vlenb));
    capabilities["rvv_max_length"] = static_cast<int64_t>(vlenb * 8);
  }
#endif

#if !defined(__s390x__) && !defined(__powerpc__)
  if (!cpuinfo_initialize()) {
    return capabilities;
  }

  auto get_cache_size = [](int level) -> int64_t {
    const auto processors = cpuinfo_get_processors();
    if (!processors) {
      return 0;
    }
    const struct cpuinfo_cache* cache = nullptr;
    switch (level) {
      case 1:
        cache = processors[0].cache.l1d;
        break;
      case 2:
        cache = processors[0].cache.l2;
        break;
      default:
        TORCH_CHECK(false, "Unsupported cache level");
    }
    return cache ? static_cast<int64_t>(cache->size) : 0;
  };

  const auto packages = cpuinfo_get_packages();
  if (packages && cpuinfo_get_packages_count() > 0) {
    capabilities["cpu_name"] = std::string(packages[0].name);
  }

  capabilities["num_sockets"] =
      static_cast<int64_t>(cpuinfo_get_packages_count());
  capabilities["num_physical_cores"] =
      static_cast<int64_t>(cpuinfo_get_cores_count());
  capabilities["num_logical_cores"] =
      static_cast<int64_t>(cpuinfo_get_processors_count());

  capabilities["l1d_cache_size"] = get_cache_size(1);
  capabilities["l2_cache_size"] = get_cache_size(2);

#if defined(__x86_64__) || defined(_M_X64)
  // SSE family
  capabilities["sse"] = cpuinfo_has_x86_sse();
  capabilities["sse2"] = cpuinfo_has_x86_sse2();
  capabilities["sse3"] = cpuinfo_has_x86_sse3();
  capabilities["ssse3"] = cpuinfo_has_x86_ssse3();
  capabilities["sse4_1"] = cpuinfo_has_x86_sse4_1();
  capabilities["sse4_2"] = cpuinfo_has_x86_sse4_2();
  capabilities["sse4a"] = cpuinfo_has_x86_sse4a();

  // AVX family
  capabilities["avx"] = cpuinfo_has_x86_avx();
  capabilities["avx2"] = cpuinfo_has_x86_avx2();
  capabilities["avx_vnni"] = cpuinfo_has_x86_avxvnni();

  // AVX-512 family
  capabilities["avx512_f"] = cpuinfo_has_x86_avx512f();
  capabilities["avx512_cd"] = cpuinfo_has_x86_avx512cd();
  capabilities["avx512_dq"] = cpuinfo_has_x86_avx512dq();
  capabilities["avx512_bw"] = cpuinfo_has_x86_avx512bw();
  capabilities["avx512_vl"] = cpuinfo_has_x86_avx512vl();
  capabilities["avx512_ifma"] = cpuinfo_has_x86_avx512ifma();
  capabilities["avx512_vbmi"] = cpuinfo_has_x86_avx512vbmi();
  capabilities["avx512_vbmi2"] = cpuinfo_has_x86_avx512vbmi2();
  capabilities["avx512_bitalg"] = cpuinfo_has_x86_avx512bitalg();
  capabilities["avx512_vpopcntdq"] = cpuinfo_has_x86_avx512vpopcntdq();
  capabilities["avx512_vnni"] = cpuinfo_has_x86_avx512vnni();
  capabilities["avx512_bf16"] = cpuinfo_has_x86_avx512bf16();
  capabilities["avx512_fp16"] = cpuinfo_has_x86_avx512fp16();
  capabilities["avx512_vp2intersect"] = cpuinfo_has_x86_avx512vp2intersect();
  capabilities["avx512_4vnniw"] = cpuinfo_has_x86_avx512_4vnniw();
  capabilities["avx512_4fmaps"] = cpuinfo_has_x86_avx512_4fmaps();

  // AVX10 family
  capabilities["avx10_1"] = cpuinfo_has_x86_avx10_1();
  capabilities["avx10_2"] = cpuinfo_has_x86_avx10_2();

  // AVX-VNNI-INT variants
  capabilities["avx_vnni_int8"] = cpuinfo_has_x86_avx_vnni_int8();
  capabilities["avx_vnni_int16"] = cpuinfo_has_x86_avx_vnni_int16();
  capabilities["avx_ne_convert"] = cpuinfo_has_x86_avx_ne_convert();

  // AMX (Advanced Matrix Extensions)
  capabilities["amx_bf16"] = cpuinfo_has_x86_amx_bf16();
  capabilities["amx_tile"] = cpuinfo_has_x86_amx_tile();
  capabilities["amx_int8"] = cpuinfo_has_x86_amx_int8();
  capabilities["amx_fp16"] = cpuinfo_has_x86_amx_fp16();

  // FMA
  capabilities["fma3"] = cpuinfo_has_x86_fma3();
  capabilities["fma4"] = cpuinfo_has_x86_fma4();

  // Other useful capabilities
  capabilities["f16c"] = cpuinfo_has_x86_f16c();
  capabilities["bmi"] = cpuinfo_has_x86_bmi();
  capabilities["bmi2"] = cpuinfo_has_x86_bmi2();
  capabilities["popcnt"] = cpuinfo_has_x86_popcnt();
  capabilities["lzcnt"] = cpuinfo_has_x86_lzcnt();
  capabilities["aes"] = cpuinfo_has_x86_aes();
  capabilities["sha"] = cpuinfo_has_x86_sha();
  capabilities["clflush"] = cpuinfo_isa.clflush;
  capabilities["clflushopt"] = cpuinfo_isa.clflushopt;
  capabilities["clwb"] = cpuinfo_has_x86_clwb();
#endif

  // ARM64 specific capabilities
#if defined(__aarch64__) || defined(_M_ARM64)
  capabilities["neon"] = cpuinfo_has_arm_neon();
  capabilities["fp16_arith"] = cpuinfo_has_arm_fp16_arith();
  capabilities["bf16"] = cpuinfo_has_arm_bf16();
  capabilities["i8mm"] = cpuinfo_has_arm_i8mm();
  capabilities["dot"] = cpuinfo_has_arm_neon_dot();
  capabilities["sve"] = cpuinfo_has_arm_sve();
  capabilities["sve2"] = cpuinfo_has_arm_sve2();
  capabilities["sve_bf16"] = cpuinfo_has_arm_sve_bf16();
  capabilities["sme"] = cpuinfo_has_arm_sme();
  capabilities["sme2"] = cpuinfo_has_arm_sme2();
  capabilities["atomics"] = cpuinfo_has_arm_atomics();
  capabilities["fhm"] = cpuinfo_has_arm_fhm();
  capabilities["rdm"] = cpuinfo_has_arm_neon_rdm();
  capabilities["crc32"] = cpuinfo_has_arm_crc32();
  capabilities["aes"] = cpuinfo_has_arm_aes();
  capabilities["sha1"] = cpuinfo_has_arm_sha1();
  capabilities["sha2"] = cpuinfo_has_arm_sha2();
  capabilities["pmull"] = cpuinfo_has_arm_pmull();
  if (cpuinfo_has_arm_sve()) {
    capabilities["sve_max_length"] =
        static_cast<int64_t>(cpuinfo_get_max_arm_sve_length());
  }
  if (cpuinfo_has_arm_sme()) {
    capabilities["sme_max_length"] =
        static_cast<int64_t>(cpuinfo_get_max_arm_sme_length());
  }
#endif

#elif defined(__s390x__)
#if defined(_SC_LEVEL1_DCACHE_SIZE)
  {
    auto value = sysconf(_SC_LEVEL1_DCACHE_SIZE);
    capabilities["l1d_cache_size"] = static_cast<int64_t>((value > 0) ? value : 0);
  }
#endif // !defined(_SC_LEVEL1_DCACHE_SIZE)

#if defined(_SC_LEVEL2_CACHE_SIZE)
  {
    auto value = sysconf(_SC_LEVEL2_CACHE_SIZE);
    capabilities["l2_cache_size"] = static_cast<int64_t>((value > 0) ? value : 0);
  }
#endif // !defined(_SC_LEVEL2_CACHE_SIZE)
#endif // !defined(__powerpc__)

  return capabilities;
}

bool is_avx512_vnni_supported() {
#if !defined(__s390x__) && !defined(__powerpc__)
  return cpuinfo_initialize() && cpuinfo_has_x86_avx512vnni();
#else
  return false;
#endif
}

#if defined(__linux__) && defined(__riscv) && (__riscv_xlen == 64)
namespace {

struct RiscvHwprobePair {
  int64_t key;
  uint64_t value;
};

bool isa_line_has_ratified_rvv(std::string_view isa) {
  while (!isa.empty() && (isa.front() == ' ' || isa.front() == '\t')) {
    isa.remove_prefix(1);
  }
  while (!isa.empty() &&
         (isa.back() == ' ' || isa.back() == '\t' || isa.back() == '\r' ||
          isa.back() == '\n')) {
    isa.remove_suffix(1);
  }
  if (isa.empty()) {
    return false;
  }

  size_t pos = 0;
  size_t tok_idx = 0;
  while (pos <= isa.size()) {
    const size_t next = isa.find('_', pos);
    const std::string_view tok = (next == std::string_view::npos)
        ? isa.substr(pos)
        : isa.substr(pos, next - pos);
    if (tok_idx == 0) {
      // Ratified RISC-V profiles >= 23 (e.g. rva23u64, rva23s64, rvb23u64)
      // mandate RVV 1.0 without listing single-letter 'v' in the base token.
      if (tok.size() >= 7 && (tok[0] == 'r' || tok[0] == 'R') &&
          (tok[1] == 'v' || tok[1] == 'V') &&
          (tok[2] == 'a' || tok[2] == 'A' || tok[2] == 'b' || tok[2] == 'B')) {
        size_t idx = 3;
        size_t profile_ver = 0;
        while (idx < tok.size() && tok[idx] >= '0' && tok[idx] <= '9') {
          profile_ver = profile_ver * 10 + static_cast<size_t>(tok[idx] - '0');
          ++idx;
        }
        if (idx > 3 && idx + 3 == tok.size() &&
            (tok[idx] == 'u' || tok[idx] == 'U' || tok[idx] == 's' ||
             tok[idx] == 'S') &&
            tok.substr(idx + 1, 2) == "64" && profile_ver >= 23) {
          return true;
        }
      }
      if (tok.size() >= 4 &&
          (tok.substr(0, 4) == "rv64" || tok.substr(0, 4) == "RV64")) {
        for (size_t i = 4; i < tok.size(); ++i) {
          const char c = static_cast<char>(
              std::tolower(static_cast<unsigned char>(tok[i])));
          if (c == 'z' || c == 's' || c == 'x') {
            break;
          }
          if (c == 'v') {
            // Reject pre-1.0 draft vector strings such as "rv64imafdcv0p7" or
            // "rv64gcv0", while accepting "rv64gcv", "rv64gcv1", "rv64gcv1p0".
            size_t j = i + 1;
            if (j < tok.size() && tok[j] >= '0' && tok[j] <= '9') {
              size_t major = 0;
              while (j < tok.size() && tok[j] >= '0' && tok[j] <= '9') {
                major = major * 10 + static_cast<size_t>(tok[j] - '0');
                ++j;
              }
              return major >= 1;
            }
            return true;
          }
        }
      }
    } else if (!tok.empty()) {
      const char c0 = static_cast<char>(
          std::tolower(static_cast<unsigned char>(tok.front())));
      if (c0 == 'v') {
        if (tok.size() == 1) {
          return true;
        }
        size_t i = 1;
        size_t major = 0;
        bool has_major = false;
        while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
          major = major * 10 + static_cast<size_t>(tok[i] - '0');
          has_major = true;
          ++i;
        }
        if (has_major && i == tok.size()) {
          return major >= 1;
        }
        if (has_major && i + 1 < tok.size() &&
            (tok[i] == 'p' || tok[i] == 'P')) {
          ++i;
          bool has_minor = false;
          while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
            has_minor = true;
            ++i;
          }
          if (has_minor && i == tok.size()) {
            return major >= 1;
          }
        }
      }
    }
    if (next == std::string_view::npos) {
      break;
    }
    pos = next + 1;
    ++tok_idx;
  }
  return false;
}

bool detect_rvv_1_0() {
#ifdef __NR_riscv_hwprobe
  constexpr long kNrRiscvHwprobe = __NR_riscv_hwprobe;
#else
  constexpr long kNrRiscvHwprobe = 258;
#endif
  constexpr int64_t kRiscvHwprobeKeyImaExt0 = 4;
  constexpr uint64_t kRiscvHwprobeImaV = 1ULL << 2;

  // Prefer Linux 6.5+ riscv_hwprobe across all online CPUs: mainline kernels
  // set RISCV_HWPROBE_IMA_V strictly for ratified RVV 1.0, avoiding false
  // positives on vendor 5.10/5.15 BSP kernels that set AT_HWCAP 'V' for draft
  // RVV 0.7.1 (e.g. SG2042 / TH1520 / D1).
  RiscvHwprobePair pair{kRiscvHwprobeKeyImaExt0, 0};
  if (syscall(
          kNrRiscvHwprobe,
          &pair,
          size_t{1},
          size_t{0},
          static_cast<unsigned long*>(nullptr),
          0U) == 0 &&
      pair.key == kRiscvHwprobeKeyImaExt0) {
    return (pair.value & kRiscvHwprobeImaV) != 0;
  }

  constexpr unsigned long kRiscvHwcapIsaV = 1UL << ('V' - 'A');
  if ((getauxval(AT_HWCAP) & kRiscvHwcapIsaV) == 0) {
    return false;
  }

  // Fallback when riscv_hwprobe is unavailable (e.g. older QEMU user-mode or
  // pre-6.5 kernels): reject if /proc/cpuinfo reports any RISC-V hart without
  // ratified RVV 1.0 (such as "v0p7").
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    std::string_view sv(line);
    const size_t colon = sv.find(':');
    if (colon == std::string_view::npos) {
      continue;
    }
    std::string_view key = sv.substr(0, colon);
    while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) {
      key.remove_suffix(1);
    }
    if (key == "isa" || key == "hart isa") {
      std::string_view val = sv.substr(colon + 1);
      while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
        val.remove_prefix(1);
      }
      if (val.size() >= 2 &&
          (val.substr(0, 2) == "rv" || val.substr(0, 2) == "RV") &&
          !isa_line_has_ratified_rvv(val)) {
        return false;
      }
    }
  }

  // Confirm RVV 1.0 vsetvli accepts vta/vma (zimm=0x0c0: e8, m1, ta, ma)
  // without setting vill (sign bit of vtype; RVV 0.7.1 treats bits [7:6] as
  // reserved and sets vill=1). Use rd=t0 (x5), rs1=x0 so vsetvli sets vl=VLMAX
  // unconditionally; rd=x0, rs1=x0 would require preserving VLMAX and set
  // vill=1 on a fresh thread whose initial vtype has vill=1 (RVV 1.0 §6.2).
  long vtype = -1;
  __asm__ volatile(
      ".word 0x0c0072d7\n\t" // vsetvli t0, zero, e8, m1, ta, ma
      "csrr %0, 0xc21"
      : "=r"(vtype)
      :
      : "t0"
#if defined(__riscv_vector) || defined(__riscv_v)
        ,
        "vl",
        "vtype"
#endif
  );
  return vtype >= 0;
}

} // namespace
#endif

bool is_rvv_supported() {
#if defined(__linux__) && defined(__riscv) && (__riscv_xlen == 64)
  static const bool supported = detect_rvv_1_0();
  return supported;
#else
  return false;
#endif
}

static bool is_amx_tile_supported() {
#if !defined(__s390x__) && !defined(__powerpc__)
  return cpuinfo_initialize() && cpuinfo_has_x86_amx_tile();
#else
  return false;
#endif
}

bool init_amx() {
  if (!is_amx_tile_supported()) {
    return false;
  }

#if defined(__linux__) && !defined(__ANDROID__) && defined(__x86_64__)
#define XFEATURE_XTILECFG 17
#define XFEATURE_XTILEDATA 18
#define XFEATURE_MASK_XTILECFG (1 << XFEATURE_XTILECFG)
#define XFEATURE_MASK_XTILEDATA (1 << XFEATURE_XTILEDATA)
#define XFEATURE_MASK_XTILE (XFEATURE_MASK_XTILECFG | XFEATURE_MASK_XTILEDATA)

#define ARCH_GET_XCOMP_PERM 0x1022
#define ARCH_REQ_XCOMP_PERM 0x1023

  unsigned long bitmask = 0;
  // Request permission to use AMX instructions
  long rc = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
  if (rc) {
      return false;
  }
  // Check if the system supports AMX instructions
  rc = syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
  if (rc) {
      return false;
  }
  if (bitmask & XFEATURE_MASK_XTILE) {
      return true;
  }
  return false;
#else
  return true;
#endif
}

} // namespace at::cpu
