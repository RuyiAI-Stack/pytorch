import functools
import hashlib
import importlib.util
import logging
import os
import platform
import threading
from collections.abc import Callable
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from triton.backends.compiler import GPUTarget

    import torch
    from torch._dynamo.device_interface import DeviceInterface


log = logging.getLogger(__name__)


_FAILED_TO_MAP_SEGMENT_FROM_SHARED_OBJECT = "failed to map segment from shared object"


def _triton_cache_dir_for_error_message() -> str | None:
    if triton_cache_dir := os.environ.get("TRITON_CACHE_DIR"):
        return triton_cache_dir

    try:
        from triton.runtime.cache import knobs

        return knobs.cache.dir
    except (AttributeError, ImportError):
        return None


def _raise_triton_cache_load_error(exc: BaseException) -> None:
    cache_dir = _triton_cache_dir_for_error_message()
    if "TRITON_CACHE_DIR" in os.environ:
        cache_dir_msg = f" (TRITON_CACHE_DIR={cache_dir})"
    else:
        cache_dir_msg = f" ({cache_dir})" if cache_dir else ""
    raise ImportError(
        f"{exc}. This usually means Triton's cache directory{cache_dir_msg} is on "
        "a filesystem mounted with noexec, so the dynamic loader cannot map "
        "generated shared objects. Set TRITON_CACHE_DIR to a directory on an "
        "executable filesystem."
    ) from exc


@functools.cache
def has_triton_package() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False


@functools.cache
def has_fbtriton() -> bool:
    return (
        has_triton_package()
        and importlib.util.find_spec("triton.runtime.fbcode_gating") is not None
    )


@functools.cache
def get_triton_constexpr_function_type() -> type | None:
    """Check if Triton is installed and has constexpr_function, introduced in v3.5."""
    if not has_triton_package():
        return None
    import triton

    return getattr(triton.runtime.jit, "ConstexprFunction", None)


@functools.cache
def has_triton_block_ptr() -> bool:
    """Whether the installed Triton still provides the block-pointer frontend API.

    triton-lang/triton#10833 removed block pointers but kept ``tl.make_block_ptr``
    as a raising stub while dropping ``tl.advance``, so ``advance`` is the
    load-bearing check -- probing ``make_block_ptr`` alone would be fooled by the
    stub. Inductor's codegen emits both builtins, so require both.
    """
    if not has_triton_package():
        return False
    import triton.language as tl

    return hasattr(tl, "make_block_ptr") and hasattr(tl, "advance")


@functools.cache
def get_triton_version(fallback: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    try:
        import triton

        major, minor = tuple(int(v) for v in triton.__version__.split(".")[:2])
        return (major, minor)
    except ImportError:
        return fallback


@functools.cache
def _device_supports_tensor_descriptor() -> bool:
    import torch

    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (9, 0)
        and not torch.version.hip
    ) or get_triton_cpu_backend() == "cpu"


@functools.cache
def get_triton_cpu_backend(*, require_riscv: bool = False) -> str | None:
    """Resolve the Triton provider for CPU tensors on this host."""
    if has_triton_package():
        from triton.backends import backends

        if not require_riscv and "cpu" in backends:
            return "cpu"
        if "riscv" in backends and platform.machine().lower().startswith("riscv"):
            return "riscv"
    if require_riscv:
        raise RuntimeError(
            "Triton backend 'riscv' requires a RISC-V host and the Triton 'riscv' backend"
        )
    return None


def validate_triton_provider_name(provider: str | None) -> None:
    if provider not in (None, "cpu", "riscv", "amd", "nvidia"):
        raise ValueError(
            f"Unknown triton_provider={provider!r}. Expected 'amd', 'cpu', 'nvidia' or 'riscv'."
        )


@functools.cache
def triton_provider_for_device(provider: str, device_type: str) -> str | None:
    validate_triton_provider_name(provider)
    if device_type != ("cpu" if provider in ("cpu", "riscv") else "cuda"):
        return None
    validate_triton_provider(provider)
    return provider


def validate_triton_provider(provider: str) -> None:
    """Check an explicit Inductor provider against the installed Triton and hardware."""
    if provider == "riscv":
        get_triton_cpu_backend(require_riscv=True)
        return
    validate_triton_provider_name(provider)
    if provider == "cpu":
        if has_triton_package():
            from triton.backends import backends

            if "cpu" in backends:
                return
        raise RuntimeError("Triton backend 'cpu' requires the Triton 'cpu' backend")
    if has_triton_package():
        from triton.backends import backends

        import torch

        if (
            provider in backends
            and torch.cuda.is_available()
            and (torch.version.hip is not None) == (provider == "amd")
        ):
            return
    raise RuntimeError(
        f"Triton backend {provider!r} requires its registered plugin and a matching GPU"
    )


@functools.cache
def has_triton_cpu_backend() -> bool:
    return get_triton_cpu_backend() is not None


@functools.cache
def has_triton_experimental_host_tma() -> bool:
    if has_triton_package():
        if _device_supports_tensor_descriptor():
            try:
                from triton.tools.experimental_descriptor import (  # noqa: F401
                    create_1d_tma_descriptor,
                    create_2d_tma_descriptor,
                )

                try:
                    from triton.tools.experimental_descriptor import enable_in_pytorch

                    return enable_in_pytorch()
                except ImportError:
                    return True
            except ImportError:
                pass

    return False


@functools.cache
def has_triton_tensor_descriptor_host_tma() -> bool:
    if has_triton_package():
        if _device_supports_tensor_descriptor():
            try:
                from triton.tools.tensor_descriptor import (  # noqa: F401
                    TensorDescriptor,
                )

                return True
            except ImportError:
                pass

    return False


@functools.cache
def has_triton_tma() -> bool:
    return has_triton_tensor_descriptor_host_tma() or has_triton_experimental_host_tma()


@functools.cache
def has_triton_tma_device() -> bool:
    if has_triton_package():
        import torch

        if (
            (
                torch.cuda.is_available()
                and torch.cuda.get_device_capability() >= (9, 0)
                and not torch.version.hip
            )
            or torch.xpu.is_available()
            or has_triton_cpu_backend()
        ):
            # old API
            try:
                from triton.language.extra.cuda import (  # noqa: F401
                    experimental_device_tensormap_create1d,
                    experimental_device_tensormap_create2d,
                )

                return True
            except ImportError:
                pass

            # new API
            try:
                from triton.language import make_tensor_descriptor  # noqa: F401

                return True
            except ImportError:
                pass

    return False


def has_triton_amd_tdm_device(arch: str) -> bool:
    """Return whether Triton exposes AMD TDM lowering for the given GCN arch."""
    return _has_triton_amd_tdm_device(arch.split(":", 1)[0])


@functools.cache
def _has_triton_amd_tdm_device(arch: str) -> bool:
    if not has_triton_package():
        return False

    try:
        from triton.language import make_tensor_descriptor  # noqa: F401
    except ImportError:
        return False

    try:
        from triton._C.libtriton import amd

        return bool(amd.supports_tdm(arch))
    except Exception:
        log.debug(
            "Failed to query Triton AMD TDM support for %s",
            arch,
            exc_info=True,
        )
    return False


@functools.cache
def has_triton_cuda_tma_device() -> bool:
    """Whether the current CUDA device supports Triton device-side TMA."""
    if not has_triton_package():
        return False

    import torch

    return (
        torch.cuda.is_available()
        and not torch.version.hip
        and torch.cuda.get_device_capability() >= (9, 0)
        and has_triton_tma_device()
    )


@functools.cache
def has_datacenter_blackwell_tma_device() -> bool:
    """Same SM 10.x and 11.x range as Inductor's is_datacenter_blackwell_arch()."""
    import torch

    if (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (10, 0)
        and torch.cuda.get_device_capability() < (12, 0)
        and not torch.version.hip
    ):
        return has_triton_tma_device() and has_triton_tensor_descriptor_host_tma()

    return False


@functools.lru_cache(None)
def has_triton_stable_tma_api() -> bool:
    if has_triton_package():
        import torch

        if (
            (
                torch.cuda.is_available()
                and torch.cuda.get_device_capability() >= (9, 0)
                and not torch.version.hip
            )
            or torch.xpu.is_available()
            or has_triton_cpu_backend()
        ):
            try:
                from triton.language import make_tensor_descriptor  # noqa: F401

                return True
            except ImportError:
                pass
    return False


@functools.cache
def has_triton_reduction_ordering() -> bool:
    """Whether the available Triton exposes inner-tree reduction ordering."""
    if has_triton_package():
        try:
            from triton.language import ReductionOrdering

            return hasattr(ReductionOrdering, "INNER_TREE")
        except ImportError:
            pass
    return False


def _interface_has_triton(
    device_interface: type["DeviceInterface"],
    device: "torch.types.Device" = None,
) -> bool:
    """Whether one device interface can compile and run Triton kernels.

    Order: available, then Triton-capable for ``device``, then the backend
    probe. Gating capability first keeps GPUTooOldForTriton out of the probe;
    only TritonUnavailableError is caught, so unexpected probe errors rise.
    ``is_available()`` takes no device; probes take none process-wide and the
    device positionally, so contract-breaking overrides fail loudly. Nothing
    here is cached: has_triton.cache_clear() re-probes every interface.
    """
    if not device_interface.is_available():
        return False

    # No device: the zero-arg call. A concrete device: passed positionally.
    probe_args = () if device is None else (device,)

    if not device_interface.is_triton_capable(*probe_args):
        return False

    from torch._dynamo.exc import TritonUnavailableError

    try:
        device_interface.raise_if_triton_unavailable(*probe_args)
    except TritonUnavailableError:
        return False
    return True


@functools.cache
def has_triton_compile_iq() -> bool:
    """Whether the available Triton is fbtriton with the compile_iq (magnon) hooks."""
    if not has_triton_package():
        return False
    return importlib.util.find_spec("triton.magnon") is not None


def triton_compile_iq_collect_enabled() -> bool:
    """Whether fbtriton's compile_iq collection is on, parsed the same way Triton parses it."""
    return _triton_compile_iq_flag("TRITON_COMPILE_IQ_COLLECT", "collect_enabled")


def triton_compile_iq_apply_enabled() -> bool:
    """Whether fbtriton's compile_iq apply is on, parsed the same way Triton parses it."""
    return _triton_compile_iq_flag("TRITON_COMPILE_IQ_APPLY", "apply_enabled")


def triton_compile_iq_enabled() -> bool:
    """Whether fbtriton's compile_iq collection or apply is on."""
    return triton_compile_iq_collect_enabled() or triton_compile_iq_apply_enabled()


def _triton_compile_iq_flag(env_var: str, flag: str) -> bool:
    # The env var is read first so the probe, which imports Triton, only runs once compile_iq
    # is requested.
    if not os.environ.get(env_var) or not has_triton_compile_iq():
        return False
    try:
        from triton.magnon import flags
    except ImportError:
        flags = None
    enabled = getattr(flags, flag, None)
    # fbtriton builds without this parser treat any non-empty value as on.
    return True if enabled is None else enabled()


@functools.cache
def has_triton(*, include_cpu: bool = False) -> bool:
    """Return whether a usable Triton backend is available.

    By default, this helper only considers accelerator devices; callers must
    explicitly include CPU.
    """
    if not has_triton_package():
        return False

    from torch._inductor.config import triton_disable_device_detection

    if triton_disable_device_detection:
        return False

    from torch._dynamo.device_interface import get_registered_device_interfaces

    for name, device_interface in get_registered_device_interfaces():
        if ":" in name or (name == "cpu" and not include_cpu):
            continue
        if _interface_has_triton(device_interface):
            return True
    return False


@functools.cache
def _has_triton_for_interface_on_device(
    device_interface: type["DeviceInterface"], device: "torch.device"
) -> bool:
    # Per-(interface, device) memo of the single rule; staleness is documented
    # on has_triton_for_device().
    return _interface_has_triton(device_interface, device)


def has_triton_for_device(device: "str | torch.device") -> bool:
    """Whether Triton can compile+run kernels for *this* device.

    The conjunction from has_triton(), scoped to one device, index included:
    a cuda:1 operand is answered about cuda:1. A concrete index is checked
    against device_count() before any probe, so a device this host lacks
    answers False while other probe errors propagate. False for cpu, for
    names ``torch.device`` cannot parse, and for unregistered types. Memoized
    per (interface, device) until cleared; package/config gates re-run live.
    """
    import torch

    try:
        device = torch.device(device)
    except (TypeError, RuntimeError):
        # torch.device only knows the built-in type names; anything else cannot
        # back a Triton compile, so report False rather than raising.
        return False

    if device.type == "cpu":
        return False
    if not has_triton_package():
        return False

    from torch._inductor.config import triton_disable_device_detection

    if triton_disable_device_detection:
        return False

    from torch._dynamo.device_interface import get_interface_for_device

    try:
        device_interface = get_interface_for_device(device.type)
    except NotImplementedError:
        return False

    if device.index is not None:
        # Resolve the operand's index against the count before any probe:
        # an exported/fake graph naming cuda:3 on a two-GPU host is answered
        # here, not by an IndexError escaping through can_pad
        # mid-compilation.
        try:
            count = device_interface.device_count()
        except NotImplementedError:
            # Base DeviceInterface raises this when a backend declares no
            # count: nothing to check the index against, so the probes answer.
            count = None
        if count is not None and not 0 <= device.index < count:
            return False

    return _has_triton_for_interface_on_device(device_interface, device)


# Triton's driver selection is process-wide. Serialize Inductor's changes and
# restore the original selection after a compile-time query for another device.
_triton_driver_lock = threading.RLock()


@functools.cache
def _provider_driver(driver_factory: Callable[[], Any]) -> Any:
    return driver_factory()


def _installed_driver(driver: Any) -> Any:
    # Recent Triton resolves its default on first access to .active, which can
    # fail on a host with no unique default. Preserve the uninitialized state.
    if hasattr(driver, "_active"):
        return driver._active
    return driver.active


def _activate_triton_driver(
    driver: Any, driver_factory: Callable[[], Any], previous: Any
) -> None:
    if isinstance(driver_factory, type) and (
        isinstance(previous, driver_factory)
        or isinstance(getattr(previous, "_obj", None), driver_factory)
    ):
        return
    # Different factories can return instances of the same class.
    selected = _provider_driver(driver_factory)
    if previous is not selected and getattr(previous, "_obj", None) is not selected:
        driver.set_active(selected)


def set_triton_provider_driver(provider: str) -> None:
    from triton.backends import backends
    from triton.runtime.driver import driver

    with _triton_driver_lock:
        _activate_triton_driver(
            driver, backends[provider].driver, _installed_driver(driver)
        )


def _check_triton_target(target: Any) -> "GPUTarget":
    """Triton compiles a GPUTarget whose immutable fields form the compiler cache key."""
    from triton.backends.compiler import GPUTarget

    if not isinstance(target, GPUTarget):
        raise TypeError(
            f"Triton compiler target must be a GPUTarget, got {type(target).__qualname__}"
        )
    try:
        hash(target)
    except TypeError as exc:
        raise TypeError(
            f"Triton compiler target {type(target).__qualname__} must be hashable"
        ) from exc
    return target


def triton_provider_target(provider: str | None = None) -> "GPUTarget":
    from triton.runtime.driver import driver

    try:
        with _triton_driver_lock:
            if provider is None:
                return _check_triton_target(driver.active.get_current_target())
            from triton.backends import backends

            previous = _installed_driver(driver)
            backend = backends.get(provider)
            if backend is None:
                raise RuntimeError(f"Triton provider {provider!r} is not registered")
            _activate_triton_driver(driver, backend.driver, previous)
            try:
                return _check_triton_target(driver.active.get_current_target())
            finally:
                if _installed_driver(driver) is not previous:
                    driver.set_active(previous)
    except (ImportError, OSError) as e:
        if _FAILED_TO_MAP_SEGMENT_FROM_SHARED_OBJECT in str(e):
            _raise_triton_cache_load_error(e)
        raise


@functools.cache
def _triton_backend_for_target(target: "GPUTarget") -> Any:
    from triton.compiler.compiler import make_backend

    try:
        return make_backend(target)
    except (ImportError, OSError) as e:
        if _FAILED_TO_MAP_SEGMENT_FROM_SHARED_OBJECT in str(e):
            _raise_triton_cache_load_error(e)
        raise


def triton_backend(provider: str | None = None) -> Any:
    return _triton_backend_for_target(triton_provider_target(provider))


def _extern_libs_key(backend: Any) -> str:
    """Return a cache key fragment for extern libs (e.g. libdevice.10.bc).

    These files affect codegen but are not covered by triton_key() (Python
    sources only) or backend.hash() (ptxas version and arch only).
    """
    opts = backend.parse_options({})
    extern_libs = getattr(opts, "extern_libs", None)
    if not extern_libs:
        return ""
    parts = []
    for name, path in sorted(extern_libs):
        if os.path.isfile(path):
            with open(path, "rb") as f:
                parts.append(f"{name}-{hashlib.sha256(f.read()).hexdigest()}")
    return "-".join(parts)


def triton_hash_with_backend(
    provider: str | None = None, *, target: "GPUTarget | None" = None
) -> str:
    if target is None:
        target = triton_provider_target(provider)
    else:
        target = _check_triton_target(target)
    return _triton_hash_for_target(target)


@functools.cache
def _triton_hash_for_target(target: "GPUTarget") -> str:
    from torch._inductor.runtime.triton_compat import triton_key

    backend = _triton_backend_for_target(target)
    key = f"{triton_key()}-{target.backend}-{target.arch}-{target.warp_size}-{backend.hash()}"

    # Hash is upper case so that it can't contain any Python keywords.
    return hashlib.sha256(key.encode("utf-8")).hexdigest().upper()
