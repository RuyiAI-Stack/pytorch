# Owner(s): ["module: inductor"]

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.utils import _triton as triton_utils


class TestTritonUtils(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        for cached in (
            triton_utils._device_supports_tensor_descriptor,
            triton_utils.get_triton_cpu_backend,
            triton_utils.has_triton_cpu_backend,
            triton_utils.triton_provider_for_device,
        ):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def test_provider_validation_is_scoped_to_device(self):
        import torch
        from torch._inductor import config
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.utils import get_current_backend

        with (
            mock.patch.object(triton_utils, "validate_triton_provider") as validate,
            config.patch(cpu_backend="cpp", cuda_backend="halide"),
        ):
            for name in ("amd", "cpu", "nvidia", "riscv"):
                triton_utils.triton_provider_for_device.cache_clear()
                with config.patch(triton_provider=name):
                    is_cpu_provider = name in ("cpu", "riscv")
                    other = "cuda" if is_cpu_provider else "cpu"
                    self.assertEqual(
                        get_current_backend(other),
                        "halide" if other == "cuda" else "cpp",
                    )
                    self.assertEqual(get_current_backend("mps"), "mps")
                    validate.assert_not_called()
                    device = "cpu" if is_cpu_provider else "cuda"
                    self.assertEqual(get_current_backend(device), "triton")
                    self.assertEqual(get_current_backend(device), "triton")
                    validate.assert_called_once_with(name)
                    if is_cpu_provider:
                        self.assertEqual(
                            TritonKernel.gen_driver_setup("cpu"),
                            f"triton_helpers.set_driver_to_cpu({name!r})",
                        )
                    validate.reset_mock()
        with mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError):
            torch.compile(torch.add, options={"triton_provider": "nvidia"})

        for invalid in ("unknown", 123):
            with self.assertRaisesRegex(ValueError, "Unknown triton_provider"):
                torch.compile(torch.add, options={"triton_provider": invalid})
            with self.assertRaisesRegex(ValueError, "Unknown triton_provider"):
                with config.patch(triton_provider=invalid):
                    pass
            with self.assertRaisesRegex(ValueError, "Unknown triton_provider"):
                config.triton_provider = invalid  # type: ignore[assignment]

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_cache_keys_respect_triton_provider_before_driver_activation(self):
        from torch._inductor import config
        from torch._inductor.codecache import FxGraphCache
        from torch._inductor.runtime import autotune_cache
        from torch.utils._ordered_set import OrderedSet

        with (
            config.patch(triton_provider="riscv"),
            mock.patch.object(triton_utils, "validate_triton_provider"),
            mock.patch.object(autotune_cache, "has_triton", return_value=True),
            mock.patch.object(
                triton_utils, "triton_hash_with_backend", return_value="RISCV_HASH"
            ) as hash_fn,
            mock.patch.object(
                triton_utils, "triton_backend", return_value="riscv_backend"
            ) as backend_fn,
            mock.patch.object(
                triton_utils, "_extern_libs_key", return_value="riscv_libs"
            ) as libs_fn,
        ):
            meta = autotune_cache.inductor_meta_from_config()
            self.assertEqual(meta["backend_hash"], "RISCV_HASH")
            hash_fn.assert_called_once_with("riscv")

            self.assertEqual(
                FxGraphCache._current_extern_libs_key(OrderedSet(["cpu"])),
                "riscv_libs",
            )
            backend_fn.assert_called_once_with("riscv")
            libs_fn.assert_called_once_with("riscv_backend")

            backend_fn.reset_mock()
            self.assertEqual(
                FxGraphCache._current_extern_libs_key(OrderedSet(["cuda"])),
                "riscv_libs",
            )
            backend_fn.assert_called_once_with(None)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_driver_target_and_hash_use_active_instance(self):
        import triton.backends
        from triton.backends.compiler import GPUTarget
        from triton.runtime import driver

        import torch
        from torch._inductor.runtime import triton_helpers
        from torch._inductor.runtime.hints import DeviceProperties

        class Driver:
            def __init__(self, arch=1):
                self.arch = arch

            def get_current_target(inner_self):
                self.assertIs(driver.active, inner_self)
                return GPUTarget("riscv", inner_self.arch, 1)

        class OtherDriver:
            pass

        previous = triton_utils._installed_driver(driver)
        self.addCleanup(driver.set_active, previous)
        external = Driver(7)
        props = DeviceProperties.create(torch.device("cpu"))._replace(
            triton_backend="riscv"
        )
        with (
            mock.patch.dict(
                triton.backends.backends, {"riscv": SimpleNamespace(driver=Driver)}
            ),
            mock.patch.object(triton_utils, "_triton_backend_for_target") as compiler,
        ):
            compiler.return_value.hash.return_value = "same compiler"
            driver.set_active(external)
            target = triton_helpers.get_compiler_target(props, 0)
            self.assertEqual(target.arch, 7)
            first = triton_utils.triton_hash_with_backend("riscv")
            self.assertEqual(first, triton_utils.triton_hash_with_backend())
            external.arch = 8
            self.assertNotEqual(first, triton_utils.triton_hash_with_backend("riscv"))
            with mock.patch.object(
                driver, "set_active", wraps=driver.set_active
            ) as select:
                triton_helpers.set_driver_to_cpu("riscv")
                triton_helpers.set_driver_to_cpu("riscv")
                select.assert_not_called()
            other = OtherDriver()
            driver.set_active(other)
            self.assertEqual(triton_helpers.get_compiler_target(props, 0).arch, 1)
            self.assertIs(driver.active, other)
            with mock.patch.object(
                Driver, "get_current_target", side_effect=RuntimeError("probe failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "probe failed"):
                    triton_utils.triton_provider_target("riscv")
                self.assertIs(driver.active, other)
            driver.set_active(None)
            self.assertEqual(triton_utils.triton_provider_target("riscv").arch, 1)
            self.assertIsNone(triton_utils._installed_driver(driver))
            triton_helpers.set_driver_to_cpu("riscv")
            selected = driver.active
            triton_helpers.set_driver_to_cpu("riscv")
            self.assertIs(driver.active, selected)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_provider_driver_factory_identity(self):
        import triton.backends
        from triton.backends.compiler import GPUTarget
        from triton.runtime import driver

        class Driver:
            def get_current_target(self):
                return GPUTarget("riscv", 0, 0)

        created = []

        def factory():
            created.append(Driver())
            return created[-1]

        previous = triton_utils._installed_driver(driver)
        self.addCleanup(driver.set_active, previous)
        first = Driver()
        driver.set_active(first)
        with (
            mock.patch.dict(
                triton.backends.backends, {"riscv": SimpleNamespace(driver=factory)}
            ),
            mock.patch.object(driver, "set_active", wraps=driver.set_active) as select,
        ):
            triton_utils.set_triton_provider_driver("riscv")
            triton_utils.set_triton_provider_driver("riscv")
            self.assertEqual(len(created), 1)
            self.assertIs(driver.active, created[0])
            select.assert_called_once_with(created[0])

            proxy = SimpleNamespace(_obj=created[0])
            driver.set_active(proxy)
            select.reset_mock()
            triton_utils.set_triton_provider_driver("riscv")
            select.assert_not_called()

            # A different registration returning the same class must still win.
            with mock.patch.dict(
                triton.backends.backends,
                {"riscv": SimpleNamespace(driver=lambda: first)},
            ):
                self.assertEqual(
                    triton_utils.triton_provider_target("riscv"),
                    GPUTarget("riscv", 0, 0),
                )
                self.assertEqual(select.call_count, 2)
                select.assert_has_calls([mock.call(first), mock.call(proxy)])
                self.assertIs(driver.active, proxy)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_compiler_cache_requires_triton_target(self):
        import triton.backends
        from triton.backends.compiler import GPUTarget
        from triton.runtime import driver

        previous = triton_utils._installed_driver(driver)
        self.addCleanup(driver.set_active, previous)
        original = object()
        driver.set_active(original)
        for target in (object(), SimpleNamespace(backend="riscv", arch=0, warp_size=0)):
            with self.subTest(target=target):
                with self.assertRaisesRegex(TypeError, "must be a GPUTarget"):
                    triton_utils.triton_hash_with_backend(target=target)
                invalid_driver = SimpleNamespace(
                    get_current_target=mock.Mock(return_value=target)
                )
                with mock.patch.dict(
                    triton.backends.backends,
                    {"riscv": SimpleNamespace(driver=lambda: invalid_driver)},
                ):
                    with self.assertRaisesRegex(TypeError, "must be a GPUTarget"):
                        triton_utils.triton_backend("riscv")
                    self.assertIs(driver.active, original)

        with mock.patch.object(GPUTarget, "__hash__", None):
            with self.assertRaisesRegex(TypeError, "GPUTarget must be hashable"):
                triton_utils.triton_hash_with_backend(target=GPUTarget("riscv", 0, 0))

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_gpu_meta_hash_uses_kernel_device_target(self):
        from triton.backends.compiler import GPUTarget

        import torch
        from torch._inductor import config
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.runtime.hints import DeviceProperties

        props = DeviceProperties.create(torch.device("cpu"))
        with (
            config.patch(triton_provider="riscv"),
            mock.patch.object(
                triton_utils,
                "triton_provider_target",
                side_effect=AssertionError("queried active driver"),
            ),
            mock.patch.object(
                triton_utils, "_triton_hash_for_target", return_value="gpu hash"
            ) as hasher,
        ):
            for kind, arch, warp in (
                ("cuda", 80, 32),
                ("cuda", 90, 32),
                ("hip", "gfx942", 64),
            ):
                gpu = props._replace(type=kind, cc=arch, warp_size=warp)
                self.assertEqual(
                    TritonKernel.inductor_meta_common(gpu)["backend_hash"], "gpu hash"
                )
                hasher.assert_called_with(GPUTarget(kind, arch, warp))

    def test_cpu_unavailable_names_both_providers(self):
        from torch._dynamo.device_interface import CpuInterface
        from torch._dynamo.exc import TritonUnavailableError

        with mock.patch.object(
            triton_utils, "has_triton_cpu_backend", return_value=False
        ):
            with self.assertRaisesRegex(
                TritonUnavailableError, "'cpu'.*'riscv'.*RISC-V"
            ):
                CpuInterface.raise_if_triton_unavailable()

    def test_old_device_properties_pickle(self):
        import pickle

        from torch._inductor.runtime.hints import DeviceProperties

        old_fields = ("cpu", 0, 1, 0, None, None, None, None, None, None)

        class Legacy:
            def __reduce__(self):
                return DeviceProperties, old_fields

        self.assertIsNone(pickle.loads(pickle.dumps(Legacy())).triton_backend)
        selected = DeviceProperties(*old_fields, triton_backend="riscv")
        self.assertEqual(pickle.loads(pickle.dumps(selected)), selected)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_select_riscv_cpu_provider(self):
        import triton.backends

        with (
            mock.patch.object(
                triton.backends, "backends", {"cpu": object(), "riscv": object()}
            ),
            mock.patch.object(triton_utils.platform, "machine", return_value="riscv64"),
            mock.patch("torch.cuda.is_available", return_value=False),
        ):
            self.assertEqual(triton_utils.get_triton_cpu_backend(), "cpu")
            self.assertEqual(
                triton_utils.get_triton_cpu_backend(require_riscv=True), "riscv"
            )
            self.assertEqual(
                triton_utils.triton_provider_for_device("cpu", "cpu"), "cpu"
            )
            self.assertIsNone(triton_utils.triton_provider_for_device("cpu", "cuda"))
            self.assertTrue(triton_utils._device_supports_tensor_descriptor())
            with mock.patch.dict(
                triton.backends.backends, {"riscv": object()}, clear=True
            ):
                triton_utils.get_triton_cpu_backend.cache_clear()
                triton_utils._device_supports_tensor_descriptor.cache_clear()
                triton_utils.triton_provider_for_device.cache_clear()
                self.assertEqual(triton_utils.get_triton_cpu_backend(), "riscv")
                self.assertFalse(triton_utils._device_supports_tensor_descriptor())
                with self.assertRaisesRegex(
                    RuntimeError, "requires the Triton 'cpu' backend"
                ):
                    triton_utils.validate_triton_provider("cpu")
            with mock.patch.dict(
                triton.backends.backends, {"cpu": object()}, clear=True
            ):
                triton_utils.get_triton_cpu_backend.cache_clear()
                with self.assertRaisesRegex(RuntimeError, "requires a RISC-V host"):
                    triton_utils.get_triton_cpu_backend(require_riscv=True)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_explicit_gpu_provider(self):
        import triton.backends
        from triton.runtime import driver

        import torch
        from torch._inductor import config
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.runtime import triton_helpers
        from torch._inductor.runtime.hints import DeviceProperties
        from torch._inductor.utils import get_current_backend

        drivers = {
            name: SimpleNamespace(
                driver=type(name, (), {"is_active": staticmethod(lambda: True)})
            )
            for name in ("amd", "nvidia")
        }
        previous = triton_utils._installed_driver(driver)
        self.addCleanup(driver.set_active, previous)
        with (
            mock.patch.dict(triton.backends.backends, drivers, clear=True),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            for name, hip in (("amd", "7.0"), ("nvidia", None)):
                with (
                    mock.patch.object(torch.version, "hip", hip),
                    config.patch(triton_provider=name),
                ):
                    self.assertEqual(get_current_backend("cuda"), "triton")
                    self.assertEqual(
                        TritonKernel.gen_driver_setup("cuda"),
                        f"triton_helpers.set_driver_to_gpu({name!r})",
                    )
                    triton_helpers.set_driver_to_gpu(name)
                    self.assertIsInstance(driver.active, drivers[name].driver)
                    target_name, arch, warp = (
                        ("hip", "gfx942", 64) if hip else ("cuda", 90, 32)
                    )
                    props = DeviceProperties.create(torch.device("cpu"))._replace(
                        type=target_name, warp_size=warp, triton_backend=name
                    )
                    target = triton_helpers.get_compiler_target(props, arch)
                    self.assertEqual(
                        (target.backend, target.arch, target.warp_size),
                        (target_name, arch, warp),
                    )
                    other = "amd" if name == "nvidia" else "nvidia"
                    with self.assertRaisesRegex(RuntimeError, "matching GPU"):
                        triton_utils.validate_triton_provider(other)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_template_meta_hook_with_provider(self):
        import torch
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.codegen.triton_utils import inductor_meta_for_device
        from torch._inductor.runtime.hints import DeviceProperties

        props = DeviceProperties.create(torch.device("cpu"))._replace(
            triton_backend="riscv"
        )

        def extension_hook():
            return TritonKernel.inductor_meta_common()

        with mock.patch.object(
            triton_utils, "triton_hash_with_backend", return_value="hash"
        ) as hasher:
            self.assertEqual(
                inductor_meta_for_device(extension_hook, props)["backend_hash"], "hash"
            )
            hasher.assert_called_once_with("riscv")
            from torch._inductor import config

            with config.patch(triton_provider="riscv"):
                extension_hook()
                hasher.assert_called_with("riscv")
                TritonKernel.inductor_meta_common(
                    device_props=props._replace(triton_backend=None)
                )
                hasher.assert_called_with()
            from torch._inductor.virtualized import V

            with (
                config.patch(triton_provider="nvidia"),
                V.set_graph_handler(
                    SimpleNamespace(current_device=torch.device("cpu"))
                ),
                mock.patch(
                    "torch._inductor.codegen.triton_utils.get_triton_cpu_backend",
                    return_value="cpu",
                ),
            ):
                extension_hook()
                hasher.assert_called_with("cpu")

            def explicit_hook(device_props=None):
                self.assertIs(device_props, props)
                return TritonKernel.inductor_meta_common(device_props)

            self.assertEqual(
                inductor_meta_for_device(explicit_hook, props)["backend_hash"], "hash"
            )
            hasher.assert_called_with("riscv")

    def _run_triton_backend_load_failure(self, exc, env):
        driver_mod = importlib.import_module("triton.runtime.driver")
        fake_driver = SimpleNamespace(
            active=SimpleNamespace(get_current_target=mock.Mock(side_effect=exc))
        )

        triton_utils._triton_backend_for_target.cache_clear()
        try:
            with (
                mock.patch.object(driver_mod, "driver", fake_driver),
                mock.patch.dict(os.environ, env),
            ):
                if "TRITON_CACHE_DIR" not in env:
                    os.environ.pop("TRITON_CACHE_DIR", None)
                cache_dir = triton_utils._triton_cache_dir_for_error_message()
                with self.assertRaises(ImportError) as cm:
                    triton_utils.triton_backend()
        finally:
            triton_utils._triton_backend_for_target.cache_clear()

        return str(cm.exception), cache_dir

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_triton_backend_reports_noexec_cache_dir(self):
        for exc_type in (ImportError, OSError):
            with self.subTest(exc_type=exc_type):
                msg, _ = self._run_triton_backend_load_failure(
                    exc_type(
                        "/noexec/triton/hash/cuda_utils.so: "
                        "failed to map segment from shared object"
                    ),
                    {"TRITON_CACHE_DIR": "/noexec/triton"},
                )

                self.assertIn("TRITON_CACHE_DIR=/noexec/triton", msg)
                self.assertIn("noexec", msg)
                self.assertIn("executable filesystem", msg)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_triton_backend_reports_default_cache_dir(self):
        msg, cache_dir = self._run_triton_backend_load_failure(
            ImportError(
                "/default/triton/hash/cuda_utils.so: "
                "failed to map segment from shared object"
            ),
            {},
        )

        self.assertIsNotNone(cache_dir)
        self.assertIn(f"({cache_dir})", msg)
        self.assertIn("noexec", msg)
        self.assertIn("executable filesystem", msg)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_triton_backend_reraises_other_load_errors(self):
        driver_mod = importlib.import_module("triton.runtime.driver")

        for exc_type in (ImportError, OSError):
            fake_driver = SimpleNamespace(
                active=SimpleNamespace(
                    get_current_target=mock.Mock(side_effect=exc_type("other failure"))
                )
            )

            triton_utils._triton_backend_for_target.cache_clear()
            try:
                with (
                    self.subTest(exc_type=exc_type),
                    mock.patch.object(driver_mod, "driver", fake_driver),
                ):
                    with self.assertRaisesRegex(exc_type, "other failure"):
                        triton_utils.triton_backend()
            finally:
                triton_utils._triton_backend_for_target.cache_clear()


class TestTritonUtilsCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cuda_tma_device_rejects_rocm_with_cpu_backend(self):
        triton_utils.has_triton_cuda_tma_device.cache_clear()
        self.addCleanup(triton_utils.has_triton_cuda_tma_device.cache_clear)
        with (
            mock.patch.object(triton_utils, "has_triton_package", return_value=True),
            mock.patch.object(
                triton_utils, "has_triton_tma_device", return_value=True
            ) as has_tma,
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.version.hip", "6.3"),
        ):
            self.assertFalse(triton_utils.has_triton_cuda_tma_device())
            has_tma.assert_not_called()

    def test_cuda_tma_device_accepts_hopper(self):
        triton_utils.has_triton_cuda_tma_device.cache_clear()
        self.addCleanup(triton_utils.has_triton_cuda_tma_device.cache_clear)
        with (
            mock.patch.object(triton_utils, "has_triton_package", return_value=True),
            mock.patch.object(
                triton_utils, "has_triton_tma_device", return_value=True
            ) as has_tma,
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            mock.patch("torch.version.hip", None),
        ):
            self.assertTrue(triton_utils.has_triton_cuda_tma_device())
            has_tma.assert_called_once_with()

    def test_datacenter_blackwell_tma_device_capabilities(self):
        cases = {
            (9, 0): False,
            (10, 0): True,
            (10, 3): True,
            (11, 0): True,
            (12, 0): False,
            (12, 1): False,
        }
        self.addCleanup(triton_utils.has_datacenter_blackwell_tma_device.cache_clear)
        for capability, expected in cases.items():
            triton_utils.has_datacenter_blackwell_tma_device.cache_clear()
            with (
                self.subTest(capability=capability),
                mock.patch.object(
                    triton_utils, "has_triton_tma_device", return_value=True
                ),
                mock.patch.object(
                    triton_utils,
                    "has_triton_tensor_descriptor_host_tma",
                    return_value=True,
                ),
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch("torch.cuda.get_device_capability", return_value=capability),
                mock.patch("torch.version.hip", None),
            ):
                self.assertEqual(
                    triton_utils.has_datacenter_blackwell_tma_device(), expected
                )


if __name__ == "__main__":
    run_tests()
