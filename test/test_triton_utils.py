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
