import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from grad_trainer import worker as worker_module
from grad_trainer.devices import Device, probe, resolve
from grad_trainer.telemetry import gpu_stats
from grad_trainer.worker import ProtocolClient, configure_device, worker_from_env


class Devices(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.torch.cuda.is_available.return_value = False
        self.torch.backends.mps.is_available.return_value = False
        self.torch.xpu.is_available.return_value = False

    def test_native_exit_withdraws_before_unlocking(self):
        with TemporaryDirectory() as directory:
            marker = Path(directory) / "generation"
            marker.write_text("test")
            active = marker.with_name("active")
            env = {"GRAD_LOCAL_WORKER_MARKER": str(marker), "GRAD_LOCAL_WORKER_GENERATION": "test"}
            worker = worker_from_env({})
            worker.serve_forever = Mock(return_value=0)
            seen = []
            worker.client.post_json = Mock(side_effect=lambda *a, **kw: seen.append(active.read_text()))
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(worker_module, "worker_from_env", return_value=worker),
                patch.object(worker_module, "configure_device"),
                patch.object(worker_module, "logs"),
                patch.object(worker_module.limits, "raise_open_files"),
                patch.object(worker_module.threading, "Thread"),
                self.assertRaises(SystemExit) as result,
            ):
                worker_module.main()
            self.assertEqual(result.exception.code, 0)
            worker.client.post_json.assert_called_once_with(
                "/v1/trainer-jobs/claim", {"worker_id": worker.worker_id, "kinds": []}, attempts=1
            )
            self.assertEqual(seen, [str(os.getpid())])
            self.assertEqual(active.read_text(), "")

    @patch.dict(os.environ, {}, clear=True)
    @patch("grad_trainer.devices.select")
    def test_automatic_claim_matches_device(self, select):
        for backend in ("rocm", "xpu", "mps", "cuda"):
            select.return_value = Device(backend, backend, backend, 8 * 2**30)
            worker = worker_from_env({})
            configure_device(worker)
            select.assert_called_with("auto")
            self.assertEqual(worker._gpu_info()["memory_gb"], 8)
            if backend == "cuda":
                self.assertIn("trainer", worker.kinds)
            else:
                self.assertEqual(worker.kinds, ["train", "import", "dataset"])
                self.assertEqual(worker.recipes, ["sft"])
                self.assertIn("portable_sft_v1", worker.device_caps)

    @patch.dict(os.environ, {}, clear=True)
    @patch("grad_trainer.devices.select")
    def test_auto_interactive_uses_cpu_on_portable_hosts(self, select):
        for requested in (None, "", "auto"):
            if requested is not None:
                os.environ["GRAD_TRAINER_DEVICE"] = requested
            select.side_effect = [Device("mps", "mps", "Metal", 8 * 2**30), Device("cpu", "cpu", "CPU", 0)]
            worker = worker_from_env({"GRAD_WORKER_KINDS": "trainer"})
            configure_device(worker)
            self.assertEqual(worker.kinds, ["trainer"])
            self.assertIsNone(worker._gpu_info())
            self.assertEqual(os.environ["GRAD_TRAINER_DEVICE"], "cpu")

    @patch.dict(os.environ, GRAD_TRAINER_DEVICE="cuda:1")
    @patch("grad_trainer.worker.detect_gpu")
    def test_cuda_claim_uses_selected_driver_capacity(self, detect):
        cuda = self.torch.cuda
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 2
        self.torch.version.hip = None
        props = cuda.get_device_properties.return_value
        props.name, props.uuid, props.total_memory = "A100", "GPU-selected", int(39.4 * 2**30)
        detect.return_value = {"name": "A100", "memory_gb": 40.0}
        with patch("grad_trainer.devices.select", return_value=resolve(self.torch, "cuda:1")):
            worker = worker_from_env({})
            configure_device(worker)
            detect.assert_called_once_with(uuid="GPU-selected")
            self.assertEqual(worker._gpu_info()["memory_gb"], 40)

    @patch.dict(os.environ, GRAD_TRAINER_DEVICE="cuda")
    @patch("grad_trainer.worker.detect_gpu", return_value={"name": "A100", "memory_gb": 80})
    def test_mig_claim_never_uses_parent_memory(self, detect):
        for uuid in ("MIG-slice", "unprefixed"):
            device = Device("cuda", "cuda:0", "A100 slice", 10 * 2**30, uuid)
            with patch("grad_trainer.devices.select", return_value=device):
                worker = worker_from_env({})
                configure_device(worker)
                self.assertEqual(worker._gpu_info()["memory_gb"], 10)
        detect.assert_called_once_with(uuid="unprefixed")

    @patch.dict(os.environ, GRAD_TRAINER_DEVICE="rocm")
    @patch("grad_trainer.devices.select", return_value=Device("rocm", "cuda:0", "AMD", 8 * 2**30))
    def test_portable_worker_respects_recipe_restrictions(self, _select):
        worker = worker_from_env({"GRAD_WORKER_KINDS": "train"})
        worker.recipes = ["dpo"]
        with self.assertRaisesRegex(ValueError, "require the sft recipe"):
            configure_device(worker)

    def test_cuda_fp32_memory(self):
        cuda = self.torch.cuda
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        self.torch.version.hip = None
        cuda.is_bf16_supported.return_value = False
        cuda.get_device_properties.return_value.name = "CUDA"
        cuda.get_device_properties.return_value.total_memory = 8 * 2**30
        self.assertEqual(resolve(self.torch, "cuda").gpu()["memory_gb"], 4)

    def test_real_optimizer(self):
        probe(resolve(self.torch, "cpu"))

    def test_cpu_and_missing_override(self):
        self.assertIsNone(resolve(self.torch, "auto").gpu())
        for name in ("cuda", "rocm", "mps", "xpu"):
            with self.assertRaises(RuntimeError):
                resolve(self.torch, name)
        with self.assertRaises(ValueError):
            resolve(self.torch, "cuda:-1")

    @patch.dict(os.environ, GRAD_TRAINER_DEVICE="cpu")
    @patch("grad_trainer.telemetry._nvml", return_value=None)
    def test_cpu_ignores_available_metal_memory(self, _nvml):
        self.torch.backends.mps.is_available.return_value = True
        self.torch.mps.current_allocated_memory.return_value = 1024
        with patch.dict("sys.modules", torch=self.torch):
            self.assertEqual(gpu_stats(), [])

    def test_metal(self):
        self.torch.backends.mps.is_available.return_value = True
        self.torch.mps.recommended_max_memory.return_value = 16 * 2**30
        self.assertEqual(resolve(self.torch, "auto").gpu()["memory_gb"], 8)
        self.assertEqual(resolve(self.torch, "cpu").backend, "cpu")

    def test_hip_uses_cuda_interface(self):
        cuda = self.torch.cuda
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 2
        self.torch.version.hip = "7.14"
        self.assertEqual(resolve(self.torch, "auto").backend, "rocm")
        self.assertEqual(resolve(self.torch, "rocm:1").target, "cuda:1")
        cuda.set_device.assert_called_with(1)
        with self.assertRaises(RuntimeError):
            resolve(self.torch, "cuda")
        self.torch.version.hip = None
        self.assertEqual(resolve(self.torch, "cuda:1").backend, "cuda")
        with self.assertRaises(RuntimeError):
            resolve(self.torch, "cuda:2")

    @patch.dict(os.environ, GRAD_LOCAL_STORAGE_PORT="18786")
    def test_native_signed_storage(self):
        client = ProtocolClient("http://127.0.0.1:18787", "test")
        client._opener = Mock()
        client._open("GET", "http://seaweedfs:8333/bucket/object?x=1")
        req = client._opener.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:18786/bucket/object?x=1")
        self.assertEqual(req.get_header("Host"), "seaweedfs:8333")
        self.assertIsNone(req.get_header("Authorization"))
