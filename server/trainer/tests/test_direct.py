"""Contract checks for the CLI's direct runtime and artifact exports."""

import os
import io
import json
import sys
import types
import tarfile
from pathlib import Path
from unittest.mock import Mock, patch

from helpers import TempDirCase

from grad_trainer.bundles import bundle_run, read_artifact_bundle
from grad_trainer import direct, placement
from grad_trainer.exporter import export
from grad_trainer.runner_types import RunOutput
from grad_trainer.worker import ProtocolClient


class DirectTests(TempDirCase):
    def setUp(self):
        self.root = self.tmpdir()
        self.bundle = self.root / "artifact.grad.tar.gz"
        files = self.root / "adapter"
        files.mkdir()
        (files / "adapter_model.safetensors").write_bytes(b"fixture")
        (files / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "r": 4,
                    "lora_alpha": 8,
                    "target_modules": ["q_proj"],
                    "base_model_name_or_path": "test/model",
                    "revision": None,
                    "bias": "none",
                }
            )
        )
        manifest = {
            "kind": "final",
            "recipe_kind": "sft",
            "base_model": "test/model",
            "base_model_repo": "test/model",
            "base_model_revision": None,
            "deployable": True,
        }
        output = RunOutput("completed", files, "peft_lora", manifest, {"loss": 1}, 4)
        bundle_run(output, self.bundle, "run_local")

    def test_export_is_read_only(self):
        before = self.bundle.read_bytes()
        dest = self.root / "peft"
        export(self.bundle, "peft_dir", dest)
        self.assertEqual({p.name for p in dest.iterdir()}, {"adapter_config.json", "adapter_model.safetensors"})
        with self.assertRaises(FileExistsError):
            export(self.bundle, "peft_dir", dest)
        self.assertEqual(self.bundle.read_bytes(), before)
        manifest, files = read_artifact_bundle(self.bundle)
        self.assertEqual(manifest["provenance"]["run_id"], "run_local")
        self.assertIn("eval_report.json", files)

    def test_bad_archive_and_failed_conversion_leave_no_output(self):
        dest = self.root / "out"
        with patch("grad_trainer.exporter.shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "llama.cpp"):
                export(self.bundle, "gguf", dest)
        self.bundle.write_bytes(b"bad")
        with self.assertRaises(tarfile.ReadError):
            export(self.bundle, "peft_dir", dest)
        self.assertFalse(dest.exists())

    def test_ollama_uses_explicit_quantization(self):
        def run(cmd, **kwargs):
            if cmd[0] == "llama-quantize":
                self.assertEqual(cmd[-1], "Q5_K_M")
                Path(cmd[2]).write_bytes(b"converted")

        with (
            patch("grad_trainer.exporter.merged_hf"),
            patch("shutil.which", side_effect=lambda name: name),
            patch("subprocess.run", side_effect=run),
        ):
            out = self.root / "ollama"
            export(self.bundle, "ollama", out, "q5_k_m")
            self.assertEqual((out / "model.gguf").read_bytes(), b"converted")
            self.assertEqual((out / "Modelfile").read_text(), "FROM ./model.gguf\n")

    def test_hub_publication_uses_a_new_private_repo_and_only_exported_files(self):
        api = Mock()
        out = self.root / "peft"
        request = {
            "action": "export",
            "bundle": str(self.bundle),
            "format": "peft_dir",
            "output": str(out),
            "quant": None,
            "push_to": "owner/new",
        }
        hub = types.SimpleNamespace(HfApi=lambda: api)
        with (
            patch.dict(os.environ, {"GRAD_TRAINER_DEVICE": "cpu"}),
            patch.dict(sys.modules, {"huggingface_hub": hub}),
            patch("sys.stdin", io.StringIO(json.dumps(request))),
            patch("sys.stdout", io.StringIO()),
        ):
            direct.main()
        api.create_repo.assert_called_once_with(repo_id="owner/new", private=True, exist_ok=False)
        api.upload_folder.assert_called_once_with(repo_id="owner/new", folder_path=str(out))
        self.assertFalse((out / "eval_report.json").exists())

    def test_pinned_hf_train_split_is_passed_to_the_planner(self):
        rows = [{"prompt": "test", "id": None, "messages": [{"role": "user", "tool_calls": None}]}]
        load = Mock(return_value=rows)

        def run(cmd, **kwargs):
            payload = json.loads(kwargs["input"])
            self.assertEqual(
                json.loads(Path(payload["input"]).read_text()), {"prompt": "test", "messages": [{"role": "user"}]}
            )
            self.assertIsNone(payload["snapshot"])
            return types.SimpleNamespace(returncode=0, stdout='{"warnings":[]}')

        with (
            patch.dict(sys.modules, {"datasets": types.SimpleNamespace(load_dataset=load)}),
            patch("subprocess.run", side_effect=run),
        ):
            plan = direct.plan({"dataset": "hf://owner/data@rev"}, self.root, True, placement.Device("cpu", "test"))
            self.assertEqual(plan["device"]["id"], "cpu")
        load.assert_called_once_with("owner/data", revision="rev", split="train")

    def test_host_worker_uses_published_storage_port(self):
        client = ProtocolClient("http://127.0.0.1:18787", None)
        client.local_s3_port = 18786
        with patch.object(client._opener, "open") as send:
            client._open("GET", "http://seaweedfs:8333/grad/sample")
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, "http://127.0.0.1:18786/grad/sample")
            self.assertEqual(request.get_header("Host"), "seaweedfs:8333")
            self.assertIsNone(request.get_header("Authorization"))


class PlacementTests(TempDirCase):
    def test_cpu_disables_worker_auto_probe(self):
        with patch.dict(os.environ, {"GRAD_WORKER_GPU": "stale"}):
            cpu = placement.resolve_device("cpu")
            cpu.activate()
            self.assertTrue(cpu.name)
            self.assertEqual(os.environ["GRAD_WORKER_GPU"], "none")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")

    def test_cuda_uses_logical_device_for_training_and_worker_claim(self):
        cuda = Mock()
        cuda.device_count.return_value = 2
        cuda.get_device_properties.return_value = types.SimpleNamespace(name="fixture GPU", total_memory=24 * 2**30)
        with (
            patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=cuda)}),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,2"}),
        ):
            device = placement.resolve_device("cuda:1")
            device.activate()
            cuda.set_device.assert_called_once_with(1)
            cuda.get_device_properties.assert_called_once_with(1)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,2")
            self.assertEqual(os.environ["GRAD_TRAINER_DEVICE"], "cuda:1")
            self.assertEqual(json.loads(os.environ["GRAD_WORKER_GPU"]), {"name": "fixture GPU", "memory_gb": 24})
            self.assertEqual(placement.resolve_device("auto").id, "cuda:0")
            with self.assertRaisesRegex(ValueError, "unavailable"):
                placement.resolve_device("cuda:2")

    def test_plan_warns_when_selected_gpu_is_too_small(self):
        gpu = placement.Device("cuda:1", "fixture GPU", 12)
        response = types.SimpleNamespace(returncode=0, stdout='{"warnings":[],"min_gpu_memory_gb":16}')
        tmp = self.tmpdir()
        dataset = tmp / "example.jsonl"
        dataset.touch()
        with patch("subprocess.run", return_value=response):
            plan = direct.plan({"dataset": str(dataset)}, tmp, True, gpu)
        self.assertEqual(plan["device"]["memory_gib"], 12)
        self.assertIn("cuda:1 has 12 GiB", plan["warnings"][-1])

    def test_only_auto_falls_back_to_cpu(self):
        cuda = Mock()
        cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=cuda)}):
            self.assertEqual(placement.resolve_device("auto").id, "cpu")
            for name in ("cuda", "cuda:-1", "unknown"):
                with self.assertRaises(ValueError):
                    placement.resolve_device(name)
