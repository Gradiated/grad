"""Contract checks for the CLI's direct runtime and artifact exports."""

import fcntl
import io
import json
import os
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from unittest.mock import Mock, patch

from helpers import TempDirCase, TorchCase

from grad_trainer.bundles import bundle_run, read_artifact_bundle
from grad_trainer import direct, placement
from grad_trainer.exporter import export
from grad_trainer.runner_types import RunOutput
from grad_trainer.devices import Device as Hardware


class DirectTests(TempDirCase):
    def test_evaluation_summary_is_strict_json_after_divergence(self):
        for loss in (float("nan"), float("inf"), float("-inf"), None):
            result = direct._evaluation({"eval_examples": 7, "eval_loss": loss, "eval_token_accuracy": 0.0})
            self.assertEqual(result, {"eval_examples": 7, "eval_token_accuracy": 0.0})
            json.dumps(result, allow_nan=False)

    def test_trainer_exits_when_cli_releases_its_records_lock(self):
        path = self.tmpdir() / "records.json"
        with path.open("wb") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            script = """
import sys
from grad_trainer.direct import _watch_cli
print('ready', flush=True)
_watch_cli(sys.argv[1])
"""
            with subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE) as child:
                try:
                    self.assertEqual(child.stdout.readline(), b"ready\n")
                    with self.assertRaises(subprocess.TimeoutExpired):
                        child.wait(timeout=0.1)
                    fcntl.flock(lease, fcntl.LOCK_UN)
                    self.assertEqual(child.wait(timeout=5), 1)
                finally:
                    if child.poll() is None:
                        child.kill()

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

    def test_step_summary_keeps_zero_loss_and_omits_missing_metrics(self):
        metric = {"step": 3, "loss": 0.0, "tokens": 1234, "eval_metrics": {"eval_loss": 1.25}}
        self.assertEqual(direct._step_summary(metric, 5), "step 3/5  loss 0  eval 1.25  tokens 1,234")
        self.assertEqual(direct._step_summary({"step": 1}, 2), "step 1/2")
        self.assertEqual(direct._step_summary({"step": 1}, None), "step 1")

    def test_export_is_read_only(self):
        before = self.bundle.read_bytes()
        dest = self.root / "peft"
        export(self.bundle, "peft_dir", dest)
        self.assertEqual({p.name for p in dest.iterdir()}, {"adapter_config.json", "adapter_model.safetensors"})
        with patch("grad_trainer.exporter.unpack") as unpack, self.assertRaises(FileExistsError):
            export(self.bundle, "peft_dir", dest)
        unpack.assert_not_called()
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

    def test_adapter_preparation_ignores_stale_merged_output(self):
        from grad_trainer import exporter, models

        out = self.root / "digest-q4_k_m"
        out.mkdir()
        (out / ".DS_Store").write_bytes(b"keep")
        adapter = self.root / "digest-lora-v1"
        args = dict(bundle=self.bundle, output=out, adapter_output=adapter, action="prepare_bundle",
                    converter=self.root, quantizer_dir=self.root, quant="q4_k_m")
        base = types.SimpleNamespace(repo="test/model", revision=None, template_revision=None, path=self.root)

        def convert(command, **kwargs):
            Path(command[command.index("--outfile") + 1]).write_bytes(b"adapter")

        with (
            patch.dict(models.INFERENCE_MODELS, {"test/model": base}),
            patch.object(models, "resolve_config", return_value=(base, {})),
            patch.object(exporter, "_convert", side_effect=convert),
        ):
            self.assertEqual(exporter.prepare_bundle(args), {"base": "test/model"})
        self.assertEqual((adapter / "adapter.gguf").read_bytes(), b"adapter")
        self.assertEqual((out / ".DS_Store").read_bytes(), b"keep")

        with (
            patch.dict(models.INFERENCE_MODELS, {"test/model": base}),
            patch.object(exporter, "_convert") as convert,
            self.assertRaisesRegex(FileExistsError, "Move .* out of the cache"),
        ):
            exporter.prepare_bundle(args)
        convert.assert_not_called()

    def test_merged_preparation_repairs_only_missing_cache_file(self):
        from grad_trainer import exporter

        out = self.root / "digest-q4_k_m"
        out.mkdir()
        (out / ".DS_Store").write_bytes(b"keep")
        args = dict(bundle=self.bundle, output=out, action="prepare_bundle", converter=None,
                    quantizer_dir=self.root, quant="q4_k_m")

        def convert(command, **kwargs):
            if command[0] == "llama-quantize":
                Path(command[2]).write_bytes(b"finished")

        with (
            patch.object(exporter, "merged_hf"),
            patch.object(exporter, "_convert", side_effect=convert),
            patch("shutil.which", side_effect=lambda name, **_: name),
        ):
            self.assertEqual(exporter.prepare_bundle(args), {"export": str(out)})
        self.assertEqual((out / "model.gguf").read_bytes(), b"finished")
        self.assertEqual((out / ".DS_Store").read_bytes(), b"keep")

        link = self.root / "redirect"
        link.symlink_to(self.root, target_is_directory=True)
        for blocked in (out, link, out / ".DS_Store"):
            with self.subTest(path=blocked), patch.object(exporter, "unpack") as unpack:
                with self.assertRaisesRegex(FileExistsError, "Move .* out of the cache"):
                    exporter.prepare_bundle(dict(args, output=blocked))
                unpack.assert_not_called()
        self.assertFalse((self.root / "model.gguf").exists())

    def test_preparation_reuses_verified_files_and_falls_back_to_path_quantizer(self):
        from grad_trainer import exporter

        out = self.root / "out"
        args = dict(bundle=self.bundle, output=out, action="prepare_bundle", converter=self.root,
                    quantizer_dir=self.root, quant="q4_k_m")
        with (
            patch.object(exporter, "unpack", wraps=exporter.unpack) as unpack,
            patch.object(exporter, "merged_hf"),
            patch.object(exporter, "_convert") as convert,
            patch("shutil.which", return_value="/tools/llama-quantize"),
        ):
            exporter.prepare_bundle(args)
        unpack.assert_called_once()
        self.assertEqual(convert.call_args.args[0][0], "/tools/llama-quantize")

    def test_offline_preparation_can_use_installed_tools_without_managed_scripts(self):
        from grad_trainer import exporter

        args = dict(bundle=self.bundle, output=self.root / "out", action="prepare_bundle", converter=None,
                    quantizer_dir=self.root, quant="q4_k_m", offline=True)
        with (
            patch.object(exporter, "merged_hf"),
            patch.object(exporter, "_convert") as convert,
            patch("shutil.which", side_effect=lambda name, **_: "/tools/" + name),
        ):
            exporter.prepare_bundle(args)
        self.assertEqual([call.args[0][0] for call in convert.call_args_list],
                         ["/tools/convert_hf_to_gguf.py", "/tools/llama-quantize"])

    def test_changed_archive_is_rejected_before_publication(self):
        from grad_trainer import exporter

        import hashlib

        expected = hashlib.sha256(self.bundle.read_bytes()).hexdigest()
        original = exporter.unpack

        def change(stream, files):
            with self.bundle.open("ab") as bundle:
                bundle.write(b"changed")
            return original(stream, files)

        with patch.object(exporter, "unpack", side_effect=change):
            with self.assertRaisesRegex(ValueError, "changed"):
                exporter.prepare_bundle(dict(bundle=self.bundle, action="inspect_bundle", sha256=expected))

    def test_ollama_uses_explicit_quantization(self):
        def run(cmd, **kwargs):
            self.assertEqual(kwargs["env"]["PATH"], "/caller/bin")
            if cmd[0] == "llama-quantize":
                self.assertEqual(cmd[-1], "Q5_K_M")
                Path(cmd[2]).write_bytes(b"converted")

        with (
            patch.dict(os.environ, {"GRAD_TOOL_PATH": "/caller/bin"}),
            patch("grad_trainer.exporter.merged_hf"),
            patch("shutil.which", side_effect=lambda name, **_: name),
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
        ):
            direct._run(io.StringIO())
        api.create_repo.assert_called_once_with(repo_id="owner/new", private=True, exist_ok=False)
        api.upload_folder.assert_called_once_with(repo_id="owner/new", folder_path=str(out))
        self.assertFalse((out / "eval_report.json").exists())

    def test_pinned_hf_train_split_is_passed_to_the_planner(self):
        rows = [{"prompt": "test", "id": None, "messages": [{"role": "user", "tool_calls": None}]}]
        load = Mock(return_value=rows)

        path = self.root / "records.jsonl"
        with patch.dict(sys.modules, {"datasets": types.SimpleNamespace(load_dataset=load)}):
            direct.fetch("hf://owner/data@rev", path)
            self.assertEqual(json.loads(path.read_text()), {"prompt": "test", "messages": [{"role": "user"}]})
        load.assert_called_once_with("owner/data", revision="rev", split="train")

    def test_native_stdout_cannot_corrupt_protocol_and_allocator_precedes_device_probe(self):
        code = """
import os
from grad_trainer import direct

def probe(_):
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == direct.ALLOC_CONF
    os.write(1, b"native diagnostic")
    return direct.Device("cpu", "test")

direct.resolve_device = probe
direct.main()
"""
        env = os.environ.copy()
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=Path(direct.__file__).parents[1], env=env,
            text=True, capture_output=True, input='{"action":"device"}', check=True,
        )
        self.assertEqual(json.loads(result.stdout)["name"], "test")
        self.assertIn("native diagnostic", result.stderr)

    def test_registered_worker_retries_a_brief_lock_probe(self):
        root = self.tmpdir()
        request = {"action": "local_worker", "registered": True, "url": "http://localhost", "key": "fixture"}
        with (
            patch.dict(os.environ, GRAD_TRAINER_DEVICE="cpu", GRAD_WORKDIR=str(root), GRAD_DRAIN_PATH=str(root / "drain")),
            patch("grad_trainer.worker.main") as worker,
            patch("sys.stdin", io.StringIO(json.dumps(request))),
            patch("fcntl.flock", side_effect=[BlockingIOError(), None]) as lock,
        ):
            direct._run(io.StringIO())
        self.assertEqual(lock.call_count, 2)
        worker.assert_called_once()

    def test_native_worker_registers_for_local_drain(self):
        request = {
            "action": "worker", "url": "http://localhost", "key": "fixture",
            "s3_port": 9000, "marker": "test/generation", "generation": "fixture-generation",
        }

        def check():
            self.assertEqual(os.environ["GRAD_LOCAL_WORKER_MARKER"], "test/generation")
            self.assertEqual(os.environ["GRAD_LOCAL_WORKER_GENERATION"], "fixture-generation")
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "caller-override")

        with (
            patch.dict(os.environ, {"GRAD_TRAINER_DEVICE": "cpu", "PYTORCH_CUDA_ALLOC_CONF": "caller-override"}),
            patch("grad_trainer.worker.main", side_effect=check) as worker,
            patch("sys.stderr", io.StringIO()),
            patch("sys.stdin", io.StringIO(json.dumps(request))),
        ):
            direct._run(io.StringIO())
        worker.assert_called_once()


class ServingTests(TorchCase):
    def test_adapter_loads_the_bundle_revision_even_after_the_catalog_pin_changes(self):
        from grad_trainer.exporter import load_adapter

        revision = "a" * 40
        folder = self.tmpdir()
        snapshot = folder / "snapshots" / revision
        snapshot.mkdir(parents=True)
        repo = "Qwen/Qwen3.5-2B"
        manifest = {"base_model": repo.lower(), "base_model_revision": revision}
        (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": repo}))
        with (
            patch.dict(os.environ, {"GRAD_MODEL_PATHS": "", "GRAD_MODELS_MIRROR": "", "HF_HUB_OFFLINE": "1"}),
            patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as download,
            patch("grad_trainer.backends.torch_common.load_causal_lm"),
            patch("grad_trainer.backends.torch_common.load_tokenizer"),
            patch("peft.PeftModel.from_pretrained"),
        ):
            _, _, resolved = load_adapter(manifest, folder)
            self.assertEqual(resolved.path, snapshot)
            self.assertEqual(download.call_args.args[0], repo)
            self.assertEqual(download.call_args.kwargs["revision"], revision)
            self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_local_serving_uses_bundle_prompt_settings_and_real_context(self):
        import torch
        from grad_trainer import dev_inference, exporter

        manifest = {
            "format": "merged_safetensors", "base_model": "google/gemma-4-e2b-it",
            "base_model_repo": "google/gemma-4-E2B-it", "base_model_revision": None,
            "thinking": "off", "preserve_thinking": True,
        }
        model = Mock(device="cpu", config=types.SimpleNamespace(max_position_embeddings=4096))
        model.eval.return_value = model
        model.generate.return_value = torch.ones((1, 2001), dtype=torch.long)
        tokenizer = Mock(eos_token_id=2, pad_token_id=0)
        tokenizer.encode.return_value = [1] * 2000
        with (
            patch("grad_trainer.exporter.unpack", return_value=manifest),
            patch("grad_trainer.backends.torch_common.load_causal_lm", return_value=model),
            patch("grad_trainer.backends.torch_common.load_tokenizer", return_value=tokenizer),
            patch("grad_trainer.dev_inference.make_handler") as handler,
            patch("grad_trainer.exporter.ThreadingHTTPServer"),
            patch("sys.stderr", io.StringIO()),
            patch("grad_trainer.templates.render_chat") as render,
        ):
            exporter.serve(Path("model.grad.tar.gz"), 8000)
            service = handler.call_args.args[0]
            request = {"model": "local", "messages": [{"role": "user", "content": "test"}], "max_tokens": 1536}
            response = service.chat(request, None)
            self.assertEqual(response["usage"]["prompt_tokens"], 2000)
            self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 1536)
            self.assertEqual(render.call_args.kwargs["template_revision"], "gemma4-e@1")
            self.assertFalse(render.call_args.kwargs["enable_thinking"])
            self.assertTrue(render.call_args.kwargs["preserve_thinking"])
            service.chat(dict(request, max_tokens=None), None)
            self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 1024)
            with self.assertRaises(dev_inference.InferenceRequestError):
                service.chat(dict(request, max_tokens=-1), None)
            service.chat(dict(request, max_tokens=5000), None)
            self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 2096)
            tokenizer.encode.return_value = [1] * 4096
            with self.assertRaises(dev_inference.InferenceRequestError) as error:
                service.chat(request, None)
            self.assertEqual(error.exception.code, "context_length_exceeded")


class PlacementTests(TempDirCase):
    def test_four_bit_plan_suggests_a_quality_comparison_without_changing_lr(self):
        for bits in (4, 8, None):
            resolved = {"warnings": [], "resolved_config": {"lr": 0.0002}}
            args = dict(action="train", engine="mlx", mlx_bits=bits, plan=True, resolved=resolved)
            with patch.object(direct, "plan", return_value=resolved), patch.object(direct, "_check_mlx"):
                result = direct.train(args, Mock(), io.StringIO())
            self.assertEqual(result["resolved_config"]["lr"], 0.0002)
            self.assertEqual(any("--lr-scale" in w for w in result["warnings"]), bits == 4)

    def test_cpu_disables_worker_auto_probe(self):
        with patch.dict(os.environ, {"GRAD_WORKER_GPU": "stale"}):
            cpu = placement.resolve_device("cpu")
            cpu.activate()
            self.assertTrue(cpu.name)
            self.assertNotIn("GRAD_WORKER_GPU", os.environ)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")

    def test_portable_device_preserves_backend_and_logical_index(self):
        gpu = Hardware("rocm", "cuda:1", "fixture GPU", 24 * 2**30)
        with patch("grad_trainer.placement.select", return_value=gpu), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,2"}):
            device = placement.resolve_device("rocm:1")
            device.activate()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,2")
            self.assertEqual(os.environ["GRAD_TRAINER_DEVICE"], "rocm:1")
            self.assertEqual(device.memory_gib, 24)

    def test_direct_and_queued_memory_budgets_round_down_together(self):
        gpu = Hardware("mps", "mps", "fixture GPU", 16 * 2**30 - 1)
        with patch("grad_trainer.placement.select", return_value=gpu):
            device = placement.resolve_device("mps")
        self.assertEqual(device.memory_gib, 15.9)
        self.assertEqual(device.memory_gib, gpu.gpu()["memory_gb"])

    def test_prepare_torch_preserves_rocm_selector_and_probes_cuda_target(self):
        request = {"action": "prepare_training", "engine": "torch"}
        torch = Mock()
        output = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(request))),
            patch.dict(os.environ, {"GRAD_TRAINER_DEVICE": "rocm:1"}),
            patch.dict(sys.modules, {"torch": torch, "peft": Mock(), "transformers": Mock()}),
            patch.object(placement, "select", return_value=Hardware("rocm", "cuda:1", "fixture", 24 * 2**30)),
        ):
            direct._run(output)
        torch.ones.assert_called_once_with(1, device="cuda:1")
        self.assertEqual(json.loads(output.getvalue())["id"], "rocm:1")

    def test_managed_metal_preview_uses_the_same_budget_without_torch(self):
        request = {"action": "train", "plan": True, "resolved": {"warnings": []}}
        with (
            patch("sys.argv", ["-c", "/trainer", "--metal-preview"]),
            patch("sys.stdin", io.StringIO(json.dumps(request))),
            patch.dict(os.environ, {"GRAD_TRAINER_DEVICE": "auto"}),
            patch.object(placement, "_metal_working_set", return_value=32 * 2**30 - 1),
            patch.object(placement, "select", side_effect=AssertionError("unexpected PyTorch probe")),
        ):
            output = io.StringIO()
            direct._run(output)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["device"], {"id": "mps", "name": "Apple Metal", "memory_gib": 15.9})
        self.assertIn("macOS", plan["warnings"][-1])

    def test_metal_preview_only_falls_back_to_cpu_for_auto(self):
        with patch.object(placement, "_metal_working_set", return_value=None):
            self.assertEqual(placement.preview_metal("auto").id, "cpu")
            with self.assertRaisesRegex(RuntimeError, "No Metal device"):
                placement.preview_metal("mps")

    def test_metal_probe_error_only_falls_back_for_auto(self):
        with patch.object(placement, "_metal_working_set", side_effect=OSError("missing framework")):
            self.assertEqual(placement.preview_metal("auto").id, "cpu")
            with self.assertRaisesRegex(RuntimeError, "missing framework"):
                placement.preview_metal("mps")

    def test_local_plan_suppresses_hosted_duration(self):
        plan = direct.plan({"warnings": [], "estimated_duration_s": 42}, placement.Device("mps", "Apple Metal"))
        self.assertEqual(plan["estimated_duration_s"], 0)

    def test_mac_local_estimate_takes_precedence_over_catalog_minimum(self):
        gpu = placement.Device("mps", "Apple Metal", 8)
        plan = direct.plan({"warnings": [], "min_gpu_memory_gb": 16, "local_data": {}}, gpu)
        self.assertFalse(any("below the estimated" in w for w in plan["warnings"]))
        self.assertEqual(plan["min_gpu_memory_gb"], 16)

    def test_plan_warns_when_selected_gpu_is_too_small(self):
        gpu = placement.Device("cuda:1", "fixture GPU", 12)
        plan = direct.plan({"warnings": [], "min_gpu_memory_gb": 16}, gpu)
        self.assertEqual(plan["device"]["memory_gib"], 12)
        self.assertIn("cuda:1 has 12 GiB", plan["warnings"][-1])

    def test_only_auto_falls_back_to_cpu(self):
        with patch("grad_trainer.placement.select", return_value=Hardware("cpu", "cpu", "CPU", 0)):
            self.assertEqual(placement.resolve_device("auto").id, "cpu")
        with patch("grad_trainer.placement.select", side_effect=RuntimeError("unavailable")):
            with self.assertRaises(RuntimeError):
                placement.resolve_device("cuda")
        with self.assertRaises(ValueError):
            placement.resolve_device("unknown")
