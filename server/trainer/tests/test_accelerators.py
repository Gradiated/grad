"""Portable execution contracts that can also run on the CPU-only CI worker."""

from unittest.mock import Mock, patch

from helpers import QWEN_ID, TorchCase


class AcceleratorTests(TorchCase):
    def test_selected_backend_trains_samples_and_resumes_a_real_adapter(self):
        import torch
        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.losses import CrossEntropy
        from grad_trainer.session import _sync

        device = tc.pick_device()
        adapter = {"kind": "lora", "rank": 4, "alpha": 8}
        directory = self.tmpdir()
        engine = LoraEngine.load(QWEN_ID, adapter, device=device, seed=3)
        self.addCleanup(engine.close)
        self.assertTrue(all(p.device.type == device.type for p in engine.params.values()))
        datum, _ = engine.render([{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}])
        engine.forward_backward([datum], CrossEntropy())
        engine.optim_step(AdamW(lr=0.001))
        engine.save_state(directory, last_applied_seq=2)
        before = tc.rng_state()
        prompt = [datum.tokens.tolist()]
        engine.sample(prompt, num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, seed=7)
        _sync(device)
        after = tc.rng_state()
        self.assertTrue(torch.equal(before["torch"], after["torch"]))
        if device.type != "cpu":
            self.assertTrue(torch.equal(before["accelerator"]["rng"], after["accelerator"]["rng"]))
        resumed = LoraEngine.load(QWEN_ID, adapter, device=device, seed=9, adapter_dir=directory)
        self.addCleanup(resumed.close)
        self.assertEqual(resumed.load_state(directory)["last_applied_seq"], 2)
        for key, param in engine.params.items():
            self.assertEqual(resumed.params[key].device, param.device)
            self.assertTrue(torch.equal(resumed.params[key], param))

    def test_loss_diagnostics_stay_on_devices_without_fp64(self):
        import torch
        from grad_trainer import losses

        # Use CPU storage with a device that refuses FP64. Tensor operations
        # preserve the subclass, including comparisons and segment reductions.
        class SinglePrecision(torch.Tensor):
            @property
            def device(self):
                return torch.device(backend)

            def double(self):
                raise AssertionError("FP64 requested")

        for backend in ("mps", "xpu"):
            lp = torch.tensor([-1.0, -2.0]).as_subclass(SinglePrecision)
            self.assertEqual(losses._stat(lp).dtype, torch.float32)
            values = {"slp": lp, "ref_lp": lp, "adv": lp, "w": -lp}
            for loss in (losses.GRPOKL(), losses.StableReinforce(), losses.CISPO(), losses.KLAnchor()):
                with self.subTest(backend=backend, loss=loss.name):
                    self.assertTrue(loss.stats(lp, values, entropy=-lp))
            for loss in (losses.SimPO(), losses.ORPO(), losses.NPO(), losses.KTO()):
                with self.subTest(backend=backend, loss=loss.name):
                    self.assertTrue(loss.stats(lp, values, segment=torch.arange(2)))
        self.assertEqual(losses._stat(torch.ones(1)).dtype, torch.float64)

    def test_session_waits_for_the_selected_device(self):
        import torch
        from grad_trainer import session

        with patch.object(torch.accelerator, "synchronize") as synchronize:
            session._sync(torch.device("cpu"))
            synchronize.assert_not_called()
            for name in ("cuda:1", "mps", "xpu:1"):
                session._sync(torch.device(name))
                synchronize.assert_called_with(torch.device(name))

    def test_checkpoint_rng_follows_the_selected_device_and_ignores_incompatible_streams(self):
        import torch
        from grad_trainer.backends import torch_common as tc

        for backend, hip in (("cuda", None), ("cuda", "7.0"), ("xpu", None), ("mps", None)):
            runtime = Mock()
            stream = torch.tensor([1, 2, 3], dtype=torch.uint8)
            runtime.get_rng_state.return_value = stream
            with (
                self.subTest(backend=backend, hip=hip),
                patch.object(tc, "active_accelerator", return_value=(backend, runtime)),
                patch.object(torch.version, "hip", hip),
            ):
                state = tc.rng_state()
                tc.set_rng_state(state)
                runtime.set_rng_state.assert_called_once_with(stream)
                runtime.reset_mock()
                runtime.current_device.return_value = 1
                tc.set_rng_state({"python": state["python"], "torch": state["torch"], backend: stream if backend == "mps" else [stream]})
                runtime.set_rng_state.assert_called_once_with(stream)
                runtime.reset_mock()
                state["accelerator"]["backend"] = "rocm" if not hip else "cuda"
                tc.set_rng_state(state)
                runtime.set_rng_state.assert_not_called()

    def test_cleanup_and_diagnostics_use_the_active_allocator(self):
        from grad_trainer import gpu

        for backend in ("xpu", "mps"):
            runtime = Mock()
            runtime.current_allocated_memory.return_value = 2**30
            runtime.get_device_properties.return_value = Mock(total_memory=2**31)
            runtime.max_memory_allocated.return_value = 2**30
            with patch.object(gpu, "active_accelerator", return_value=(backend, runtime)):
                self.assertIn("1.0 GiB allocated", gpu.describe_gpu())
                gpu.release_gpu_memory()
                runtime.empty_cache.assert_called_once_with()
                self.assertEqual(runtime.reset_peak_memory_stats.called, backend == "xpu")

    def test_gradient_checkpointing_defaults_on_for_all_accelerators(self):
        import torch
        from grad_trainer.backends import torch_common as tc
        from grad_trainer.backends.runtime import DeviceBackend
        from grad_trainer.config import parse_train_spec

        auto_spec = parse_train_spec("sft", {"model": QWEN_ID})
        off_spec = parse_train_spec("sft", {"model": QWEN_ID, "gradient_checkpointing": False})
        on_spec = parse_train_spec("sft", {"model": QWEN_ID, "gradient_checkpointing": True})

        self.assertFalse(tc.use_gradient_checkpointing(auto_spec, torch.device("cpu")))
        self.assertTrue(tc.use_gradient_checkpointing(on_spec, torch.device("cpu")))
        self.assertFalse(DeviceBackend(torch.device("cpu")).checkpointing(None))
        self.assertTrue(DeviceBackend(torch.device("cpu")).checkpointing(True))

        for name in ("cuda", "mps", "xpu"):
            dev = torch.device(name)
            with self.subTest(device=name):
                self.assertTrue(tc.use_gradient_checkpointing(auto_spec, dev))
                self.assertFalse(tc.use_gradient_checkpointing(off_spec, dev))
                self.assertTrue(DeviceBackend(dev).checkpointing(None))
                self.assertFalse(DeviceBackend(dev).checkpointing(False))

    def test_default_micro_batch_tokens_caps_apple_metal(self):
        import torch
        from grad_trainer.backends import torch_common as tc

        mps = torch.device("mps")
        cuda = torch.device("cuda")
        for params, cuda_expected in ((0.8e9, 16384), (2e9, 16384), (20e9, 8192), (32e9, 4096)):
            self.assertEqual(tc.default_micro_batch_tokens_for_params(int(params), cuda), cuda_expected)
            self.assertEqual(tc.default_micro_batch_tokens_for_params(int(params), mps), 2048)
