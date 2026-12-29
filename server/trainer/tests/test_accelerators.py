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

    def test_qwen_conv_is_local_to_the_layer_and_preserves_cache_dispatch(self):
        import sys
        from types import SimpleNamespace

        import torch
        import torch.nn.functional as F
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5TextConfig

        from grad_trainer.backends import qwen_kernels

        config = Qwen3_5TextConfig(
            hidden_size=16, linear_num_key_heads=1, linear_num_value_heads=1,
            linear_key_head_dim=8, linear_value_head_dim=8, num_hidden_layers=1,
            layer_types=["linear_attention"],
        )
        layer = Qwen3_5GatedDeltaNet(config, 0).bfloat16().requires_grad_(False)
        other = Qwen3_5GatedDeltaNet(config, 0)
        function_name = "causal_conv1d_forward"
        original = layer._kernel_funcs[function_name]
        untouched = other._kernel_funcs[function_name]

        def convolution(x, weight, bias):
            self.assertEqual(x.shape, (2, 9, 24))
            out = F.conv1d(x.transpose(1, 2), weight[:, None], bias, padding=3, groups=24)
            return out[:, :, :9].transpose(1, 2), None

        kernel = Mock(side_effect=convolution)
        package = SimpleNamespace(causal_conv1d=kernel)
        with patch("importlib.util.find_spec", return_value=None), patch.dict(
            sys.modules, {"fla.modules.causal_conv1d": package}
        ):
            qwen_kernels.install(layer)
            qwen_kernels.install(layer)
        self.assertIs(other._kernel_funcs[function_name], untouched)
        wrapper = layer._kernel_funcs[function_name]
        self.assertIs(wrapper.original, original)
        x = torch.randn(2, 9, 24, dtype=torch.bfloat16, requires_grad=True).transpose(1, 2)
        expected = original(layer.conv1d, x, None, 0, activation="silu")
        with patch.object(qwen_kernels, "nvidia", return_value=True):
            torch.testing.assert_close(wrapper(layer.conv1d, x, None, 0, activation="silu"), expected)
            kernel.assert_not_called()
        with patch.object(qwen_kernels, "nvidia", return_value=True), patch.object(qwen_kernels, "_MIN_ELEMENTS", 0):
            actual = wrapper(layer.conv1d, x, None, 0, activation="silu")
            torch.testing.assert_close(actual, expected)
            for out in (actual, expected):
                self.assertTrue(out.requires_grad)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))
            cache = object()
            with patch.object(original, "forward", return_value=expected) as fallback:
                wrapper(layer.conv1d, x, cache, 0, activation="silu")
                fallback.assert_called_once_with(layer.conv1d, x, cache, 0, activation="silu")
                for register in (layer.conv1d.register_forward_hook, layer.conv1d.register_full_backward_hook):
                    with self.subTest(hook=register.__name__), register(lambda *_: None):
                        fallback.reset_mock()
                        wrapper(layer.conv1d, x, None, 0, activation="silu")
                        fallback.assert_called_once_with(layer.conv1d, x, None, 0, activation="silu")
                for key in ("cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k", "seq_idx", "position_ids"):
                    kwargs = {key: torch.tensor([0, 4, 9])}
                    wrapper(layer.conv1d, x, None, 0, activation="silu", **kwargs)
                    fallback.assert_called_with(layer.conv1d, x, None, 0, activation="silu", **kwargs)
                from peft import LoraConfig
                from peft.tuners.lora.layer import Conv1d

                with self.assertWarnsRegex(UserWarning, "groups"):
                    adapted = Conv1d(layer.conv1d, "default", LoraConfig(), r=24)
                wrapper(adapted, x, None, 0, activation="silu")
                fallback.assert_called_with(adapted, x, None, 0, activation="silu")
        kernel.assert_called_once()

    def test_qwen_norms_only_fuse_bf16_training_and_preserve_parameters(self):
        import sys
        from types import SimpleNamespace

        import torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated

        from grad_trainer.backends import qwen_kernels

        norm = Qwen3_5RMSNorm(8, eps=1e-5)
        gated = Qwen3_5RMSNormGated(8, eps=1e-4)
        model = torch.nn.ModuleList([norm, gated]).bfloat16().requires_grad_(False)
        norm.weight.fill_(0.25)
        params = dict(model.named_parameters())
        x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
        gate = torch.randn_like(x)
        expected = norm(x), gated(x, gate)
        rms = Mock(return_value=expected[0])
        silu = Mock(return_value=expected[1])
        with patch.dict(sys.modules, {
            "fla.modules.norm.layernorm": SimpleNamespace(rms_norm=rms),
            "fla.modules.norm.fused_norm_gate": SimpleNamespace(rms_norm_gated=silu),
        }):
            qwen_kernels.install(model)
            qwen_kernels.install(model)
        self.assertEqual(params, dict(model.named_parameters()))
        with patch.object(qwen_kernels, "nvidia", return_value=True):
            torch.testing.assert_close((norm(x), gated(x, gate)), expected)
            with patch.object(torch, "is_autocast_enabled", return_value=True):
                norm(x.float())
                gated(x, gate.float())
                rms.assert_not_called()
                silu.assert_not_called()
                with torch.no_grad():  # checkpointed first pass
                    norm(x)
                    gated(x, gate)
                torch.testing.assert_close(rms.call_args.args[1], norm.weight.float() + 1)
                self.assertEqual(rms.call_args.kwargs["eps"], norm.eps)
                silu.assert_called_once_with(x, gate, gated.weight, None, eps=gated.variance_epsilon)
                model.eval()  # frozen base without checkpointing
                norm(x)
                gated(x, gate)
                with torch.no_grad():  # scoring
                    norm(x)
                    gated(x, gate)
                self.assertEqual((rms.call_count, silu.call_count), (3, 3))

    def test_bf16_policy_is_limited_to_validated_models(self):
        from types import SimpleNamespace

        import torch
        from grad_trainer.backends import lora_kernels, qwen_kernels, torch_common as tc
        from grad_trainer.backends.runtime import AdapterPrecision

        device = torch.device("cuda:1")
        model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5"), dtype=torch.bfloat16)
        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)) as capability,
            patch.object(lora_kernels, "install") as projections,
            patch.object(qwen_kernels, "install") as hybrid,
        ):
            self.assertFalse(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
            capability.assert_called_once_with(device)
            projections.assert_not_called()
            hybrid.assert_not_called()
            capability.return_value = (8, 0)
            with patch.object(torch.version, "hip", "6.0"):
                self.assertFalse(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
                capability.assert_called_once_with(device)
            self.assertFalse(AdapterPrecision.configure(device, None, {}, sample_only=True).bf16)
            self.assertFalse(AdapterPrecision.configure(device, model, {"train_multimodal_projector": True}, sample_only=False).bf16)
            model.is_loaded_in_4bit = True
            self.assertFalse(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
            model.is_loaded_in_4bit = False
            model.is_quantized = True
            self.assertFalse(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
            model.is_quantized = False
            model.config.model_type = "other"
            self.assertFalse(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
            projections.assert_not_called()
            model.config.model_type = "qwen3"
            self.assertTrue(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
            projections.assert_called_once_with(model)
            hybrid.assert_not_called()
            model.config.model_type = "qwen3_5"
            self.assertTrue(AdapterPrecision.configure(device, model, {}, sample_only=False).bf16)
            hybrid.assert_called_once_with(model)

    def test_adapter_projection_preserves_weights_and_respects_peft_dispatch(self):
        import torch
        from peft import LoraConfig
        from peft.helpers import disable_input_dtype_casting
        from peft.tuners.lora.layer import Linear

        from grad_trainer.backends import lora_kernels, torch_common as tc

        base = torch.nn.Linear(8, 12, bias=False).bfloat16().requires_grad_(False)
        layer = Linear(base, "default", config=LoraConfig(r=4, lora_alpha=8), r=4, lora_alpha=8)
        a, b = layer.lora_A["default"].float(), layer.lora_B["default"].float()
        torch.nn.init.normal_(b.weight, std=0.1)
        x = torch.randn(2, 5, 8, dtype=torch.bfloat16, requires_grad=True)
        params = dict(layer.named_parameters())
        with disable_input_dtype_casting(layer), torch.autocast("cpu", dtype=torch.bfloat16):
            expected = layer(x)
            lora_kernels.install(layer)
            lora_kernels.install(layer)
            with patch.object(tc, "nvidia", return_value=True), patch.object(torch, "addmm", wraps=torch.addmm) as mm:
                actual = layer(x)
                mm.assert_called_once()
                self.assertEqual(params, dict(layer.named_parameters()))
                torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.016)
                grads = [torch.autograd.grad(out.sum(), (x, a.weight, b.weight)) for out in (actual, expected)]
                torch.testing.assert_close(*grads)
                with b.register_forward_hook(lambda m, args, output: output * 0):
                    torch.testing.assert_close(layer(x), base(x))
                layer.enable_adapters(False)
                torch.testing.assert_close(layer(x), base(x))
                mm.assert_called_once()

    def test_bf16_frozen_head_only_fuses_unmodified_logits(self):
        import sys
        from types import SimpleNamespace

        import torch
        import torch.nn.functional as F

        from grad_trainer.backends import torch_common as tc

        def ce(logits, targets, *, inplace_backward):
            self.assertTrue(inplace_backward)
            self.assertEqual(logits.dtype, torch.bfloat16)
            return F.cross_entropy(logits.float(), targets, reduction="none"), None

        head = torch.nn.Linear(8, 32, bias=False).bfloat16().requires_grad_(False)
        x = torch.randn(7, 8, dtype=torch.bfloat16, requires_grad=True)
        y = torch.arange(7)
        logits = head(x).float()
        expected = F.cross_entropy(logits, y, reduction="none")
        kernel = Mock(side_effect=ce)
        with patch.object(tc, "nvidia", return_value=True), patch.dict(
            sys.modules, {"fla.modules.fused_cross_entropy": SimpleNamespace(cross_entropy_loss=kernel)}
        ):
            self.assertFalse(tc._frozen_linear(head, x))
            with patch.object(torch, "is_autocast_enabled", return_value=True), patch.object(
                torch.cuda, "get_device_capability", return_value=(7, 5)
            ) as capability:
                fallback, _ = tc.chunked_cross_entropy(head, x, y, chunk=4)
                capability.assert_called_once_with(x.device)
                kernel.assert_not_called()
                torch.testing.assert_close(fallback, expected)

                capability.return_value = (8, 0)
                self.assertFalse(tc._frozen_linear(head, x, softcap=5.0))
                self.assertFalse(tc._frozen_linear(head, x, temperature=0.5))
                actual, right = tc.chunked_cross_entropy(head, x, y, chunk=4)
                head.requires_grad_(True)
                self.assertFalse(tc._frozen_linear(head, x))
        self.assertEqual(kernel.call_count, 2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(right, logits.argmax(-1) == y)
        scales = torch.tensor([1., -1., 0., 0.5, 2., -2., 1.])
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, scales)[0], torch.autograd.grad(expected, x, scales)[0],
        )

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
