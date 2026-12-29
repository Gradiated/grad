"""Shared torch/transformers/peft plumbing for the real recipes."""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors.torch import load_file, save_file

from ..config import OptimizerSpec, TrainSpec
from ..devices import active_accelerator, token_budget
from ..errors import RecipeConfigError
from ..models import ResolvedModel
from .lora import DEFAULT_LORA_TARGETS as DEFAULT_LORA_TARGETS, lora_settings as lora_settings
from .text import load_tokenizer as load_tokenizer

# Multimodal-to-language projector/merger submodule path segments (Qwen3.5 visual.merger,
# Gemma 4 embed_vision/embed_audio, LLaVA/standard multi_modal_projector/mm_projector).
# Heavy vision/audio encoder backbones (visual.blocks, vision_tower, audio_tower) stay frozen.
MULTIMODAL_PROJECTOR_SUBMODULES = (
    "merger",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
    "mm_projector",
    "vision_projection",
    "audio_projection",
)
_PEFT_INTERNAL_SEGMENTS = frozenset({"base_layer", "lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"})


def setup_torch(seed: int) -> None:
    threads = os.environ.get("GRAD_TORCH_THREADS")
    if threads:
        torch.set_num_threads(max(1, int(threads)))
    random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    from ..devices import select

    return torch.device(select(os.environ.get("GRAD_TRAINER_DEVICE") or "auto").target)


def nvidia(device: torch.device) -> bool:
    return device.type == "cuda" and not torch.version.hip


def native_cuda_bf16(device: torch.device) -> bool:
    # PyTorch's BF16 support check includes emulation. Triton needs native support.
    return nvidia(device) and torch.cuda.get_device_capability(device)[0] >= 8


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def autocast(device: torch.device) -> Any:
    """bf16 autocast on CUDA (fp32 master weights stay fp32); a no-op on CPU."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def library_versions() -> dict[str, str]:
    import peft
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


def load_causal_lm(
    resolved: ResolvedModel, device: torch.device, *, packed: bool = False, safetensors_only: bool = False,
    quantization_config: Any | None = None,
) -> Any:
    """Load a causal LM. ``packed`` models take varlen packed batches on CUDA (see collate_packed)
    when every layer is softmax attention (``packable``); the rest train on padded rows.

    A multimodal checkpoint (``*ForConditionalGeneration``: Qwen3.5+, Gemma 4) loads as that
    class, the one vLLM serves, so adapter keys match the served weights; only its language
    model is trained (``apply_lora``). The attention implementation is set for the text model
    alone: some towers (Gemma 4's audio encoder) have no SDPA path.
    """
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(resolved.path), trust_remote_code=False)
    arch = next(iter(getattr(config, "architectures", None) or []), "")
    cls = getattr(transformers, arch, None) if arch.endswith("ForConditionalGeneration") else None
    if arch == "Inkling2LoopForConditionalGeneration":
        if cls is None:
            raise RecipeConfigError("Inkling requires Transformers 5.25.1 or later.")
        if quantization_config is not None:
            raise RecipeConfigError("Inkling requires the original mixed precision checkpoint.")
        model = cls.from_pretrained(
            str(resolved.path), dtype=pick_dtype(device), device_map={"": device},
            experts_implementation="grouped_mm" if nvidia(device) else "eager",
            use_safetensors=True, trust_remote_code=False,
            use_kernels=False,
        )
        model.config.use_cache = model.config.text_config.use_cache = False
        return model
    impl = VARLEN_ATTENTION if packed and packable(config) and use_varlen(device) else "sdpa"
    placement = {} if quantization_config is None else {
        "quantization_config": quantization_config,
        "device_map": {"": device},
    }
    # Use installed kernels (e.g. FLA). Transformers otherwise fetches extra
    # Hub kernels on train(), even for an already cached, offline model.
    model = (cls or AutoModelForCausalLM).from_pretrained(
        str(resolved.path),
        dtype=pick_dtype(device),
        attn_implementation={"text_config": impl} if cls is not None else impl,
        use_safetensors=True if safetensors_only else None,
        trust_remote_code=False,
        use_kernels=False,
        **placement,
    )
    model.config.use_cache = False
    return model.to(device) if quantization_config is None else model


def load_text_prefix(resolved: ResolvedModel, device: torch.device, layers: int) -> Any:
    """The text decoder's first ``layers`` layers, frozen, in eval mode: its ``last_hidden_state``
    is the raw residual stream after layer ``layers`` (the final norm is an identity).

    Only those layers' weights load; the rest of the checkpoint (later layers, a multimodal
    checkpoint's vision tower, the LM head) is never computed. A multimodal checkpoint
    (``*ForConditionalGeneration``, e.g. Qwen3.5) loads as its own class so the weight names
    match, and its language model is kept.
    """
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(resolved.path), trust_remote_code=False)
    text = config.get_text_config()
    total = int(text.num_hidden_layers)
    if not 1 <= layers <= total:
        raise RecipeConfigError(f"Model '{resolved.model_id}' has {total} layers; cannot keep the first {layers}.")
    text.num_hidden_layers = layers
    if getattr(text, "layer_types", None):
        text.layer_types = list(text.layer_types)[:layers]
    arch = next(iter(getattr(config, "architectures", None) or []), "")
    cls = getattr(transformers, arch, None) if arch.endswith("ForConditionalGeneration") else None
    model = (cls or AutoModelForCausalLM).from_pretrained(
        str(resolved.path),
        config=config,
        dtype=pick_dtype(device),
        attn_implementation={"text_config": "sdpa"} if cls is not None else "sdpa",
        trust_remote_code=False,
        use_kernels=False,
    )
    inner = model.model
    decoder = inner.language_model if cls is not None else inner
    decoder.norm = torch.nn.Identity()
    decoder.config.use_cache = False
    del model, inner
    return decoder.to(device).eval().requires_grad_(False)


def linear_attention_kernels_missing(config: Any, device: torch.device) -> bool:
    """Whether a model with linear-attention layers (Qwen3.5's Gated DeltaNet) would run them on
    transformers' PyTorch reference path on this GPU: correct, but several times slower than
    flash-linear-attention's kernels (``fla-core``, in the GPU image)."""
    import importlib.util

    types = set(getattr(config.get_text_config(), "layer_types", None) or ())
    return device.type == "cuda" and "linear_attention" in types and importlib.util.find_spec("fla") is None


def packable(config: Any) -> bool:
    """Whether examples can share a row: every layer is softmax attention (full or sliding window),
    which varlen cuts at example boundaries. Linear-attention layers (Qwen3.5's Gated DeltaNet)
    carry a recurrent state and a causal conv across a packed row in transformers, so those
    models train on padded rows (one example each)."""
    if getattr(config, "model_type", None) == "inkling2_loop":
        return False  # The short convolutions carry state across example boundaries.
    types = set(getattr(config.get_text_config(), "layer_types", None) or ())
    return types <= {"full_attention", "sliding_attention"}


def uses_varlen(model: Any) -> bool:
    return model.config.get_text_config()._attn_implementation == VARLEN_ATTENTION


def parameter_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def default_micro_batch_tokens_for_params(param_count: int, device: torch.device | None = None) -> int:
    """Tokens per forward/backward chunk at the defaults, by base parameter count (measured on 80 GB).

    Apple Metal trains in fp32 without fused varlen/linear-attention kernels in shared unified
    memory, so cap its automatic micro-batch chunk at 2,048 tokens (effective batch size stays
    unchanged via gradient accumulation).
    """
    return token_budget(param_count / 1e9, device.type if device is not None else None)


def default_micro_batch_tokens(model: torch.nn.Module, device: torch.device | None = None) -> int:
    """Tokens per forward/backward chunk at the defaults, by base model size (measured on 80 GB)."""
    return default_micro_batch_tokens_for_params(parameter_count(model), device=device)


# -- varlen attention -----------------------------------------------------------------------

VARLEN_ATTENTION = "grad_varlen"


def use_varlen(device: torch.device) -> bool:
    """Packed batches use varlen flash attention on CUDA; CPU (and ``GRAD_TRAINER_VARLEN=0``)
    trains padded rows."""
    if os.environ.get("GRAD_TRAINER_VARLEN", "").strip() == "0" or not nvidia(device):
        return False
    try:
        from torch.nn.attention.varlen import varlen_attn  # noqa: F401
    except ImportError:  # pragma: no cover - older torch
        return False
    return True


def varlen_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    max_length_q: int | None = None,
    sliding_window: int | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """transformers attention for one packed row ``[1, H, T, D]`` cut at ``cu_seq_lens_q``.

    Causal within each example (within the layer's ``sliding_window`` when it has one: a token
    sees itself and the ``window - 1`` before it, as transformers' masks), nothing across
    examples, and no cross-example mask. CUDA flash attention requires half precision
    and head dimensions up to 256. Other inputs run SDPA per example.
    """
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if cu_seq_lens_q is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, sliding_window=sliding_window, **kwargs
        )
    q, k, v = (t[0].transpose(0, 1) for t in (query, key, value))  # [T, H, D]
    # Quantized projections can return FP32 even with bf16 internal compute.
    if (
        q.is_cuda and not torch.version.hip and q.shape[-1] <= 256
        and q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
    ):
        from torch.nn.attention.varlen import varlen_attn

        cu = cu_seq_lens_q.to(device=q.device, dtype=torch.int32)
        out = varlen_attn(
            q.contiguous(), k.contiguous(), v.contiguous(), cu, cu, int(max_length_q or q.shape[0]),
            int(max_length_q or q.shape[0]), scale=scaling, window_size=(sliding_window - 1 if sliding_window else -1, 0),
            enable_gqa=True,
        )
        return out.unsqueeze(0), None
    bounds = [int(b) for b in cu_seq_lens_q.tolist()]
    parts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        mask = None
        if sliding_window and b - a > sliding_window:
            pos = torch.arange(b - a, device=q.device)
            gap = pos[:, None] - pos[None, :]
            mask = (gap >= 0) & (gap < sliding_window)
        parts.append(
            F.scaled_dot_product_attention(
                q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1),
                attn_mask=mask, is_causal=mask is None, scale=scaling, enable_gqa=True,
            ).transpose(0, 1)
        )
    return torch.cat(parts).unsqueeze(0), None


def _register_varlen_attention() -> None:
    from transformers import AttentionInterface

    # No mask function is registered for it, so transformers builds no attention mask.
    AttentionInterface.register(VARLEN_ATTENTION, varlen_attention)


_register_varlen_attention()


_DEFAULT_MAX_POSITION_EMBEDDINGS = 32768


def text_max_len(config: Any, max_seq_len: int | None = None, cap: int | None = None) -> int:
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else getattr(config, "text_config", config)
    if getattr(config, "model_type", None) in ("inkling2_loop", "inkling2_loop_text"):
        cap = min(cap, 4096) if cap is not None else 4096
    fallback = cap if cap is not None else _DEFAULT_MAX_POSITION_EMBEDDINGS
    limit = int(getattr(text_cfg, "max_position_embeddings", fallback) or fallback)
    effective_limit = min(limit, cap) if cap is not None else limit
    if max_seq_len is not None and max_seq_len > 0:
        return min(max_seq_len, effective_limit)
    return effective_limit


def model_max_len(model: Any, spec: TrainSpec, cap: int | None = None) -> int:
    return text_max_len(model.config, spec.max_seq_len, cap=cap)


def _is_linear_or_lora(mod: torch.nn.Module) -> bool:
    if isinstance(mod, torch.nn.Linear):
        return True
    return isinstance(getattr(mod, "base_layer", None), torch.nn.Linear)


def multimodal_projector_modules(model: Any, decoder: str | None = None) -> list[str]:
    """Dotted paths of multimodal-to-language projector/merger Linear modules on ``model``
    (excluding the text decoder, ``lm_head``, and frozen vision/audio encoder backbones)."""
    base = base_causal_lm(model)
    dec = decoder if decoder is not None else language_model_prefix(base)
    out: list[str] = []
    for name, mod in base.named_modules():
        if not name or not _is_linear_or_lora(mod):
            continue
        if name == "lm_head" or name.startswith(dec + "."):
            continue
        parts = name.split(".")
        if any(p in _PEFT_INTERNAL_SEGMENTS for p in parts):
            continue
        if any(p in MULTIMODAL_PROJECTOR_SUBMODULES for p in parts):
            out.append(name)
    return sorted(out)


def targets_have_projector_submodules(targets: Iterable[str]) -> bool:
    """Heuristic check for multimodal projector/merger target names without loading model weights."""
    return any(
        part in MULTIMODAL_PROJECTOR_SUBMODULES
        for t in targets
        for part in str(t).split(".")
    )


def adapter_has_projector_targets(model: Any, targets: Iterable[str]) -> bool:
    """Whether ``targets`` includes any multimodal projector/merger module of ``model``."""
    target_set = {str(t) for t in targets}
    if not target_set:
        return False
    if model is None:
        return targets_have_projector_submodules(target_set)
    return bool(target_set & set(multimodal_projector_modules(model)))


def applied_lora_settings(model: Any, adapter: dict[str, Any]) -> dict[str, Any]:
    """Resolved LoRA settings from an adapted ``PeftModel`` (including projector targets)."""
    settings = lora_settings(adapter)
    peft_cfg = (getattr(model, "peft_config", None) or {}).get("default")
    if peft_cfg is not None and getattr(peft_cfg, "target_modules", None):
        targets = sorted(str(t) for t in peft_cfg.target_modules)
        settings["target_modules"] = targets
        if adapter_has_projector_targets(model, targets):
            settings["train_multimodal_projector"] = True
    return settings


def is_quantized(model: Any) -> bool:
    """Prequantized bases can report bf16 without setting the four-bit flag."""
    return bool(getattr(model, "is_quantized", False) or getattr(model, "is_loaded_in_4bit", False))


def _enable_gradient_checkpointing(model: Any, *, projector: bool) -> None:
    # Qwen3.5 text blocks take a differentiable hidden state and return one
    # tensor. Reentrant replay avoids recording their forward graphs on CUDA.
    # Keep the more general path for quantized bases and trainable vision towers.
    reentrant = (
        model.config.model_type == "qwen3_5"
        and nvidia(model.device)
        and not is_quantized(model)
        and not projector
    )
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": reentrant})
    else:  # transformers before the rename
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.enable_input_require_grads()
    # from_pretrained returns the model in eval mode, and transformers only checkpoints layers
    # while `module.training` is True; without this, checkpointing is silently a no-op.
    # Dropout stays off: LoRA dropout is 0.0 and the Qwen3 configs set attention_dropout=0.
    model.train()


def apply_lora(model: Any, adapter: dict[str, Any], gradient_checkpointing: bool = False) -> Any:
    from peft import LoraConfig, get_peft_model

    settings = lora_settings(adapter)
    decoder = language_model_prefix(model)
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name.startswith(decoder + ".")}
    if getattr(model.config, "model_type", None) == "inkling2_loop":
        if settings["rank"] > 32:
            raise RecipeConfigError("Inkling supports LoRA rank at most 32.")
        targets = adapter.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]
        allowed = {f"{p}_proj.linear" for p in "qkvo"}
        settings["target_modules"] = [t if t in allowed else f"{t}.linear" for t in targets]
        if set(settings["target_modules"]) - allowed or settings["train_multimodal_projector"]:
            raise RecipeConfigError("Inkling supports text attention LoRA only.")
        present = {".".join(name.split(".")[-2:])
                   for name, _ in model.named_modules() if name.startswith(decoder + ".") and name.endswith(".linear")}
    missing = [t for t in settings["target_modules"] if t not in present]
    if missing:
        raise RecipeConfigError(f"LoRA target modules not found in the base model: {missing}.")
    target_modules = list(settings["target_modules"])
    allowed_patterns = [rf"{re.escape(decoder)}\."]
    if settings["train_multimodal_projector"]:
        projectors = multimodal_projector_modules(model, decoder)
        if not projectors:
            raise RecipeConfigError(
                "train_multimodal_projector=True requires a multimodal model with projector/merger linear layers."
            )
        target_modules = sorted(set(target_modules) | set(projectors))
        allowed_patterns.extend(rf"{re.escape(p)}$" for p in projectors)
    config = LoraConfig(
        r=settings["rank"],
        lora_alpha=settings["alpha"],
        target_modules=target_modules,
        # Only the language model (plus multimodal projector/merger layers when
        # train_multimodal_projector=True) trains; vision/audio encoder backbones stay frozen.
        exclude_modules=rf"(?!({'|'.join(allowed_patterns)})).*",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if gradient_checkpointing:
        _enable_gradient_checkpointing(model, projector=settings["train_multimodal_projector"])
    peft_model = get_peft_model(model, config)
    if gradient_checkpointing:
        peft_model.train()
    return peft_model


def language_model_prefix(model: Any) -> str:
    """The module path of the text decoder (``model`` for Qwen3, ``model.language_model`` for a
    multimodal checkpoint)."""
    decoder = model.get_decoder()
    return next(name for name, module in model.named_modules() if module is decoder)


def validate_lora_adapter_dir(
    adapter_dir: Path, adapter: dict[str, Any], resolved: ResolvedModel, *, model: Any = None
) -> dict[str, Any]:
    """Validate an adapter directory's ``adapter_config.json`` against ``adapter`` and ``resolved``.

    Works with ``model=None`` so ``sample_only`` vLLM sessions can validate a starting adapter
    before deciding whether PyTorch weights need to be loaded.
    """
    try:
        config = json.loads((adapter_dir / "adapter_config.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RecipeConfigError("The starting artifact has no readable adapter_config.json.") from exc
    expected = lora_settings(adapter)
    if config.get("peft_type") != "LORA" or (config.get("r"), config.get("lora_alpha")) != (
        expected["rank"],
        expected["alpha"],
    ):
        raise RecipeConfigError(
            f"The starting artifact is not a LoRA adapter with rank {expected['rank']} and alpha {expected['alpha']}."
        )
    if config.get("base_model_name_or_path") != resolved.repo:
        raise RecipeConfigError(
            f"The starting adapter was trained on '{config.get('base_model_name_or_path')}', not '{resolved.repo}'."
        )
    saved_targets = sorted(config.get("target_modules") or [])
    has_projector = adapter_has_projector_targets(model, saved_targets)
    if "train_multimodal_projector" in adapter and bool(adapter["train_multimodal_projector"]) != has_projector:
        raise RecipeConfigError(
            f"The starting adapter has train_multimodal_projector={has_projector}, "
            f"not {bool(adapter['train_multimodal_projector'])}."
        )
    return {
        **expected,
        "target_modules": saved_targets,
        "train_multimodal_projector": has_projector,
    }


def load_lora(
    model: Any, adapter_dir: Path, adapter: dict[str, Any], resolved: ResolvedModel, gradient_checkpointing: bool = False
) -> tuple[Any, dict[str, Any]]:
    """Continued training: load a saved PEFT LoRA adapter onto its base model, trainable.

    Returns the model and the adapter's LoRA settings (rank, alpha, target modules and
    train_multimodal_projector).
    """
    from peft import PeftModel

    resolved_lora = validate_lora_adapter_dir(adapter_dir, adapter, resolved, model=model)
    if gradient_checkpointing:
        _enable_gradient_checkpointing(model, projector=resolved_lora["train_multimodal_projector"])
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    if gradient_checkpointing:
        peft_model.train()
    return peft_model, resolved_lora


def use_gradient_checkpointing(spec: TrainSpec, device: torch.device) -> bool:
    value = spec.raw.get("gradient_checkpointing", "auto")
    if value == "auto":
        return device.type != "cpu"
    return bool(value)


def base_causal_lm(model: Any) -> Any:
    """The transformers CausalLM inside a PeftModel (LoRA layers are injected in place)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def trainable_named(module: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in module.named_parameters() if p.requires_grad}


def save_named(params: dict[str, torch.Tensor], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_file({n: t.detach().to("cpu").contiguous() for n, t in params.items()}, str(directory / "weights.safetensors"))


def load_named(params: dict[str, torch.nn.Parameter], directory: Path) -> None:
    loaded = load_file(str(directory / "weights.safetensors"))
    if set(loaded) != set(params):
        raise RecipeConfigError("Saved weights don't match this model's trainable parameters.")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(loaded[name].to(param.device, param.dtype))


@contextlib.contextmanager
def accumulate_gradients(params: dict[str, torch.nn.Parameter]) -> Iterator[None]:
    """Commit a trainer operation only after the whole backward pass succeeds."""
    pending = {name: p.grad for name, p in params.items()}
    for p in params.values():
        p.grad = None
    try:
        yield
        for name, p in params.items():
            before = pending[name]
            if before is not None:
                p.grad = before if p.grad is None else p.grad.add_(before)
    except BaseException:
        for name, p in params.items():
            p.grad = pending[name]
        raise


def make_optimizer(params: Iterable[torch.nn.Parameter], spec: TrainSpec) -> torch.optim.Optimizer:
    return adamw(params, spec.lr, spec.optimizer)


def adamw(params: Iterable[torch.nn.Parameter], lr: float, opt: OptimizerSpec) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        list(params), lr=lr, betas=opt.betas, weight_decay=opt.weight_decay, eps=opt.eps
    )


def optimizer_step(
    optimizer: torch.optim.Optimizer, params: Sequence[torch.nn.Parameter], lr: float, grad_clip: float
) -> float:
    grads = [p for p in params if p.grad is not None]
    if grad_clip > 0:
        norm = torch.nn.utils.clip_grad_norm_(grads, grad_clip)
    else:
        norm = torch.norm(torch.stack([g.grad.detach().norm() for g in grads])) if grads else torch.tensor(0.0)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


def _rng_backend() -> tuple[str, Any] | None:
    active = active_accelerator(torch)
    if active is not None and active[0] == "cuda" and torch.version.hip:
        return "rocm", active[1]
    return active


def rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if active := _rng_backend():
        # A run owns one device. Save its stream independently of its host ordinal.
        backend, runtime = active
        state["accelerator"] = {"backend": backend, "rng": runtime.get_rng_state()}
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if active := _rng_backend():
        backend, runtime = active
        # Accelerator RNG formats are backend-specific. When migrating, keep
        # the new device's seeded generator instead of loading incompatible bytes.
        if saved := state.get("accelerator"):
            if saved["backend"] == backend:
                runtime.set_rng_state(saved["rng"])
        elif backend == "mps" and "mps" in state:
            runtime.set_rng_state(state["mps"])
        else:
            # Older checkpoints saved every visible ordinal, including HIP as cuda.
            streams = state.get("cuda" if backend == "rocm" else backend)
            if streams:
                index = runtime.current_device()
                runtime.set_rng_state(streams[index] if index < len(streams) else streams[0])


def to_cpu(value: Any) -> Any:
    """A copy of nested optimizer state with every tensor on the CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(v) for v in value)
    return value


def save_state_dict(optimizer_state: dict[str, Any], rng: dict[str, Any], directory: Path, extra: dict[str, Any] | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"optimizer": optimizer_state, "rng": rng, "extra": extra or {}}, directory / "state.pt")


def save_optimizer_state(optimizer: torch.optim.Optimizer, directory: Path, extra: dict[str, Any] | None = None) -> None:
    save_state_dict(optimizer.state_dict(), rng_state(), directory, extra)


def load_optimizer_state(optimizer: torch.optim.Optimizer, directory: Path) -> dict[str, Any]:
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    set_rng_state(state["rng"])
    return state.get("extra", {})


def export_peft_adapter(
    model: Any, directory: Path, resolved: ResolvedModel, state_dict: dict[str, torch.Tensor] | None = None
) -> dict[str, Any]:
    """Save a PEFT LoRA adapter whose config points at the HF base model (for PEFT and vLLM).

    ``state_dict`` (names as in ``model.named_parameters()``) saves a snapshot instead of the
    live weights.
    """
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(directory), safe_serialization=True, **({} if state_dict is None else {"state_dict": state_dict}))
    (directory / "README.md").unlink(missing_ok=True)
    config_path = directory / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = resolved.repo
    config["revision"] = resolved.revision
    config["target_modules"] = sorted(config.get("target_modules") or [])
    config["task_type"] = "CAUSAL_LM"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True))
    return {
        "kind": "lora",
        "rank": config["r"],
        "alpha": config["lora_alpha"],
        "target_modules": config["target_modules"],
    }


def check_merged_export_fits(base_lm: Any) -> None:
    """``merge_on_export`` saves the whole base model; fail before training when that can't be
    uploaded (one bundle is at most ``MAX_UPLOAD_BYTES``), instead of after the run."""
    from ..bundles import MAX_UPLOAD_BYTES

    declared = getattr(base_lm.config, "dtype", None) or getattr(base_lm.config, "torch_dtype", None)
    half = declared in (torch.bfloat16, torch.float16, "bfloat16", "float16")
    size = sum(p.numel() * (2 if half else p.element_size()) for p in base_lm.parameters())
    if size > MAX_UPLOAD_BYTES:
        raise RecipeConfigError(
            f"merge_on_export=true would export a {size / 1e9:.1f} GB merged model, and an artifact "
            f"is at most {MAX_UPLOAD_BYTES / 1024**3:.0f} GiB. Train with merge_on_export=false and merge "
            "the downloaded adapter locally (peft: PeftModel.from_pretrained(base, dir).merge_and_unload())."
        )


def prepare_merged_export(model: Any, tokenizer: Any, *, processor: Any = None) -> Callable[[Path], None]:
    """Merge LoRA once. Only the disk write can be repeated after the adapter is consumed."""
    merged = model.merge_and_unload()
    declared = getattr(merged.config, "dtype", None) or getattr(merged.config, "torch_dtype", None)
    if declared in (torch.bfloat16, torch.float16, "bfloat16", "float16"):
        # Export on the host when Metal cannot represent the checkpoint dtype.
        if merged.device.type == "mps" and declared in (torch.bfloat16, "bfloat16"):
            merged = merged.cpu()
        merged = merged.to(getattr(torch, str(declared).replace("torch.", "")))
    merged.config.use_cache = True

    def save(directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(directory), safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(str(directory))
        if processor is not None:
            processor.save_pretrained(str(directory))

    return save


# -- packing --------------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedBatch:
    input_ids: torch.Tensor  # [R, L]
    attention_mask: torch.Tensor | None  # [R, L] padding mask (one example per row); None when varlen
    position_ids: torch.Tensor  # [R, L]
    segment_ids: torch.Tensor  # [R, L], -1 for padding
    trained: torch.Tensor  # [R, L] bool
    tokens: int  # non-padding tokens
    cu_seqlens: torch.Tensor | None = None  # varlen: [N+1] example boundaries in the single row
    max_seqlen: int = 0
    # Per-token float inputs laid out like input_ids (a loss's weights or coefficients).
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    # Multimodal inputs (pixel_values, image_grid_thw, input_features, mm_token_type_ids, ...).
    mm_inputs: dict[str, torch.Tensor] = field(default_factory=dict)


def pack_rows(lengths: Sequence[int], max_len: int) -> list[list[int]]:
    """First-fit-decreasing packing of example indices into rows of at most ``max_len`` tokens."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    rows: list[list[int]] = []
    room: list[int] = []
    for i in order:
        for r, free in enumerate(room):
            if lengths[i] <= free:
                rows[r].append(i)
                room[r] -= lengths[i]
                break
        else:
            rows.append([i])
            room.append(max_len - lengths[i])
    return rows


def batch_rows(lengths: Sequence[int], max_len: int, varlen: bool) -> list[list[int]]:
    """Rows for ``collate_packed``: examples packed up to ``max_len`` (varlen), else one example
    per row, longest first so a micro-batch pads little."""
    if varlen:
        return pack_rows(lengths, max_len)
    return [[i] for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))]


def group_rows(rows: list[list[int]], lengths: Sequence[int], max_tokens: int) -> list[list[list[int]]]:
    """Group packed rows into micro-batches whose padded size stays within ``max_tokens``."""
    groups: list[list[list[int]]] = []
    current: list[list[int]] = []
    width = 0
    for row in rows:
        row_len = sum(lengths[i] for i in row)
        new_width = max(width, row_len)
        if current and new_width * (len(current) + 1) > max_tokens:
            groups.append(current)
            current, new_width = [], row_len
        current.append(row)
        width = new_width
    if current:
        groups.append(current)
    return groups


def collate_packed(
    rows: list[list[int]],
    examples: Sequence[tuple[Any, Any]],  # (int ids, bool mask): numpy arrays or sequences
    pad_id: int,
    device: torch.device,
    segment_offset: dict[int, int] | None = None,
    varlen: bool = False,
    values: dict[str, Sequence[Any]] | None = None,  # name -> one float array [T] per example
) -> PackedBatch:
    """Build tensors for a micro-batch. Each example only attends to itself (no leakage).

    ``varlen`` concatenates the rows into one unpadded row with example boundaries
    (``cu_seqlens``) for varlen attention. Otherwise every row holds one example, right-padded,
    with a padding mask: the model builds its own causal and sliding-window masks.
    ``values`` are laid out like the tokens (``PackedBatch.values``).
    """
    if varlen:
        rows = [[i for row in rows for i in row]]
    elif any(len(row) != 1 for row in rows):
        raise ValueError("Without varlen attention a row holds one example.")
    width = max(sum(len(examples[i][0]) for i in row) for row in rows)
    n = len(rows)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    pos = torch.zeros((n, width), dtype=torch.long)
    seg = torch.full((n, width), -1, dtype=torch.long)
    trained = torch.zeros((n, width), dtype=torch.bool)
    laid = {name: torch.zeros((n, width), dtype=torch.float32) for name in values or {}}
    tokens = 0
    for r, row in enumerate(rows):
        cursor = 0
        for i in row:
            tok, mask = examples[i]
            length = len(tok)
            ids[r, cursor : cursor + length] = torch.as_tensor(tok, dtype=torch.long)
            pos[r, cursor : cursor + length] = torch.arange(length)
            seg[r, cursor : cursor + length] = i if segment_offset is None else segment_offset[i]
            trained[r, cursor : cursor + length] = torch.as_tensor(mask, dtype=torch.bool)
            for name, tensor in laid.items():
                tensor[r, cursor : cursor + length] = torch.as_tensor(values[name][i], dtype=torch.float32)  # type: ignore[index]
            cursor += length
            tokens += length
    moved = {name: tensor.to(device) for name, tensor in laid.items()}
    if varlen:
        lengths = [len(examples[i][0]) for i in rows[0]]
        return PackedBatch(
            input_ids=ids.to(device),
            attention_mask=None,
            position_ids=pos.to(device),
            segment_ids=seg.to(device),
            trained=trained.to(device),
            tokens=tokens,
            cu_seqlens=torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device),
            max_seqlen=max(lengths),
            values=moved,
        )
    return PackedBatch(
        input_ids=ids.to(device),
        attention_mask=(seg >= 0).long().to(device),
        position_ids=pos.to(device),
        segment_ids=seg.to(device),
        trained=trained.to(device),
        tokens=tokens,
        values=moved,
    )


CE_CHUNK_POSITIONS = 1024
# Cross entropy keeps several vocabulary-sized fp32 buffers alive at once.
_LOGIT_BYTES = 256 * 1024**2


def _ce_rows(head: Any, chunk: int | None) -> int:
    if chunk is not None:
        return chunk
    vocab = getattr(head, "out_features", None)
    if not vocab:
        return CE_CHUNK_POSITIONS
    rows = _LOGIT_BYTES // (4 * vocab)
    return min(CE_CHUNK_POSITIONS, max(1, rows // 16 * 16))


def logit_softcap(lm: Any) -> float | None:
    """The model's final-logit soft cap (Gemma 4: 30), which its own forward applies."""
    return getattr(lm.config.get_text_config(), "final_logit_softcapping", None) or None


ENTROPY_SUB_CHUNK_POSITIONS = 256


def _logits_entropy(logits: torch.Tensor, sub_chunk: int = ENTROPY_SUB_CHUNK_POSITIONS) -> torch.Tensor:
    """Exact per-token Shannon entropy ``-sum(p * log p)`` in nats, sub-chunked to bound peak memory."""
    with torch.no_grad():
        detached = logits.detach()
        parts: list[torch.Tensor] = []
        for start in range(0, detached.shape[0], sub_chunk):
            z = detached[start : start + sub_chunk]
            log_p = F.log_softmax(z, dim=-1)
            p = log_p.exp()
            p.mul_(log_p)
            parts.append((-p.sum(dim=-1)).clamp_min(0.0))
        if not parts:
            return detached.new_zeros(0, dtype=torch.float32)
        return torch.cat(parts)


def _chunk_cross_entropy(
    lm_head: Any, h: torch.Tensor, targets: torch.Tensor, softcap: float | None, temperature: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = lm_head(h).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    if temperature != 1.0:  # after the cap, as the sampler's warpers see the model's logits
        logits = logits / temperature
    return F.cross_entropy(logits, targets, reduction="none"), logits.argmax(-1) == targets


def _chunk_cross_entropy_with_entropy(
    lm_head: Any, h: torch.Tensor, targets: torch.Tensor, softcap: float | None, temperature: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = lm_head(h).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    if temperature != 1.0:  # after the cap, as the sampler's warpers see the model's logits
        logits = logits / temperature
    return F.cross_entropy(logits, targets, reduction="none"), logits.argmax(-1) == targets, _logits_entropy(logits)


def _cpu_linear_loss(
    head: torch.nn.Linear, h: torch.Tensor, targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reuse the fresh FP32 projection for log probabilities, then d(loss)/d(logits)."""
    logits = head(h)
    correct = logits.argmax(-1) == targets
    torch.log_softmax(logits, dim=-1, out=logits)
    loss = F.nll_loss(logits, targets, reduction="none")
    # Cross entropy has gradient p - one_hot(target). Route ignored targets
    # to a valid index for scatter and then zero their whole row.
    logits.exp_()
    logits.scatter_add_(1, targets.clamp_min(0)[:, None], -torch.ones_like(loss[:, None]))
    logits.masked_fill_(targets.eq(-100)[:, None], 0)
    return loss, correct, logits @ head.weight


class _FrozenLinearLoss(torch.autograd.Function):
    """First-order VJP for a frozen output projection with independent token rows.

    Each loss depends only on the matching hidden row. Compute that derivative
    while the logits are live, then save just [tokens, hidden] for backward.
    """

    @staticmethod
    def forward(
        ctx: Any, h: torch.Tensor, head: Any, targets: torch.Tensor, softcap: float | None, temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            h.device.type == "cpu"
            and targets.dtype == torch.long
            and not softcap
            and temperature == 1.0
            and not torch.is_autocast_enabled("cpu")
        ):
            loss, right, grad = _cpu_linear_loss(head, h, targets)
        else:
            with torch.enable_grad():
                part = h.detach().requires_grad_()
                if nvidia(h.device):
                    from fla.modules.fused_cross_entropy import cross_entropy_loss

                    # Only this chunk owns the projection. Read accuracy before
                    # the kernel reuses the bf16 logits for their gradient.
                    logits = head(part)
                    right = logits.argmax(-1) == targets
                    loss, _ = cross_entropy_loss(logits, targets, inplace_backward=True)
                else:
                    loss, right = _chunk_cross_entropy(head, part, targets, softcap, temperature)
                (grad,) = torch.autograd.grad(loss.sum(), part)
        ctx.save_for_backward(grad)
        return loss.detach(), right

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, scale: torch.Tensor, _right: Any) -> tuple[Any, ...]:
        (grad,) = ctx.saved_tensors
        return grad * scale.unsqueeze(-1), None, None, None, None


def _frozen_linear(head: Any, h: torch.Tensor, softcap: float | None = None, temperature: float = 1.0) -> bool:
    # Wrappers or hooks may mix rows or carry their own trainable parameters.
    # Check global hooks at each call because they can change after model setup.
    if type(head) is not torch.nn.Linear:
        return False
    if nvidia(h.device):
        if (
            h.dtype != torch.bfloat16 or head.weight.dtype != h.dtype or softcap or temperature != 1.0
            or not torch.is_autocast_enabled("cuda")
            or not native_cuda_bf16(h.device)
        ):
            return False
        try:
            from fla.modules.fused_cross_entropy import cross_entropy_loss  # noqa: F401
        except (ImportError, OSError):
            return False
    elif h.device.type not in ("cpu", "mps") or h.dtype != torch.float32:
        return False
    return not any(p.requires_grad for p in head.parameters()) and plain_linear(head)


def plain_linear(head: torch.nn.Module) -> bool:
    return plain_module(head, torch.nn.Linear)


def plain_module(module: torch.nn.Module, kind: type[torch.nn.Module]) -> bool:
    """Safe to use a functional kernel without bypassing module customizations."""
    hooks = torch.nn.modules.module
    return (
        type(module) is kind
        and "forward" not in vars(module)
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
        and not hooks._global_forward_hooks
        and not hooks._global_forward_pre_hooks
        and not hooks._global_backward_hooks
        and not hooks._global_backward_pre_hooks
    )


def chunked_cross_entropy(
    lm_head: Any,
    h: torch.Tensor,
    targets: torch.Tensor,
    chunk: int | None = None,
    softcap: float | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position CE of ``lm_head(h)`` (soft-capped like the model's forward when ``softcap``,
    then divided by ``temperature``: the distribution ``sample`` draws from at that temperature)
    and whether the argmax is right, ``chunk`` rows at a time.

    Bound vocabulary buffers by chunk. Local frozen linear projections save only the
    per-row hidden gradient. Other training heads checkpoint and recompute logits.
    """
    chunk = _ce_rows(lm_head, chunk)
    frozen = torch.is_grad_enabled() and h.requires_grad and _frozen_linear(lm_head, h, softcap, temperature)
    losses: list[torch.Tensor] = []
    correct: list[torch.Tensor] = []
    for start in range(0, h.shape[0], chunk):
        part, want = h[start : start + chunk], targets[start : start + chunk]
        if frozen:
            loss, right = _FrozenLinearLoss.apply(part, lm_head, want, softcap, temperature)
        elif torch.is_grad_enabled() and part.requires_grad:
            loss, right = torch.utils.checkpoint.checkpoint(
                _chunk_cross_entropy, lm_head, part, want, softcap, temperature, use_reentrant=False
            )
        else:
            loss, right = _chunk_cross_entropy(lm_head, part, want, softcap, temperature)
        losses.append(loss)
        correct.append(right)
    if not losses:
        return h.new_zeros(0, dtype=torch.float32), torch.zeros(0, dtype=torch.bool, device=h.device)
    return torch.cat(losses), torch.cat(correct)


def chunked_cross_entropy_with_entropy(
    lm_head: Any,
    h: torch.Tensor,
    targets: torch.Tensor,
    chunk: int | None = None,
    softcap: float | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Like :func:`chunked_cross_entropy`, also returning exact per-token Shannon entropy
    ``-sum(p * log p)`` over the chunked logits without holding full-sequence logits in memory."""
    chunk = _ce_rows(lm_head, chunk)
    losses: list[torch.Tensor] = []
    correct: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    for start in range(0, h.shape[0], chunk):
        part, want = h[start : start + chunk], targets[start : start + chunk]
        if torch.is_grad_enabled() and part.requires_grad:
            loss, right, ent = torch.utils.checkpoint.checkpoint(
                _chunk_cross_entropy_with_entropy, lm_head, part, want, softcap, temperature, use_reentrant=False
            )
        else:
            loss, right, ent = _chunk_cross_entropy_with_entropy(lm_head, part, want, softcap, temperature)
        losses.append(loss)
        correct.append(right)
        entropies.append(ent)
    if not losses:
        empty_f = h.new_zeros(0, dtype=torch.float32)
        return empty_f, torch.zeros(0, dtype=torch.bool, device=h.device), empty_f.clone()
    return torch.cat(losses), torch.cat(correct), torch.cat(entropies)


@dataclass(frozen=True)
class TokenLogprobs:
    """Next-token log-probs at a batch's trained positions, in one flat order.

    Position ``k`` is token ``position[k]`` of example ``segment[k]``, predicted from the tokens
    before it; ``values`` are the batch's per-token inputs at the same positions.
    """

    logprobs: torch.Tensor  # [N] float32
    segment: torch.Tensor  # [N] example index (segment id)
    position: torch.Tensor  # [N] index in the example, >= 1
    correct: torch.Tensor  # [N] float: the argmax is the token
    values: dict[str, torch.Tensor]
    entropy: torch.Tensor | None = None  # [N] float32 Shannon entropy when requested


def packed_token_logprobs(
    lm: Any,
    batch: PackedBatch,
    temperature: float = 1.0,
    *,
    compute_entropy: bool = False,
) -> TokenLogprobs:
    """Log-probs of every trained token given the ones before it (the CE the loss uses, negated),
    at ``temperature`` (the logits divided by it after the soft cap).

    The LM head runs only on positions whose next token is trained, in chunks
    (``chunked_cross_entropy``), which keeps memory low for large vocabularies.
    """
    varlen: dict[str, Any] = {}
    if batch.cu_seqlens is not None:
        varlen = {
            "cu_seq_lens_q": batch.cu_seqlens,
            "cu_seq_lens_k": batch.cu_seqlens,
            "max_length_q": batch.max_seqlen,
            "max_length_k": batch.max_seqlen,
        }
    text_config = lm.config.get_text_config()
    saved_attn = getattr(text_config, "_attn_implementation", None)
    swap_attn = batch.cu_seqlens is None and saved_attn == VARLEN_ATTENTION
    if swap_attn:
        text_config._attn_implementation = "sdpa"
    try:
        hidden = lm.model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=None if batch.mm_inputs else batch.position_ids,
            use_cache=False,  # Nested text decoders can default to caching even when the parent doesn't.
            **varlen,
            **batch.mm_inputs,
        ).last_hidden_state
    finally:
        if swap_attn:
            text_config._attn_implementation = saved_attn
    seg = batch.segment_ids
    target_mask = batch.trained[:, 1:] & (seg[:, 1:] == seg[:, :-1])
    h = hidden[:, :-1][target_mask]
    targets = batch.input_ids[:, 1:][target_mask]
    entropy: torch.Tensor | None = None
    if compute_entropy:
        losses, correct, entropy = chunked_cross_entropy_with_entropy(
            lm.lm_head, h, targets, softcap=logit_softcap(lm), temperature=temperature
        )
    else:
        losses, correct = chunked_cross_entropy(
            lm.lm_head, h, targets, softcap=logit_softcap(lm), temperature=temperature
        )
    return TokenLogprobs(
        logprobs=-losses,
        segment=seg[:, 1:][target_mask],
        position=batch.position_ids[:, 1:][target_mask],
        correct=correct.float(),
        values={name: v[:, 1:][target_mask] for name, v in batch.values.items()},
        entropy=entropy,
    )


def packed_token_losses(lm: Any, batch: PackedBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Next-token CE at trained positions: (losses [N], segment ids [N], correct [N])."""
    out = packed_token_logprobs(lm, batch)
    return -out.logprobs, out.segment, out.correct


def generate(
    model: Any,
    prompts: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    config: Any,
    extra_inputs: dict[str, torch.Tensor] | None = None,
    **kwargs: Any,
) -> tuple[Any, int]:
    """``model.generate`` over left-padded ``prompts`` in eval mode (gradient checkpointing keeps
    a trained model in train mode, which turns the KV cache off), under no_grad, with padded
    SDPA attention (varlen attention reads packed rows and builds no mask). ``config`` is the
    whole generation setup: the checkpoint's generation_config.json (Qwen's top_k 20, a
    repetition penalty, its EOS ids) is not merged in, so what is sampled is the distribution
    the model's logits give. Returns the output and the padded prompt width (the new tokens
    start there)."""
    from transformers import GenerationConfig

    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, prompt in enumerate(prompts):
        ids[i, width - len(prompt) :] = torch.tensor(list(prompt), dtype=torch.long)
        mask[i, width - len(prompt) :] = 1
    lm = base_causal_lm(model)
    text_config = lm.config.get_text_config()
    attention = text_config._attn_implementation
    defaults = lm.generation_config
    training = model.training
    model.eval()
    lm.generation_config = GenerationConfig()
    if attention == VARLEN_ATTENTION:
        text_config._attn_implementation = "sdpa"
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                generation_config=config,
                **(extra_inputs or {}),
                **kwargs,
            )
    finally:
        text_config._attn_implementation = attention
        lm.generation_config = defaults
        model.train(training)
    return out, width


def padded_batch(
    sequences: Sequence[Any], pad_id: int, device: torch.device  # int id arrays or sequences
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = 1
    return ids.to(device), mask.to(device)


def chunk_by_tokens(
    indices: Iterable[int], lengths: Sequence[int], max_tokens: int, *, padded: bool = True
) -> list[list[int]]:
    """Consecutive micro-batches whose size stays within budget: padded (count * longest),
    or the sum of their lengths (``padded=False``, unpadded varlen rows)."""
    chunks: list[list[int]] = []
    current: list[int] = []
    longest = 0
    total = 0
    for i in indices:
        new_longest = max(longest, lengths[i])
        size = new_longest * (len(current) + 1) if padded else total + lengths[i]
        if current and size > max_tokens:
            chunks.append(current)
            current, new_longest, total = [], lengths[i], 0
        current.append(i)
        longest = new_longest
        total += lengths[i]
    if current:
        chunks.append(current)
    return chunks


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Hidden state of the last non-padding token of each right-padded sequence."""
    last = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
