"""Non-streaming local generation using the same loader and template as grad serve."""

from __future__ import annotations

import os
from pathlib import Path

from . import model_cache as cache
from .models import BUILTIN_MODELS, _resolved
from .placement import resolve_device


def inference_capacity(device):
    # Training discovery scales FP32 capacity to a BF16 budget. Use physical
    # bytes and the loader's actual dtype for inference instead.
    if device.id == "cpu":
        return available(), 4
    import torch

    from .backends import torch_common as tc

    target = tc.pick_device()
    width = torch.empty((), dtype=tc.pick_dtype(target)).element_size()
    if target.type == "mps":
        return torch.mps.recommended_max_memory(), width
    runtime = getattr(torch, target.type)
    return runtime.get_device_properties(target).total_memory, width


def available():
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        limit = Path("/sys/fs/cgroup/memory.max")
        if limit.exists() and (value := limit.read_text().strip()).isdigit():
            memory = min(memory, int(value))
        return memory
    except (ValueError, OSError, AttributeError):
        return None


def run(args):
    action = args["operation"]
    if action == "status":
        return cache.installed(Path(args["cache"]))
    if action not in {"infer", "recommend", "pull", "remove", "prune"}:
        raise cache.SetupError("invalid_operation", "Unknown inference operation.")
    if action in {"infer", "pull", "remove"} and args.get("model") not in cache.INFERENCE_MODELS:
        raise cache.SetupError("unknown_model", "Unknown inference model.")
    if action == "infer" and (
        not isinstance(args.get("prompt"), str)
        or not args["prompt"].strip()
        or not 1 <= args["max_tokens"] <= 32768
        or not 0 <= args["temperature"] <= 2
    ):
        raise cache.SetupError("invalid_request", "Invalid generation parameters.")
    if action in ("remove", "prune"):
        return cache.cleanup(args)
    if action == "pull":
        return with_weights(args)
    device = resolve_device(os.environ.get("GRAD_TRAINER_DEVICE") or "auto")
    device.activate()
    memory, width = inference_capacity(device)
    # Reserve 15% for activations plus a fixed runtime allowance.
    estimates = {name: round(billions * 1e9 * width * 1.15 + 512e6) for name, billions in args["estimates"].items()}
    if action == "recommend":
        rows = [
            {"model": name, "estimated_bytes": size, "fits": size <= memory if memory else None}
            for name, size in sorted(estimates.items(), key=lambda item: item[1])
        ]
        lines = [f"{device.name} · estimated memory with headroom"]
        for row in rows:
            fit = {True: "fits", False: "too large", None: "unknown"}[row["fits"]]
            lines.append(f"{row['model']}  {row['estimated_bytes'] / 1e9:.1f} GB  {fit}")
        return {"device": device.id, "memory_bytes": memory, "models": rows, "summary": "\n".join(lines)}
    if memory and estimates[args["model"]] > memory:
        raise cache.SetupError(
            "insufficient_memory", "Estimated memory exceeds device capacity. Run grad models recommend."
        )
    return with_weights(args)


def with_weights(args):
    model = args["model"]
    root = Path(args["cache"]) / model
    with cache.locked(root, wait_for=model):
        try:
            path = cache.prepare(args, root)
        except (KeyboardInterrupt, SystemExit):
            cache.emit({"event": "download.cancelled", "model": model})
            raise
        except Exception as exc:
            code = exc.code if isinstance(exc, cache.SetupError) else "download_failed"
            cache.emit({"event": "download.failed", "model": model, "code": code})
            if isinstance(exc, cache.SetupError):
                raise
            raise cache.SetupError(
                code, f"Could not prepare weights ({type(exc).__name__}). Retry grad models pull {model}"
            ) from exc
        if args["operation"] == "pull":
            return {"model": model, "path": str(path), "summary": f"{model} ready at {path}"}
        return infer(model, path, args)


def infer(model, path, args):
    from .backends import torch_common as tc
    from .dev_inference import LoadedModel, generate
    from .templates import render_chat

    resolved = _resolved(model, path, BUILTIN_MODELS[model].repo, "path")
    tokenizer = tc.load_tokenizer(resolved)
    messages = [{"role": "user", "content": args["prompt"]}]
    rendered = render_chat(
        [{**messages[0], "train": False}],
        tools=None,
        add_generation_prompt=True,
        template_revision=resolved.template_revision,
        thinking="off",
        enable_thinking=False,
    )
    from transformers import AutoConfig

    limit = tc.text_max_len(AutoConfig.from_pretrained(str(path), trust_remote_code=False))
    if len(tokenizer.encode(rendered.text, add_special_tokens=False)) + args["max_tokens"] > limit:
        raise cache.SetupError("context_length_exceeded", f"Prompt and output must fit {limit} tokens.")
    weights = tc.load_causal_lm(resolved, tc.pick_device(), safetensors_only=True)
    weights.config.use_cache = True
    loaded = LoadedModel(weights.eval(), tokenizer, resolved.template_revision, thinking="off", context_tokens=limit)
    message, inputs, outputs, finish = generate(
        loaded, messages, tools=None, max_tokens=args["max_tokens"], temperature=args["temperature"]
    )
    return {
        "target": "local",
        "model": model,
        "text": message["content"],
        "finish_reason": finish,
        "usage": {"prompt_tokens": inputs, "completion_tokens": outputs, "total_tokens": inputs + outputs},
    }
