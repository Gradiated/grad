"""Ordered encoder operations. Queueing and storage stay in the shared session driver."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from .backends import torch_common as tc
from .config import parse_train_spec
from .errors import RecipeConfigError, RecipeDataError
from .recipes.embedding import EncoderEngine
from .runner_types import BaseArtifact, ResumeState
from .session import Outcome


class EncoderSession:
    def __init__(self, spec: dict[str, Any], workdir: Path, base: BaseArtifact | None, resume: ResumeState | None):
        settings = {"pooling": spec["adapter"].get("pooling", "mean")}
        source = resume.checkpoint_dir if resume else base.directory if base else None
        if source is not None:
            settings = json.loads((source / "grad_embedding.json").read_text())
        params = {k: settings[k] for k in ("pooling", "query_prefix", "doc_prefix", "matryoshka_dims", "temp") if k in settings}
        config = parse_train_spec("embedding", {
            "model": spec["model"], "adapter": spec["adapter"], "max_seq_len": min(settings.get("max_seq_length", spec["max_seq_len"]), spec["max_seq_len"]),
            "recipe_params": params, "seed": 0,
        })
        e = self.engine = EncoderEngine(config, workdir, base)
        if source is not None:
            e.tokenizer = tc.load_tokenizer(replace(e.resolved, path=source))
            e.pad_id = int(e.tokenizer.pad_token_id)
        self.applied_seq = int(spec.get("applied_seq") or 0)
        e.step = 0
        if resume:
            from safetensors.torch import load_model

            load_model(e.model, resume.checkpoint_dir / "model.safetensors")
            state = tc.load_optimizer_state(e.optimizer, resume.checkpoint_dir)
            if spec.get("applied_seq") is not None and self.applied_seq != state["seq"]:
                raise RecipeConfigError("Encoder checkpoint does not match the applied sequence.")
            e.step = resume.step
            e.temp = state["temp"]
            for name, grad in state["gradients"].items():
                e.params[name].grad = grad.to(e.device)

    def save(self, directory: Path) -> None:
        e = self.engine
        e.export(directory)
        tc.save_optimizer_state(e.optimizer, directory, {
            "seq": self.applied_seq, "temp": e.temp,
            "gradients": {k: v.grad.detach().cpu() for k, v in e.params.items() if v.grad is not None},
        })

    def bundle_manifest(self, kind: str) -> dict[str, Any]:
        return {**self.engine.manifest(), "kind": kind, "recipe_kind": "embedding",
                "format": self.engine.artifact_format, "step": self.engine.step}

    def run(self, op_type: str, request: dict[str, Any], **_: Any) -> Outcome:
        e = self.engine
        if op_type == "forward":
            inputs = [
                e._tok(e.doc_prefix + row["document"] if "document" in row else e.query_prefix + row["query"])
                for row in request["data"]
            ]
            e.model.eval()
            try:
                vectors = e.encode(inputs, grad=False)
            finally:
                e.model.train()
            return Outcome({"embeddings": vectors.tolist(), "logprobs": [], "metrics": None,
                            "loss": None, "loss_sum": None, "weight_sum": None}, sum(map(len, inputs)))
        if op_type == "forward_backward":
            pairs = e._pairs(request["data"])
            if not pairs or len(pairs) != len(request["data"]):
                raise RecipeDataError("Expected query and positive strings.")
            with tc.accumulate_gradients(e.params):
                loss = e.backward(pairs, temp=request["loss"]["temp"])["loss"]
            tokens = sum(len(p["query"]) + len(p["positive"]) + sum(map(len, p["negatives"])) for p in pairs)
            return Outcome({"loss": loss, "loss_sum": loss * len(pairs), "weight_sum": len(pairs),
                            "metrics": {"tokens": tokens, "trained_tokens": tokens}}, tokens)
        if op_type == "optim_step":
            if not any(p.grad is not None for p in e.params.values()):
                return Outcome({"grad_norm": None, "step": e.step, "lr": request["lr"], "skipped": True}, 0)
            for group in e.optimizer.param_groups:
                group.update(betas=(request["beta1"], request["beta2"]), eps=request["eps"],
                             weight_decay=request["weight_decay"])
            norm = e.runtime.distribution.step(e.optimizer, e.params, request["lr"], request["grad_clip_norm"])
            e.step += 1
            return Outcome({"grad_norm": norm, "step": e.step, "lr": request["lr"], "skipped": False}, 0)
        raise RecipeDataError(f"Unsupported encoder op {op_type}")
