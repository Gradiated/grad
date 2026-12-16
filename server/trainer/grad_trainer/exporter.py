"""Read-only consumers of canonical Grad artifacts."""

from __future__ import annotations

import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .artifact_formats import ADAPTER_FILES, FORMAT_VERSIONS, validate_bundle
from .bundles import extract_bundle


def unpack(bundle: Path, files: Path) -> dict:
    manifest = extract_bundle(bundle, files)
    validate_bundle(manifest, files)
    if manifest["kind"] != "final" or manifest["format"] not in ("peft_lora", "merged_safetensors"):
        raise ValueError("Expected a final PEFT LoRA or merged safetensors Grad bundle")
    if manifest["format_version"] > FORMAT_VERSIONS[manifest["format"]]:
        raise ValueError("This bundle needs a newer Grad runtime")
    return manifest


def load_adapter(manifest, files):
    from peft import PeftModel
    from .backends import torch_common as tc
    from .models import resolve_model

    resolved = resolve_model(manifest["base_model"], revision=manifest.get("base_model_revision"))
    config = json.loads((files / "adapter_config.json").read_text())
    if resolved.repo != config["base_model_name_or_path"] or (
        manifest.get("base_model_revision") and resolved.revision != manifest["base_model_revision"]
    ):
        raise ValueError("The installed base model does not match the adapter's repository and revision")
    model = tc.load_causal_lm(resolved, tc.pick_device())
    return PeftModel.from_pretrained(model, str(files)), tc.load_tokenizer(resolved), resolved


def merged_hf(files, manifest, dest):
    if manifest["format"] == "merged_safetensors":
        for name in ("manifest.json", "eval_report.json"):
            (files / name).unlink(missing_ok=True)
        files.rename(dest)
        return
    from .backends.torch_common import export_merged
    from .multimodal import load_processor

    model, tokenizer, resolved = load_adapter(manifest, files)
    export_merged(model, tokenizer, dest, resolved, processor=load_processor(resolved, tokenizer))


def export(bundle: Path, fmt: str, output: Path, quant: str | None = None) -> str:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new export directory: {output} already exists")
    if quant and fmt not in ("gguf", "ollama"):
        raise ValueError("--quant requires gguf or ollama")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        files, dest = Path(tmp) / "files", Path(tmp) / "result"
        manifest = unpack(bundle, files)
        if fmt == "peft_dir":
            if manifest["format"] != "peft_lora":
                raise ValueError("A merged model cannot be converted back into a LoRA adapter")
            dest.mkdir()
            for name in ADAPTER_FILES:
                (files / name).rename(dest / name)
        elif fmt == "merged_hf":
            merged_hf(files, manifest, dest)
        elif fmt in ("gguf", "ollama"):
            env = os.environ.copy()
            if "GRAD_TOOL_PATH" in env:
                env["PATH"] = env.pop("GRAD_TOOL_PATH")
            converter = shutil.which("convert_hf_to_gguf.py", path=env.get("PATH"))
            quantizer = shutil.which("llama-quantize", path=env.get("PATH"))
            if not converter or not quantizer:
                raise ValueError("Install llama.cpp and put convert_hf_to_gguf.py and llama-quantize on PATH")
            hf, fp16 = Path(tmp) / "hf", Path(tmp) / "fp16.gguf"
            merged_hf(files, manifest, hf)
            dest.mkdir()
            subprocess.run([converter, hf, "--outfile", fp16, "--outtype", "f16"], check=True, stdout=sys.stderr, env=env)
            subprocess.run(
                [quantizer, fp16, dest / "model.gguf", (quant or "q4_k_m").upper()], check=True, stdout=sys.stderr, env=env
            )
            if fmt == "ollama":
                (dest / "Modelfile").write_text("FROM ./model.gguf\n")
        else:
            raise ValueError(f"Unknown export format {fmt}")
        dest.rename(output)
    return str(output)


def serve(bundle: Path, port: int):
    from . import dev_inference as inference
    from .backends import torch_common as tc

    with tempfile.TemporaryDirectory() as tmp:
        files = Path(tmp) / "files"
        manifest = unpack(bundle, files)
        if manifest["format"] == "peft_lora":
            model, tokenizer, resolved = load_adapter(manifest, files)
        else:
            from .models import ResolvedModel, _lookup_catalog

            base = manifest["base_model"]
            catalog = _lookup_catalog(base.lower())
            resolved = ResolvedModel(
                base,
                files,
                manifest["base_model_repo"],
                manifest["base_model_revision"],
                "causal_lm",
                catalog.template_revision if catalog else "qwen3@3",
                "path",
            )
            model = tc.load_causal_lm(resolved, tc.pick_device(), safetensors_only=True)
            tokenizer = tc.load_tokenizer(resolved)
        model.config.use_cache = True
        loaded = inference.LoadedModel(
            model.eval(),
            tokenizer,
            manifest.get("template_revision") or resolved.template_revision,
            thinking=manifest.get("thinking") or "auto",
            preserve_thinking=manifest.get("preserve_thinking", False),
            reasoning_effort=manifest.get("reasoning_effort"),
            context_tokens=tc.text_max_len(model.config),
        )

        class LocalStore:
            def get(self, model_id, workspace):
                if model_id != "local":
                    raise inference.InferenceRequestError(404, "model_not_found", "Use model 'local'")
                return loaded

        service = inference.Service(LocalStore(), max_tokens=1024, local=True)
        with ThreadingHTTPServer(("127.0.0.1", port), inference.make_handler(service)) as server:
            print(f"Serving model 'local' at http://127.0.0.1:{server.server_port}/v1", file=sys.stderr)
            server.serve_forever()
