"""Read-only consumers of canonical Grad artifacts."""

from __future__ import annotations

import hashlib
import io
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


def unpack(bundle: Path | io.BufferedReader, files: Path) -> dict:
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
    from .backends.torch_common import prepare_merged_export
    from .multimodal import load_processor

    model, tokenizer, resolved = load_adapter(manifest, files)
    save = prepare_merged_export(model, tokenizer, processor=load_processor(resolved, tokenizer))
    save(dest)


def _convert(command, *, managed, env=None):
    if not managed:
        subprocess.run(command, check=True, stdout=sys.stderr, env=env)
        return
    # The converter prints one line per tensor and can echo the entire chat
    # template. Keep CLI progress readable and surface only the failing tail.
    with tempfile.TemporaryFile() as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            log.seek(max(0, log.tell() - 1500))
            reason = log.read().decode(errors="replace").strip()
            raise ValueError(f"Local conversion failed ({result.returncode}): {reason}")


class _HashingReader(io.RawIOBase):
    """Hash the compressed bytes consumed by the extractor, without a second copy."""

    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.source.readinto(buffer)
        self.digest.update(memoryview(buffer)[:n])
        return n


def _check_cache_slot(path, *, merged=False):
    if not os.path.lexists(path):
        return
    # Cleanup owns only the weights. Finder and other tools can leave unrelated files.
    if merged and not path.is_symlink() and path.is_dir() and not os.path.lexists(path / "model.gguf"):
        return
    raise FileExistsError(f"Unexpected model cache entry. Move {path} out of the cache and retry.")


def prepare_bundle(args: dict) -> dict:
    """Only attach adapters trained on the exact catalog base. Never guess a revision."""
    from .models import INFERENCE_MODELS, resolve_config

    bundle = Path(args["bundle"])
    inspect = args["action"] == "inspect_bundle"
    output = None if inspect else Path(args["output"])
    tools = Path(args["converter"]) if args.get("converter") else None
    if output is not None and not tools:
        _check_cache_slot(output, merged=True)
    with tempfile.TemporaryDirectory(dir=output.parent if output is not None else None) as tmp:
        files = Path(tmp) / "files"
        with bundle.open("rb") as source, io.BufferedReader(_HashingReader(source)) as stream:
            manifest = unpack(stream, files)
            # tarfile stops at its end marker. Include any remaining bytes.
            while stream.read(1024 * 1024):
                pass
            digest = stream.raw.digest.hexdigest()
            if args.get("sha256", digest) != digest:
                raise ValueError("Bundle changed during preparation")
        base = manifest["base_model"]
        if output is None:
            return dict(artifact=str(bundle), run_id=(manifest.get("provenance") or {}).get("run_id"), base_model=base, sha256=digest, format=manifest["format"])
        catalog = INFERENCE_MODELS.get(base)
        if (tools and catalog and manifest["format"] == "peft_lora"
                and manifest.get("base_model_revision") == catalog.revision
                and manifest.get("base_model_repo") == catalog.repo
                and manifest.get("template_revision") == catalog.template_revision
                and not manifest.get("adapter", {}).get("train_multimodal_projector")):
            adapter = Path(args["adapter_output"])
            _check_cache_slot(adapter)
            config = json.loads((files / "adapter_config.json").read_text())
            resolved, _ = resolve_config(base)
            if (resolved.revision != catalog.revision or resolved.repo != catalog.repo
                    or config["base_model_name_or_path"] != catalog.repo):
                raise ValueError("Adapter and installed base revision do not match")
            dest = Path(tmp) / "result"
            dest.mkdir()
            _convert([sys.executable, "-I", "-B", "-c",
                            "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name='__main__')",
                            tools, tools / "convert_lora_to_gguf.py", "--base", resolved.path,
                            "--outfile", dest / "adapter.gguf", files], managed=True)
            (dest / "base").write_text(base)
            _check_cache_slot(adapter)
            dest.rename(adapter)
            return {"base": base}
        _check_cache_slot(output, merged=True)
        dest = Path(tmp) / "result" if output.is_dir() else output
        _write_export(files, manifest, "gguf", dest, args["quant"],
                      tools=tools, quantizer_dir=Path(args["quantizer_dir"]))
        if dest != output:
            # Atomically add only the finished model, never following a directory
            # symlink or replacing an entry created during conversion.
            fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.link(dest / "model.gguf", "model.gguf", dst_dir_fd=fd)
            finally:
                os.close(fd)
        return {"export": str(output)}


def _check_destination(output, fmt, quant):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new export directory: {output} already exists")
    if quant and fmt not in ("gguf", "ollama"):
        raise ValueError("--quant requires gguf or ollama")


def export(bundle: Path, fmt: str, output: Path, quant: str | None = None) -> str:
    _check_destination(output, fmt, quant)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        files = Path(tmp) / "files"
        return _write_export(files, unpack(bundle, files), fmt, output, quant)


def _write_export(files, manifest, fmt, output, quant, *, tools=None, quantizer_dir=None):
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "result"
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
            if tools:
                converter = tools / "convert_hf_to_gguf.py"
            if quantizer_dir:
                sibling = quantizer_dir / "llama-quantize"
                if sibling.is_file() and os.access(sibling, os.X_OK):
                    quantizer = sibling
                    variable = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
                    env[variable] = os.pathsep.join(filter(None, (str(quantizer_dir), env.get(variable))))
            if not converter or not quantizer:
                raise ValueError("Install llama.cpp and put convert_hf_to_gguf.py and llama-quantize on PATH")
            hf, fp16 = Path(tmp) / "hf", Path(tmp) / "fp16.gguf"
            merged_hf(files, manifest, hf)
            dest.mkdir()
            prefix = [sys.executable, "-B"] if tools else []
            _convert([*prefix, converter, hf, "--outfile", fp16, "--outtype", "f16"],
                     managed=bool(tools), env=env)
            _convert([quantizer, fp16, dest / "model.gguf", (quant or "q4_k_m").upper()],
                     managed=bool(tools), env=env)
            if fmt == "ollama":
                (dest / "Modelfile").write_text("FROM ./model.gguf\n")
        else:
            raise ValueError(f"Unknown export format {fmt}")
        _check_destination(output, fmt, quant)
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
