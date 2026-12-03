# Artifact Bundle Formats

Every `grad` training run, trainer export, upload, or Hugging Face import produces an immutable `.grad.tar.gz` bundle containing trained weights, serving configuration, and a verified manifest. This specification covers the bundle envelope (`grad.artifact/1`), all seven weight formats, standalone Python reference loaders, and validation rules for external uploads.

- **JSON Schemas:** [`spec/artifacts/manifest.schema.json`](../spec/artifacts/manifest.schema.json) validates `manifest.json`; `<format>.schema.json` validates each format's config file.
- **Standalone reference loaders:** the Python blocks below use only `torch`, `transformers`, `peft`, and `safetensors` — zero `grad` runtime dependencies.

| Format | Produced by | Config file | Requires base model |
| --- | --- | --- | --- |
| [`peft_lora`](#peft_lora) | `sft`, `dpo`, `distill`, trainer `export` | `adapter_config.json` | Yes |
| [`merged_safetensors`](#merged_safetensors) | `sft` or `distill` with `merge_on_export=True` | `config.json` | No |
| [`cartridge`](#cartridge) | `cartridge` | `cartridge.safetensors` header | Yes |
| [`encoder_safetensors`](#encoder_safetensors) | `embedding` | `grad_embedding.json` | No |
| [`router_bundle`](#router_bundle) | `router` | `router_config.json` | Yes |
| [`decision_bundle`](#decision_bundle) | `decision` | `decision_config.json` | Yes |
| [`reward_bundle`](#reward_bundle) | `reward` | `reward_config.json` | Yes |

## Versioning

- `schema: "grad.artifact/1"` versions the tar layout, `manifest.json`, and checksum rules.
- `format_version` (currently `2`; `router_bundle` `3`) versions each format's payload files and config. Readers accept `1` and `2` (version 2 adds required `provenance` to final manifests; version 1 manifests imply `source: "run"`), `router_bundle` also `3` (an MLP head on a truncated frozen backbone), and must reject unknown versions.
- Additive fields keep the same `format_version`; breaking changes to filenames, tensor names/shapes, or inference math increment it.

## Bundle envelope (`grad.artifact/1`)

A bundle is a deterministic `.tar.gz` archive (max 5 GiB) with `manifest.json` at the root, an optional `eval_report.json`, and payload files at the paths listed below.

When unpacking untrusted bundles in your own serving stack:
- Accept regular files only (reject symlinks, hard links, devices, and directory entries).
- Accept relative POSIX paths only (no leading `/`, `.`, `..`, `\`, or NUL bytes) and reject duplicate entries (max 1,024 members).
- Verify the bundle's overall SHA-256 and `size_bytes` from the API, then verify every file against `manifest.files` (and `eval_report.json` against `eval_report_sha256` when present).

### `manifest.json`

| Field | Type | Meaning |
| --- | --- | --- |
| `schema` | `"grad.artifact/1"` | Envelope version. |
| `kind` | `"final"` \| `"checkpoint"` | Exported release or intermediate checkpoint. |
| `step` | integer | Checkpoints only: optimizer step. |
| `format` | string | Format name from the table above. |
| `format_version` | integer | Format version (`1` or `2`; `router_bundle` also `3`). |
| `recipe_kind` | string | `sft`, `dpo`, `router`, `decision`, `cartridge`, `embedding`, `distill`, or `reward`. |
| `base_model` | string | `grad` catalog ID (e.g. `qwen/qwen3-8b`). |
| `base_model_repo` | string | Hugging Face repo or local path (e.g. `Qwen/Qwen3-8B`). |
| `base_model_revision` | string \| null | 40-hex Hugging Face commit SHA (`null` if loaded from a local path without `.grad_revision`). |
| `deployable` | boolean | `true` for all real weight bundles (`false` only for `reference` test doubles). |
| `created_by` | object | Producer name and version. |
| `provenance` | object | Origin: `run` (`run_id`), `trainer` (`trainer_id`), `upload` (`uploader`), or `import` (`uri` with pinned commit). |
| `files` | object | Map of payload path → lowercase hex SHA-256 (excludes `manifest.json` and `eval_report.json`). |
| `eval_report_sha256` | string | SHA-256 of `eval_report.json`, when present. |

Additional training metadata (`lr`, `seed`, `steps_completed`, `thinking`, `train_on`, `test_only`, etc.) is informational. Serving stacks should read runtime behavior from each format's config file.

Checkpoints include an extra `trainer_state/` directory for resuming runs; serving loaders ignore it. Router and decision checkpoints are uncalibrated (`calibrated: false`, `temperature: 1.0`, `threshold: null`) until the run finishes.

### Opening a bundle (common loader)

```python
# loader: common
import hashlib
import json
import tarfile
from pathlib import Path

# The format_versions this reader accepts: 2 only adds `provenance` to final manifests.
FORMAT_VERSIONS = {
    "peft_lora": (1, 2),
    "merged_safetensors": (1, 2),
    "cartridge": (1, 2),
    "encoder_safetensors": (1, 2),
    "router_bundle": (1, 2, 3),
    "decision_bundle": (1, 2),
    "reward_bundle": (1, 2),
}
RESERVED = {"manifest.json", "eval_report.json"}


def open_bundle(bundle_path, dest):
    """Extract a .grad.tar.gz into a new directory, verify it and return its manifest."""
    dest = Path(dest)
    dest.mkdir(parents=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                raise ValueError(f"{member.name} is not a regular file")
        tar.extractall(dest, filter="data")  # also refuses absolute paths and '..'
    manifest = read_manifest(dest)
    on_disk = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    if on_disk - RESERVED != set(manifest["files"]):
        raise ValueError("the bundle's files don't match manifest.json")
    expected = dict(manifest["files"])
    if ("eval_report.json" in on_disk) != ("eval_report_sha256" in manifest):
        raise ValueError("eval_report.json and eval_report_sha256 must come together")
    if "eval_report_sha256" in manifest:
        expected["eval_report.json"] = manifest["eval_report_sha256"]
    for name, sha256 in expected.items():
        with open(dest / name, "rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != sha256:
                raise ValueError(f"checksum mismatch for {name}")
    return manifest


def read_manifest(bundle_dir):
    manifest = json.loads((Path(bundle_dir) / "manifest.json").read_text())
    if manifest.get("schema") != "grad.artifact/1":
        raise ValueError(f"unsupported bundle schema {manifest.get('schema')!r}")
    if manifest["format_version"] not in FORMAT_VERSIONS.get(manifest["format"], ()):
        raise ValueError(f"unsupported format {manifest['format']} v{manifest['format_version']}")
    return manifest


def load_base(config, dtype):
    """The base causal LM and its tokenizer, pinned to the revision the run trained on.

    A multimodal base (Qwen3.5+, Gemma 4) loads as its own class: the adapter uses that class's
    weight names (model.language_model.*), and PEFT refuses it on the text-only class."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    repo = config["base_model_repo"]
    pin = {"revision": config["base_model_revision"]} if config["base_model_revision"] else {}
    tokenizer = AutoTokenizer.from_pretrained(repo, **pin)
    arch = (AutoConfig.from_pretrained(repo, **pin).architectures or [""])[0]
    cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else AutoModelForCausalLM
    model = cls.from_pretrained(repo, dtype=dtype, **pin)
    return tokenizer, model.eval()
```

## Prompts and chat templates

Causal-LM bundles are trained using each base model's exact Hugging Face `chat_template` (`qwen3@3`, `qwen3.5@1`, `qwen3.6@1`, `qwen3.8@1`, `gemma4@1`, `gemma4-e@1`). Render prompts at serving time with `tokenizer.apply_chat_template(...)` and tokenize with `add_special_tokens=False`.

Check `thinking` and `preserve_thinking` in `manifest.json` to match serving kwargs:
- `thinking: "off"` matches `enable_thinking=False` (empty `<think>\n\n</think>\n\n` on Qwen3, empty thought channel on Gemma 4).
- `preserve_thinking: true` kept reasoning from prior turns (on Qwen3.6, pass `chat_template_kwargs={"preserve_thinking": true}`; Qwen3.8 keeps prior reasoning by default).

## `peft_lora`

Standard [PEFT](https://github.com/huggingface/peft) LoRA adapter compatible with vLLM, SGLang, and `PeftModel.from_pretrained`.

| File | Contents |
| --- | --- |
| `adapter_config.json` | PEFT config ([`peft_lora.schema.json`](../spec/artifacts/peft_lora.schema.json)): `r` (default 32), `lora_alpha` (default 32), `bias: "none"`, `lora_dropout: 0`, `task_type: "CAUSAL_LM"`, `target_modules` (default all 7 attention + MLP projections), `base_model_name_or_path`, and `revision`. |
| `adapter_model.safetensors` | F32 LoRA `lora_A` (`[r, in_features]`) and `lora_B` (`[out_features, r]`) weights per target module (may be cast to base dtype at inference). |

```python
# loader: peft_lora
import torch
from peft import PeftModel


def load_lora(bundle_dir, dtype=torch.bfloat16):
    """The base model with the adapter applied, and the base tokenizer (with its chat template)."""
    tokenizer, base = load_base(read_manifest(bundle_dir), dtype)
    return tokenizer, PeftModel.from_pretrained(base, str(bundle_dir)).eval()
```

Serve directly with vLLM:

```bash
vllm serve Qwen/Qwen3-8B --revision <base_model_revision> --enable-lora --max-lora-rank 32 \
  --lora-modules fast-diff-merge=./fast-diff-merge
```

## `merged_safetensors`

Standalone Hugging Face causal LM with LoRA weights merged into the base model. Supported for bases up to ~2B parameters (`qwen/qwen3-0.6b`, `qwen/qwen3-1.7b`) within the 5 GiB bundle limit; for larger models, export `peft_lora` and merge locally with `PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()`.

| File | Contents |
| --- | --- |
| `config.json`, `generation_config.json` | Model and generation config ([`merged_safetensors.schema.json`](../spec/artifacts/merged_safetensors.schema.json)). |
| `model.safetensors` (or sharded `model-*-of-*.safetensors` + index) | Merged base weights in base dtype (BF16 for Qwen3, or F32). |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | Base tokenizer and chat template. |

```python
# loader: merged_safetensors
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_merged(bundle_dir, dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(bundle_dir)
    return tokenizer, AutoModelForCausalLM.from_pretrained(bundle_dir, dtype=dtype).eval()
```

Serve directly with `vllm serve ./merged-dir`.

## `cartridge`

A Context Cartridge (`gradiated.cartridge/1`) stores `K` learned input embeddings that replace `K` reserved slot tokens at the start of the system prompt, forming a reusable KV-cache prefix.

| File | Contents |
| --- | --- |
| `cartridge.safetensors` | Tensors: `embeddings` (BF16 `[K, hidden_size]`), `slot_token_ids` (I64 `[K]`). Metadata ([`cartridge.schema.json`](../spec/artifacts/cartridge.schema.json)): `format`, `placement` (`system_prompt_start`), `separator`, `slot_token`, `num_tokens`, `hidden_size`, `base_model`. |

To serve: prepend `slot_token * K + separator` to the system message, render with the chat template, reject prompts containing extra occurrences of `slot_token`, substitute `embeddings` at the `K` slot positions, and run on `inputs_embeds`.

```python
# loader: cartridge
import torch
from safetensors import safe_open


class Cartridge:
    def __init__(self, bundle_dir, dtype=torch.bfloat16):
        bundle_dir = Path(bundle_dir)
        manifest = read_manifest(bundle_dir)
        with safe_open(str(bundle_dir / "cartridge.safetensors"), "pt") as fh:
            self.meta = fh.metadata()
            self.embeddings = fh.get_tensor("embeddings")
            self.slot_id = int(fh.get_tensor("slot_token_ids")[0])
        self.enable_thinking = manifest["thinking"] != "off"
        self.tokenizer, self.model = load_base(manifest, dtype)

    def input_ids(self, messages):
        """Prompt token ids with the K slot tokens at the start of the system prompt."""
        slots = self.meta["slot_token"] * int(self.meta["num_tokens"]) + self.meta["separator"]
        if messages and messages[0]["role"] == "system":
            messages = [{"role": "system", "content": slots + messages[0]["content"]}, *messages[1:]]
        else:
            messages = [{"role": "system", "content": slots}, *messages]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
        )
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids.count(self.slot_id) != len(self.embeddings):
            raise ValueError("the prompt itself contains the cartridge slot token")
        return ids

    @torch.no_grad()
    def inputs_embeds(self, ids):
        """Token embeddings of ``ids``, with the cartridge at the first K slot tokens."""
        ids = torch.tensor([ids], device=self.model.device)
        embeds = self.model.get_input_embeddings()(ids)
        slots = (ids[0] == self.slot_id).nonzero()[: len(self.embeddings), 0]
        embeds[0, slots] = self.embeddings.to(embeds.device, embeds.dtype)
        return embeds

    @torch.no_grad()
    def logits(self, ids):
        """Next-token logits at every position of ``ids`` (prompt ids, optionally plus a continuation)."""
        return self.model(inputs_embeds=self.inputs_embeds(ids)).logits[0]

    @torch.no_grad()
    def generate(self, messages, max_new_tokens=256):
        embeds = self.inputs_embeds(self.input_ids(messages))
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        out = self.model.generate(
            inputs_embeds=embeds, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False
        )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)
```

## `encoder_safetensors`

Standalone fine-tuned embedding encoder (no base download needed). Evaluation reports retrieval metrics `mrr`, `ndcg_at_10`, `recall_at_1`, `recall_at_5`, and `recall_at_10` (plus baseline deltas).

| File | Contents |
| --- | --- |
| `config.json`, `model.safetensors`, `tokenizer*.json` | Standard Hugging Face encoder weights (F32) and tokenizer. |
| `grad_embedding.json` | Runtime config ([`encoder_safetensors.schema.json`](../spec/artifacts/encoder_safetensors.schema.json)): `pooling` (`mean` \| `cls` \| `last_token`), `normalize` (`true`), `dimensions`, `max_seq_length`. |
| `modules.json`, `sentence_bert_config.json`, `1_Pooling/config.json`, `2_Normalize/.keep` | Sentence-Transformers compatibility metadata. |

```python
# loader: encoder_safetensors
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class Encoder:
    def __init__(self, bundle_dir, torch_dtype=torch.float32):
        bundle_dir = Path(bundle_dir)
        self.config = json.loads((bundle_dir / "grad_embedding.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(bundle_dir)
        self.model = AutoModel.from_pretrained(bundle_dir, torch_dtype=torch_dtype).eval()

    @torch.no_grad()
    def embed(self, texts):
        """L2-normalized embeddings, one row per text."""
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.config["max_seq_length"], return_tensors="pt"
        ).to(self.model.device)
        hidden = self.model(**batch).last_hidden_state.float()
        pooling = self.config["pooling"]
        if pooling == "cls":
            pooled = hidden[:, 0]
        elif pooling == "last_token":
            last_idx = batch["attention_mask"].sum(dim=1).clamp(min=1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
        else:
            mask = batch["attention_mask"][..., None].float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return F.normalize(pooled, dim=-1)
```

## Router and decision backbones

`router_bundle`, `decision_bundle`, and `reward_bundle` share one backbone: the base causal LM (with optional LoRA when `adapter.kind == "lora"`), pooling the final hidden state of the prompt's last token (left-truncated to `max_seq_len`) into float32 linear heads.

A config with `layer` (router bundles from the router recipe) runs only the text decoder's first `layer` layers and reads the last token's residual stream after them, without the final norm: Hugging Face's `hidden_states[layer]`, where `hidden_states[0]` is the embeddings. Only those layers' weights are loaded. Prompts are right-padded in a batch, and the feature is read at the last real token.

```python
# loader: backbone
import torch
from peft import PeftModel


def load_backbone(bundle_dir, config, dtype):
    """The base model's tokenizer and transformer (LoRA applied when the bundle has one), without the LM head."""
    if "layer" in config:
        return load_text_prefix(config, dtype)
    tokenizer, model = load_base(config, dtype)
    if config["adapter"]["kind"] == "lora":
        model = PeftModel.from_pretrained(model, str(bundle_dir)).eval().get_base_model()
    return tokenizer, model.get_decoder()


def load_text_prefix(config, dtype):
    """The text decoder's first config["layer"] layers, with the final norm an identity (frozen heads only)."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    repo = config["base_model_repo"]
    pin = {"revision": config["base_model_revision"]} if config["base_model_revision"] else {}
    tokenizer = AutoTokenizer.from_pretrained(repo, **pin)
    base = AutoConfig.from_pretrained(repo, **pin)
    text = base.get_text_config()
    text.num_hidden_layers = config["layer"]
    if getattr(text, "layer_types", None):
        text.layer_types = text.layer_types[: config["layer"]]
    arch = (base.architectures or [""])[0]
    cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else AutoModelForCausalLM
    model = cls.from_pretrained(repo, config=base, dtype=dtype, **pin)
    decoder = model.model.language_model if cls is not AutoModelForCausalLM else model.model
    decoder.norm = torch.nn.Identity()
    return tokenizer, decoder.eval()


def prompt_ids(tokenizer, config, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, **config["chat_template_kwargs"])
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids[-config["max_seq_len"] :]


@torch.no_grad()
def pooled_state(tokenizer, backbone, config, messages):
    """The float32 feature the heads read: the last prompt token's final hidden state (after `layer`, when set)."""
    ids = torch.tensor([prompt_ids(tokenizer, config, messages)], device=backbone.device)
    return backbone(input_ids=ids).last_hidden_state[0, -1].float().cpu()
```

## `router_bundle`

Predicts each candidate model's calibrated success probability (`sigmoid((weight @ h + bias) / temperatures[m])`, falling back to `temperature` on legacy bundles). When `policy == "utility"` (default whenever per-candidate `pricing` is present), routes to `argmax_m (p[m] - lambda * pricing[m])` over `route_order + [fallback_model]` (tie-break: cheaper cost, `fallback_model`, then `route_order`; `lambda: null` never offloads). When `policy == "threshold"` (or omitted in legacy bundles), selects the first model in `route_order` with `p >= threshold`, falling back to `fallback_model`.

- **Files:** `router_config.json` ([`router_bundle.schema.json`](../spec/artifacts/router_bundle.schema.json)) and `router_head.safetensors`, F32 tensors applied to the raw pooled feature. Version 3 (the router recipe's) has `head: {"kind": "mlp", "hidden": H, "activation": "gelu_erf", "layer_norm_eps": 1e-5}`: `LayerNorm(hidden_size, eps) -> Linear(hidden_size, H) -> GELU (erf) -> Linear(H, C)` with `norm.weight`/`norm.bias` `[hidden_size]`, `fc1.weight` `[H, hidden_size]`, `fc1.bias` `[H]`, `fc2.weight` `[C, H]`, `fc2.bias` `[C]` (decision_bundle v3's names without the question prefix; training dropout isn't applied at inference). Versions 1 and 2 have a linear head: `weight` `[C, hidden_size]`, `bias` `[C]`.
- **Version 3 backbone and render:** `base_model_revision` is the commit the features were read with, and `serving_revision` the one Gradiated Cloud serves the heads on (the same BF16 weights; `null` only for `test/*` dev models). `render_sha256` fingerprints the prompt format: the SHA-256 of `RENDER_PROBE`'s conversations (`server/trainer/grad_trainer/recipes/router.py`) rendered with `template_revision` and `chat_template_kwargs`, each text followed by U+001E. A server renders the same probe and refuses a bundle whose hash isn't its own. `fingerprint` is the router's contract fingerprint, which the SDKs compare with a typed `candidates` list: the SHA-256 of the canonical JSON `{"candidates": sorted(candidates), "fallback": fallback_model}` (keys sorted, no whitespace, UTF-8, as Python's `json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`). The router recipe trains only this head, on frozen `Qwen/Qwen3.5-2B` at a pinned `base_model_revision`, cut after `layer: 12` (`adapter.kind == "frozen_head"`, `pooling: "last_token"`, `max_seq_len` 8192 by default), so every router served on Cloud shares one truncated stock backbone. Its head is the MLP above (`hidden: 256`), trained with AdamW and early stopping on the selection fold. `head.kind` names the head; another kind would add its own tensors and fields under the same files and `format_version`, and a loader refuses a kind it doesn't know. `layer` and `head` are in `manifest.json` too. Older router bundles have no `layer` (the whole model, final norm included); those trained with `adapter.kind == "lora"` also carry LoRA files, and the loaders still read them.
- **Input:** conversation up to the last non-assistant turn (drop trailing assistant turns).
- **Shared policy cases:** [`spec/fixtures/router_policy.json`](../spec/fixtures/router_policy.json) holds the routing cases `RouterPolicy` (Python and TypeScript), the router recipe and Gradiated Cloud's router runtime all pass. `RouterPolicy.decide(logits, allowed=...)` applies the policy over a subset of candidates: the pool is `route_order` restricted to the subset, and when `fallback_model` is not offered the fallback is the offered candidate with the highest probability (ties: lower price, then candidate order).
- **Gradiated Cloud:** a published router is called with `client.router(name, fallback=...).select(messages)` in every SDK. The runtime applies this policy server-side.

```python
# loader: router_bundle
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def load_router_head(path, head):
    """The head as a function of the float32 pooled state: the MLP of `head`, or a legacy linear head."""
    t = load_file(str(path))
    if head is None:
        return lambda h: t["weight"] @ h + t["bias"]
    if head["kind"] != "mlp" or head["activation"] != "gelu_erf":
        raise ValueError(f"router head {head!r} is not supported by this loader")

    def mlp(h):
        x = F.layer_norm(h, h.shape[-1:], t["norm.weight"], t["norm.bias"], eps=head["layer_norm_eps"])
        x = F.gelu(F.linear(x, t["fc1.weight"], t["fc1.bias"]))  # exact (erf) GELU; dropout is train-only
        return F.linear(x, t["fc2.weight"], t["fc2.bias"])

    return mlp


class Router:
    def __init__(self, bundle_dir, dtype=torch.bfloat16):
        bundle_dir = Path(bundle_dir)
        self.config = json.loads((bundle_dir / "router_config.json").read_text())
        self.tokenizer, self.backbone = load_backbone(bundle_dir, self.config, dtype)
        self.head_logits = load_router_head(bundle_dir / self.config["head_file"], self.config.get("head"))

    def probabilities(self, messages):
        """Calibrated probability of a good answer, per candidate."""
        h = pooled_state(self.tokenizer, self.backbone, self.config, messages)
        temps = self.config.get("temperatures") or {}
        default_t = self.config["temperature"]
        scale = torch.tensor([temps.get(m, default_t) for m in self.config["candidates"]], dtype=torch.float64)
        probs = torch.sigmoid(self.head_logits(h).double() / scale)
        return dict(zip(self.config["candidates"], probs.tolist()))

    def route(self, messages):
        policy = self.config.get("policy", "threshold")
        fallback = self.config["fallback_model"]
        order = self.config["route_order"]
        if policy == "utility":
            lam = self.config.get("lambda")
            costs = self.config.get("pricing")
            if lam is None or not costs:
                return fallback
            probs = self.probabilities(messages)
            pool = [*order, fallback]
            order_idx = {m: i for i, m in enumerate(order)}
            return max(
                pool,
                key=lambda m: (
                    probs[m] - lam * costs[m],
                    -costs[m],
                    1 if m == fallback else 0,
                    -order_idx.get(m, len(order)),
                ),
            )
        threshold = self.config["threshold"]
        if threshold is not None:
            probs = self.probabilities(messages)
            for model in order:
                if probs[model] >= threshold:
                    return model
        return fallback
```

## `decision_bundle`

Multi-head calibrated classifier over a shared backbone, with one head per named question (`choice`, `noul`, or ordinal `score`).

- **Files:** `decision_config.json` ([`decision_bundle.schema.json`](../spec/artifacts/decision_bundle.schema.json)), `decision_head.safetensors` (per-question F32 weights/biases/thresholds), plus optional LoRA files.
- **Input:** string state as a single user message, structured state serialized with `json.dumps(state, sort_keys=True, ensure_ascii=False)`, or chat `messages` (trailing assistant turns dropped).

```python
# loader: decision_bundle
import torch
from safetensors.torch import load_file


class DecisionModel:
    def __init__(self, bundle_dir, dtype=torch.bfloat16):
        bundle_dir = Path(bundle_dir)
        self.config = json.loads((bundle_dir / "decision_config.json").read_text())
        self.tokenizer, self.backbone = load_backbone(bundle_dir, self.config, dtype)
        self.heads = {k: v.double() for k, v in load_file(str(bundle_dir / self.config["head_file"])).items()}

    @staticmethod
    def state_messages(state):
        text = state if isinstance(state, str) else json.dumps(state, sort_keys=True, ensure_ascii=False)
        return [{"role": "user", "content": text}]

    def probabilities(self, messages):
        """Per question: the probability of each option (choice, score), or [P(yes)] (noul)."""
        h = pooled_state(self.tokenizer, self.backbone, self.config, messages).double()
        out = {}
        for name, question in self.config["questions"].items():
            t = self.config["temperatures"][name]
            if question["type"] == "score":
                above = torch.sigmoid((self.heads[f"{name}.score.weight"] @ h + self.heads[f"{name}.thresholds"]) / t)
                cumulative = torch.cat([torch.ones(1, dtype=above.dtype), above, torch.zeros(1, dtype=above.dtype)])
                probs = (cumulative[:-1] - cumulative[1:]).clamp(min=0)
                probs = probs / probs.sum()
            else:
                z = (self.heads[f"{name}.weight"] @ h + self.heads[f"{name}.bias"]) / t
                probs = torch.sigmoid(z) if question["type"] == "noul" else torch.softmax(z, dim=0)
            out[name] = probs.tolist()
        return out

    def answers(self, messages):
        out = {}
        for name, probs in self.probabilities(messages).items():
            question = self.config["questions"][name]
            if question["type"] == "noul":
                out[name] = probs[0] >= 0.5
            else:
                out[name] = question["options"][max(range(len(probs)), key=probs.__getitem__)]
        return out
```

## `reward_bundle`

Scores a conversation ending in an assistant turn as a scalar in `[0, 1]` (`sigmoid(weight @ h + bias)`).

- **Files:** `reward_config.json` ([`reward_bundle.schema.json`](../spec/artifacts/reward_bundle.schema.json)), `reward_head.safetensors` (`weight` F32 `[1, hidden_size]`, `bias` F32 `[1]`), plus optional LoRA files.
- **Input:** full conversation ending with the assistant turn to score (`add_generation_prompt: false`).

```python
# loader: reward_bundle
import torch
from safetensors.torch import load_file


class RewardModel:
    def __init__(self, bundle_dir, dtype=torch.bfloat16):
        bundle_dir = Path(bundle_dir)
        self.config = json.loads((bundle_dir / "reward_config.json").read_text())
        self.tokenizer, self.backbone = load_backbone(bundle_dir, self.config, dtype)
        head = load_file(str(bundle_dir / self.config["head_file"]))
        self.weight, self.bias = head["weight"][0].double(), head["bias"][0].double()

    def score(self, messages):
        """The answer's score in [0, 1]; `messages` ends with the assistant turn to score."""
        h = pooled_state(self.tokenizer, self.backbone, self.config, messages).double()
        return float(torch.sigmoid(self.weight @ h + self.bias))
```

## Uploads and imports

Register externally trained weights with `grad artifacts upload PATH --base MODEL` or `grad artifacts import hf://owner/name[@revision] --base MODEL` (and `artifacts.upload` / `from_hf` in the SDKs).

An import worker validates every file against this spec and the base model's `config.json` (max 1,024 tar entries, 10 GiB uncompressed, 16 MiB JSON configs) before publishing an immutable artifact:

- **Safe formats only:** pickle weights (`.bin`, `.pt`, `.pth`, `.ckpt`), symlinks, and unsafe paths are rejected. Every `.safetensors` header is verified against its byte length.
- **`peft_lora` (and LoRA backbones):** validates `peft_type: "LORA"`, `task_type: "CAUSAL_LM"`, no DoRA/rsLoRA/biases/`modules_to_save`, matching `base_model_name_or_path`/revision, valid decoder `target_modules`, and exact `lora_A`/`lora_B` shapes (F32/F16/BF16) against the base model's dimensions. Rewrites `base_model_name_or_path` and `revision` to the base's pinned values. *(Note: importing external LoRAs for Qwen3.5+ and Gemma 4 bases is not yet supported; adapters trained by `grad` on those bases work everywhere.)*
- **`cartridge`, `merged_safetensors`, `encoder_safetensors`, `router_bundle`, `decision_bundle`, `reward_bundle`:** validates tensor shapes, `hidden_size`, `model_type`, and schema compliance against the base model.

Any validation failure returns `422 invalid_artifact` naming the offending file.

## `reference` (test only)

Local test runs using `GRAD_TRAINER_BACKEND=reference` produce `reference_model.json` with `deployable: false` and `base_model_repo: null`. Serving stacks must reject `reference` bundles.
