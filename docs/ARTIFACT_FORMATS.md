# Artifact Bundle Formats

Every `grad` training run, trainer export, upload, or Hugging Face import produces an immutable `.grad.tar.gz` bundle containing trained weights, serving configuration, and a verified manifest. This specification covers the bundle envelope (`grad.artifact/1`), all seven weight formats, standalone Python reference loaders, and validation rules for external uploads.

- **JSON Schemas:** [`spec/artifacts/manifest.schema.json`](../spec/artifacts/manifest.schema.json) validates `manifest.json`; `<format>.schema.json` validates each format's config file.
- **Standalone reference loaders:** the Python blocks below use only `torch`, `transformers`, `peft`, and `safetensors` - zero `grad` runtime dependencies.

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
- `format_version` (currently `2`; `router_bundle` and `decision_bundle` `3`) versions each format's payload files and config. Readers accept `1` and `2` (version 2 adds required `provenance` to final manifests; version 1 manifests imply `source: "run"`), `router_bundle` also `3` (an MLP head on a truncated frozen backbone) and `decision_bundle` also `3` (per-question heads on frozen linden-1), and must reject unknown versions.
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
| `format_version` | integer | Format version (`1` or `2`; `router_bundle` and `decision_bundle` also `3`). |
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

# The format_versions this reader accepts: 2 only adds `provenance` to final manifests; decision_bundle 3
# is a new payload (heads on frozen linden-1).
FORMAT_VERSIONS = {
    "peft_lora": (1, 2),
    "merged_safetensors": (1, 2),
    "cartridge": (1, 2),
    "encoder_safetensors": (1, 2),
    "router_bundle": (1, 2, 3),
    "decision_bundle": (1, 2, 3),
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

Check the chat settings in `manifest.json` when serving an adapter.
- If `reasoning_effort` is present, pass it to the Qwen3.8 chat template to match the training prompt.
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

`router_bundle`, `reward_bundle`, and `decision_bundle` versions 1 and 2 share one backbone: the base causal LM (with optional LoRA when `adapter.kind == "lora"`), pooling the final hidden state of the prompt's last token (left-truncated to `max_seq_len`) into float32 linear heads.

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

Calibrated answers to named questions (`choice`, `noul`, or ordinal `score`) about a conversation or state: SystemOne's question shapes, read by per-question heads on frozen `gradiated/linden-1`. The `DecisionModelRecipe` writes `format_version` 3, which this section specifies; versions 1 and 2 (linear heads on a LoRA or frozen backbone, the [backbone](#router-and-decision-backbones) above) are still read.

- **Files:** `decision_config.json` ([`decision_bundle.schema.json`](../spec/artifacts/decision_bundle.schema.json)) and `decision_head.safetensors`. No adapter: the backbone is linden-1 as it is.
- **Backbone:** `base_model_revision` is the BF16 Hub commit the features were extracted with (the `bf16` branch of `gradiated/linden-1`); `serving_revision` is the FP8 commit Gradiated Cloud's linden-1 runtime serves the heads on. Both are `null` only for `test/*` dev models.
- **Prompt (`prompt_format: "linden@1"`):** linden-1's own `prompt.py` (`prompt_sha256` is its SHA-256; grad's byte-identical copy is `server/trainer/grad_trainer/linden_prompt.py`). The prompt text depends on the whole question set (whether the input is read twice, the header's stems, their order), so trainer and runtime render the same set: `Renderer(tokenizer).render(state, Q)` where `Q` holds every trained question in `questions` (bundle) order, each the record's (trainer) or request's (runtime) own definition when it carries that question and the trained definition otherwise, with criteria reordered to the trained `options` order (a `choice` question's object keys; `score` levels and `noul` as given). Only the needed prompts are forwarded: the trainer's answered questions, the runtime's requested ones. So a request asking any subset of the questions, in any order, reads exactly the training prompt for them (given the same wording). Tokenize each prompt without special tokens (the chat template writes them). The trainer skips records whose longest answered question prompt exceeds `max_seq_len`.
- **Features (`pooling: "answer_token"`):** one forward per question prompt. `h` is the decoder's final post-norm hidden state at the last prompt token (after `Answer:`, where linden-1 reads its answer); `z` are linden-1's logits for the question's option labels in the trained order: the LM head rows of the renderer's `label_ids[:K]`, with the model's final logit soft cap (`noul`: the labels of `true` then `false`). Serving may use the label log-probabilities instead: they differ from the logits by one constant per prompt, which cancels in the softmax and in `z_true - z_false`.
- **`decision_head.safetensors`:** all F32; per question `<name>`: `<name>.alpha` `[1]`, `<name>.norm.weight` and `<name>.norm.bias` `[hidden_size]`, `<name>.fc1.weight` `[head.hidden, hidden_size]`, `<name>.fc1.bias` `[head.hidden]`, `<name>.fc2.weight` `[K, head.hidden]`, `<name>.fc2.bias` `[K]`, where `K` is the number of options (`noul`: 1). Every tensor is finite with `|x| <= 1e4` (the trainer refuses to export, and imports refuse, anything else). Question names are 1 to 200 characters without `.`; a model has at most 64 questions.
- **Answer:** `logits = alpha * base + fc2(gelu_erf(fc1(layer_norm(h, eps=head.layer_norm_eps))))` with `base = z[:K]` (`choice`, `score`) or `z[0] - z[1]` (`noul`), then the question's `heads[<name>].temperature`: `choice` and `score` take `p = softmax(logits / T)`; `noul` is `sigmoid(logits[0] / T)`. The answer has linden-1's fields: `choice` (the most probable option), `confidence` (one minus the normalized entropy of `p`) and `probabilities` by option key; `noul`; `score` (`sum(i * p_i)`), `legend` (level index to its text), `confidence` and `probabilities`. Serving must match this loader to 1e-5.
- **`heads[<name>]`:** `init` (`residual`: trained from zero-shot linden-1, `alpha` starting at 1 and `fc2` at zero; `cold`: `alpha` fixed at 0), `temperature`, `outputs` (`K`) and `loss` (`cross_entropy`, `bce_with_logits`, or `ce_emd`: cross-entropy plus half the squared earth mover's distance between the CDFs).
- **`calibrated`** (also in `manifest.json`): `false` for checkpoints and runs without a held-out selection fold (temperatures 1.0). Gradiated Cloud serves calibrated decision models only.
- **`questions[<name>]`:** `type`, `options` (the trained order: `choice` keys, `["true", "false"]`, or `"0"` to `"K-1"`), and the `instructions` and `criteria` the run trained on, as SystemOne takes them (`noul` criteria: only the keys `true` and `false`). A request may send any subset of the questions, with any wording: the type must match, `choice` criteria must have exactly the trained keys (in any order) and `score` the trained number of levels. A `score` trained from a schema (`DecisionModelRecipe(schema=...)`) also has `levels`: each level's native value in level order (`[1, 2, 3]`, `["low", "mid", "high"]`), which labels were mapped to by value; serving ignores it and the SDKs use it to check and map answers (docs/MODEL_CONTRACTS.md). It isn't part of the fingerprint.
- **Score questions:** a question's levels are its `criteria`. Training data may give `score_range: [min, max]` instead, or with them (one level per rating). The levels are then the ratings, and numeric answers are ratings. With `levels` (a schema-trained score), a label is the level with that value. Otherwise, without `score_range`, a numeric answer is the level of that name (`3` is level `"3"`), or the level at that index only when no level name is a number. Any other number is rejected. `options` stay `"0"` to `"K-1"`, and the bundle doesn't record `score_range`.

```python
# loader: decision_bundle
import math

import numpy as np
import torch
from safetensors.numpy import load_file


class DecisionHeads:
    """A decision_bundle v3: linden-1 features in, SystemOne answers out."""

    def __init__(self, bundle_dir):
        bundle_dir = Path(bundle_dir)
        self.config = json.loads((bundle_dir / "decision_config.json").read_text())
        if self.config["format_version"] != 3:
            raise ValueError("this loader reads decision_bundle format_version 3")
        self.tensors = {k: v.astype(np.float64) for k, v in load_file(str(bundle_dir / self.config["head_file"])).items()}

    def asked(self, name, question=None):
        """A question as linden-1 is asked it: the trained wording by default, criteria in option order."""
        trained = self.config["questions"][name]
        question = question or {k: trained[k] for k in ("type", "instructions", "criteria") if trained[k] is not None}
        if question["type"] != trained["type"]:
            raise ValueError(f"{name} is a {trained['type']} question")
        criteria = question.get("criteria")
        if trained["type"] == "choice":
            if set(criteria) != set(trained["options"]):
                raise ValueError(f"{name} takes the options {trained['options']}")
            question = {**question, "criteria": {key: criteria[key] for key in trained["options"]}}
        if trained["type"] == "score" and len(criteria) != len(trained["options"]):
            raise ValueError(f"{name} takes {len(trained['options'])} levels")
        return question

    @torch.no_grad()
    def features(self, tokenizer, model, renderer, state, questions):
        """Per requested question name: (h, z) from one forward of its prompt. `renderer` is
        linden-1's prompt.Renderer(tokenizer); `model` the base causal LM (load_base). Every
        trained question is rendered (the requested wording where given), in bundle order."""
        everything = {name: self.asked(name, questions.get(name)) for name in self.config["questions"]}
        decoder = model.get_decoder()
        head = model.get_output_embeddings().weight
        cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
        out = {}
        prompts = renderer.render(state, everything).prompts
        for name in questions:
            text, keys = prompts[name]
            ids = torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device=head.device)
            h = decoder(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            z = h.float() @ head[renderer.label_ids[: len(keys)]].float().T
            out[name] = (h.float().cpu().numpy(), (torch.tanh(z / cap) * cap if cap else z).cpu().numpy())
        return out

    def logits(self, name, h, z):
        t = {k[len(name) + 1 :]: v for k, v in self.tensors.items() if k.startswith(name + ".")}
        kind = self.config["questions"][name]["type"]
        h, z = np.asarray(h, dtype=np.float64), np.asarray(z, dtype=np.float64)
        base = np.array([z[0] - z[1]]) if kind == "noul" else z[: len(t["fc2.bias"])]
        eps = self.config["head"]["layer_norm_eps"]
        x = (h - h.mean()) / np.sqrt(h.var() + eps) * t["norm.weight"] + t["norm.bias"]
        x = t["fc1.weight"] @ x + t["fc1.bias"]
        x = 0.5 * x * (1.0 + np.array([math.erf(v / math.sqrt(2.0)) for v in x]))
        return t["alpha"][0] * base + t["fc2.weight"] @ x + t["fc2.bias"]

    def answer(self, name, h, z, question=None):
        """The SystemOne answer of question `name` (criteria for a score legend: the trained ones by default)."""
        kind, options = self.config["questions"][name]["type"], self.config["questions"][name]["options"]
        scaled = self.logits(name, h, z) / self.config["heads"][name]["temperature"]
        if kind == "noul":
            return {"type": "noul", "noul": 1.0 / (1.0 + math.exp(-scaled[0]))}
        p = np.exp(scaled - scaled.max())
        p = p / p.sum()
        entropy = -sum(v * math.log(v) for v in p if v > 0)
        confidence = min(1.0, max(0.0, 1 - entropy / math.log(len(p))))
        probabilities = {key: float(v) for key, v in zip(options, p)}
        if kind == "choice":
            choice = max(probabilities, key=probabilities.__getitem__)
            return {"type": "choice", "choice": choice, "confidence": confidence, "probabilities": probabilities}
        criteria = self.asked(name, question)["criteria"]
        legend = {str(i): level if isinstance(level, str) else json.dumps(level) for i, level in enumerate(criteria)}
        return {"type": "score", "score": float(sum(i * v for i, v in enumerate(p))), "legend": legend,
                "confidence": confidence, "probabilities": probabilities}
```

The score `legend` above writes structured levels as JSON; linden-1 (and Gradiated Cloud) flatten them with `prompt.flatten`, which this loader leaves out to stay standalone. A version 1 or 2 bundle is read with the [backbone](#router-and-decision-backbones) loader and linear heads (`<name>.weight`/`<name>.bias`; score heads `<name>.score.weight` plus `<name>.thresholds`, cumulative logits).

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
