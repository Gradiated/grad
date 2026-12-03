"""Decision heads on frozen linden-1 features: the fit, the metrics and the answer readout.

Pure functions over cached features, no model: ``h`` is linden-1's final post-norm hidden state
at a question prompt's last token (``[N, hidden]``) and ``z`` its logits for the question's
option labels (``[N, K]``; noul ``[N, 2]``, true then false). ``recipes/decision.py`` extracts
them; a GPU run can re-fit heads from saved features with :func:`fit_head` alone.

One residual MLP head per question::

    logits = alpha * base + fc2(Dropout(GELU(fc1(LayerNorm(h)))))
    base   = z[:, :K] (choice, score) | z[:, 0] - z[:, 1] (noul, one logit)

Trained twice: ``residual`` (alpha=1, fc2 zero-initialized, so training starts exactly at
zero-shot linden-1) and ``cold`` (alpha fixed at 0, fc2 default init). Each init tries every
learning rate in ``LRS`` with AdamW, cosine decay and early stopping on the selection fold's
loss; the state with the lowest selection loss wins, the untrained step-0 state included, so a
head is never worse than zero-shot on the selection fold. :func:`answer` is the reference
readout serving must match (to 1e-5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .linden_prompt import legend
from .metrics import expected_calibration_error, fit_temperature, per_class_report

HIDDEN = 256
DROPOUT = 0.15
LAYER_NORM_EPS = 1e-5
LRS = (3e-4, 1e-3)
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 64
#: Epochs for up to SMALL_N training examples, and above.
EPOCHS_SMALL, EPOCHS_LARGE, SMALL_N = 80, 50, 200
PATIENCE = 12
GRAD_CLIP = 1.0
EMD_WEIGHT = 0.5
INITS = ("residual", "cold")
LOSSES = {"choice": "cross_entropy", "noul": "bce_with_logits", "score": "ce_emd"}
#: linden-1's own readout: score answers use this softmax temperature (linden_prompt.SCORE_TEMPERATURE).
LINDEN_SCORE_TEMPERATURE = 0.6944


class ResidualHead(torch.nn.Module):
    """``alpha * base + fc2(dropout(gelu(fc1(layer_norm(h)))))``; parameter names are the bundle's."""

    def __init__(self, hidden_size: int, outputs: int, init: str = "residual", hidden: int = HIDDEN) -> None:
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.ones(1) if init == "residual" else torch.zeros(1))
        self.norm = torch.nn.LayerNorm(hidden_size, eps=LAYER_NORM_EPS)
        self.fc1 = torch.nn.Linear(hidden_size, hidden)
        self.drop = torch.nn.Dropout(DROPOUT)
        self.fc2 = torch.nn.Linear(hidden, outputs)
        if init == "residual":
            torch.nn.init.zeros_(self.fc2.weight)
            torch.nn.init.zeros_(self.fc2.bias)
        else:
            self.alpha.requires_grad_(False)  # cold start: linden-1's logits are not used

    def forward(self, h: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        return self.alpha * base + self.fc2(self.drop(F.gelu(self.fc1(self.norm(h)))))


def outputs_for(kind: str, options: Sequence[str]) -> int:
    return 1 if kind == "noul" else len(options)


def base_logits(kind: str, z: torch.Tensor, outputs: int) -> torch.Tensor:
    """linden-1's logits the residual adds to: ``[N, K]``, noul ``z_true - z_false`` as ``[N, 1]``."""
    if kind == "noul":
        return (z[:, 0] - z[:, 1])[:, None]
    return z[:, :outputs]


def head_loss(kind: str, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean loss: cross-entropy (choice), BCE with logits on soft labels (noul), and for score
    cross-entropy plus EMD_WEIGHT times the squared earth mover's distance between CDFs."""
    if kind == "noul":
        return F.binary_cross_entropy_with_logits(logits[:, 0], y.float())
    target = y.long()
    ce = F.cross_entropy(logits, target)
    if kind == "choice":
        return ce
    cdf = torch.cumsum(F.softmax(logits, dim=-1), dim=-1)
    truth = (torch.arange(logits.shape[1], device=logits.device)[None] >= target[:, None]).float()
    return ce + EMD_WEIGHT * ((cdf - truth) ** 2).mean()


@dataclass
class Fold:
    """One question's cached features and labels for a fold: h ``[N, H]``, z ``[N, K or 2]``, y ``[N]``."""

    h: torch.Tensor
    z: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def to(self, device: torch.device | str) -> Fold:
        return Fold(self.h.to(device).float(), self.z.to(device).float(), self.y.to(device).float())


@dataclass
class HeadFit:
    head: ResidualHead
    init: str
    lr: float | None
    select_loss: float | None
    zero_shot_loss: float | None
    epochs: dict[str, int] = field(default_factory=dict)
    #: The kept state's epoch (0: the init state before any step, e.g. zero-shot linden-1).
    best_epoch: int | None = None
    #: Epochs the kept (init, lr) run trained, and whether early stopping ended it.
    epochs_run: int = 0
    early_stopped: bool = False
    #: Per (init, lr): train and selection loss at each epoch, epoch 0 the init state
    #: (run report contract v1, docs/RUN_REPORTS.md).
    curves: list[dict[str, Any]] = field(default_factory=list)


def _loss_of(head: ResidualHead, kind: str, fold: Fold, outputs: int) -> float:
    head.eval()
    with torch.no_grad():
        return float(head_loss(kind, head(fold.h, base_logits(kind, fold.z, outputs)), fold.y))


def fit_head(
    kind: str,
    outputs: int,
    train: Fold,
    select: Fold | None,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    lrs: Sequence[float] = LRS,
    inits: Sequence[str] = INITS,
) -> HeadFit:
    """Fit one question's head (see the module docstring). Without a selection fold, only the
    residual init trains, at the first LR, for every epoch, and the last state is kept."""
    train = train.to(device)
    sel = select.to(device) if select is not None and len(select) else None
    hidden_size = int(train.h.shape[1])
    n = len(train)
    batch = max(1, min(BATCH_SIZE, n))
    epochs = EPOCHS_SMALL if n <= SMALL_N else EPOCHS_LARGE
    base_train = base_logits(kind, train.z, outputs)
    zero_shot = None
    if sel is not None:
        with torch.no_grad():
            zero_shot = float(head_loss(kind, base_logits(kind, sel.z, outputs), sel.y))

    best: tuple[float, dict[str, torch.Tensor], str, float, int] | None = None
    ran: dict[str, int] = {}
    curves: list[dict[str, Any]] = []
    stopped: dict[tuple[str, float], bool] = {}
    for init in inits if sel is not None else ("residual",):
        for lr in lrs if sel is not None else lrs[:1]:
            torch.manual_seed(seed)
            head = ResidualHead(hidden_size, outputs, init).to(device)
            params = [p for p in head.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            local_best, stale, done = math.inf, 0, 0
            points: list[dict[str, Any]] = []
            curves.append({"init": init, "lr": lr, "epochs": points})
            stopped[(init, lr)] = False
            if sel is not None:
                local_best = _loss_of(head, kind, sel, outputs)  # step 0 is a candidate
                if best is None or local_best < best[0]:
                    best = (local_best, _cpu_state(head), init, lr, 0)
            points.append({"epoch": 0, "train_loss": _loss_of(head, kind, train, outputs), "selection_loss": None if sel is None else local_best})
            for _ in range(epochs):
                head.train()
                order = torch.randperm(n, generator=generator).to(device)
                for start in range(0, n, batch):
                    idx = order[start : start + batch]
                    opt.zero_grad(set_to_none=True)
                    loss = head_loss(kind, head(train.h[idx], base_train[idx]), train.y[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                    opt.step()
                sched.step()
                done += 1
                train_loss = _loss_of(head, kind, train, outputs)
                if sel is None:
                    points.append({"epoch": done, "train_loss": train_loss, "selection_loss": None})
                    continue
                value = _loss_of(head, kind, sel, outputs)
                points.append({"epoch": done, "train_loss": train_loss, "selection_loss": value})
                if value < best[0]:  # type: ignore[index]
                    best = (value, _cpu_state(head), init, lr, done)
                if value < local_best - 1e-5:
                    local_best, stale = value, 0
                else:
                    stale += 1
                    if stale >= PATIENCE:
                        stopped[(init, lr)] = True
                        break
            ran[f"{init}@{lr:g}"] = done
            if sel is None:
                best = (math.nan, _cpu_state(head), init, lr, done)

    assert best is not None
    loss, state, init, lr, best_epoch = best
    head = ResidualHead(hidden_size, outputs, init)
    head.load_state_dict(state)
    head.alpha.requires_grad_(True)  # the stored head is a plain container; its alpha is data
    return HeadFit(
        head.eval(),
        init,
        lr,
        None if math.isnan(loss) else loss,
        zero_shot,
        ran,
        best_epoch=best_epoch,
        epochs_run=ran.get(f"{init}@{lr:g}", 0),
        early_stopped=stopped.get((init, lr), False),
        curves=curves,
    )


def _cpu_state(head: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()}


def head_logits(head: ResidualHead, kind: str, fold: Fold, outputs: int, device: torch.device | str = "cpu") -> torch.Tensor:
    head = head.to(device).eval()
    fold = fold.to(device)
    with torch.no_grad():
        return head(fold.h, base_logits(kind, fold.z, outputs)).float().cpu()


def zero_shot_logits(kind: str, z: torch.Tensor, outputs: int) -> torch.Tensor:
    """linden-1's own answer logits (before its fixed readout temperature)."""
    return base_logits(kind, z.float(), outputs)


def nll(kind: str, logits: torch.Tensor, y: torch.Tensor, temperature: float) -> float:
    scaled = logits.double() / temperature
    if kind == "noul":
        return float(F.binary_cross_entropy_with_logits(scaled[:, 0], y.double()))
    return float(F.cross_entropy(scaled, y.long()))


def calibrate(kind: str, logits: torch.Tensor, y: torch.Tensor) -> float:
    """The temperature minimizing NLL on ``logits`` (the selection fold); 1.0 with no rows."""
    if logits.shape[0] == 0:
        return 1.0
    return fit_temperature(lambda t: nll(kind, logits, y, t))


def probabilities(kind: str, logits: torch.Tensor, temperature: float) -> np.ndarray:
    """``[N]`` P(true) for noul, else ``[N, K]`` option probabilities."""
    scaled = logits.double() / temperature
    if kind == "noul":
        return torch.sigmoid(scaled[:, 0]).numpy()
    return torch.softmax(scaled, dim=-1).numpy()


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Area under the ROC curve (ties count half); None unless both classes occur."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    ranked = sorted(scores)
    rank: dict[float, float] = {}
    i = 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j] == ranked[i]:
            j += 1
        rank[ranked[i]] = (i + j + 1) / 2  # average 1-based rank of the tie group
        i = j
    total = sum(rank[s] for s in pos)
    return (total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def quadratic_weighted_kappa(truth: Sequence[int], predicted: Sequence[int], levels: int) -> float | None:
    """Cohen's kappa with quadratic weights; None when chance agreement leaves nothing to explain."""
    n = len(truth)
    if not n or levels < 2:
        return None
    observed = np.zeros((levels, levels))
    for a, b in zip(truth, predicted):
        observed[a, b] += 1
    expected = np.outer(observed.sum(1), observed.sum(0)) / n
    weights = np.array([[(i - j) ** 2 for j in range(levels)] for i in range(levels)]) / (levels - 1) ** 2
    denominator = float((weights * expected).sum())
    return None if denominator == 0 else 1.0 - float((weights * observed).sum()) / denominator


def question_metrics(kind: str, options: Sequence[str], probs: np.ndarray, y: torch.Tensor) -> dict[str, Any]:
    """Held-out metrics for one question from its probabilities (see :func:`probabilities`)."""
    if kind == "noul":
        p = [float(v) for v in probs]
        labels = [float(v) for v in y.tolist()]
        hard = [int(v >= 0.5) for v in labels]
        confidence = [max(v, 1 - v) for v in p]
        correct = [float((v >= 0.5) == bool(t)) for v, t in zip(p, hard)]
        return {
            "type": "noul",
            "examples": len(p),
            "accuracy": sum(correct) / len(p),
            "brier": sum((v - t) ** 2 for v, t in zip(p, labels)) / len(p),
            "auroc": auroc(p, hard),
            "ece": expected_calibration_error(confidence, correct),
        }
    truth = [int(v) for v in y.tolist()]
    preds = [int(row.argmax()) for row in probs]
    report: dict[str, Any] = per_class_report([options[t] for t in truth], [options[p] for p in preds], options)
    report.update(
        {
            "type": kind,
            "examples": len(truth),
            "ece": expected_calibration_error(
                [float(row.max()) for row in probs], [float(p == t) for p, t in zip(preds, truth)]
            ),
        }
    )
    if kind == "score":
        expected = [float((row * np.arange(len(row))).sum()) for row in probs]
        report["mae"] = sum(abs(e - t) for e, t in zip(expected, truth)) / len(truth)
        rounded = [min(len(options) - 1, max(0, int(np.rint(e)))) for e in expected]
        report["qwk"] = quadratic_weighted_kappa(truth, rounded, len(options))
    return report


def zero_shot_metrics(kind: str, options: Sequence[str], z: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    """The metrics of linden-1 answering zero-shot, as it serves (score at its fixed temperature)."""
    outputs = outputs_for(kind, options)
    temperature = LINDEN_SCORE_TEMPERATURE if kind == "score" else 1.0
    logits = zero_shot_logits(kind, z, outputs)
    report = question_metrics(kind, options, probabilities(kind, logits, temperature), y)
    report["nll"] = nll(kind, logits, y, temperature)
    return report


# ----------------------------------------------------------------------------- serving reference


def head_tensors(name: str, head: ResidualHead) -> dict[str, torch.Tensor]:
    """The head's bundle tensors (F32): ``<name>.alpha``, ``<name>.norm.*``, ``<name>.fc1.*``, ``<name>.fc2.*``."""
    return {f"{name}.{k}": v.detach().float().cpu().contiguous() for k, v in head.state_dict().items()}


def _linden_confidence(p: np.ndarray) -> float:
    entropy = -float(sum(x * math.log(x) for x in p if x > 0))
    return min(1.0, max(0.0, 1 - entropy / math.log(len(p))))


def answer(
    kind: str,
    options: Sequence[str],
    criteria: Any,
    tensors: Mapping[str, np.ndarray],
    name: str,
    temperature: float,
    h: np.ndarray,
    z: Sequence[float],
) -> dict[str, Any]:
    """The SystemOne answer of one question from ``h`` and its label logits ``z`` (labels in the
    trained option order), with exactly linden-1's answer fields. Float64 throughout."""
    t = {k[len(name) + 1 :]: np.asarray(v, dtype=np.float64) for k, v in tensors.items() if k.startswith(name + ".")}
    h = np.asarray(h, dtype=np.float64)
    zz = np.asarray(z, dtype=np.float64)
    k = 1 if kind == "noul" else len(options)
    base = np.array([zz[0] - zz[1]]) if kind == "noul" else zz[:k]
    x = (h - h.mean()) / np.sqrt(h.var() + LAYER_NORM_EPS) * t["norm.weight"] + t["norm.bias"]
    x = t["fc1.weight"] @ x + t["fc1.bias"]
    x = 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    logits = t["alpha"][0] * base + t["fc2.weight"] @ x + t["fc2.bias"]
    if kind == "noul":
        return {"type": "noul", "noul": 1.0 / (1.0 + math.exp(-logits[0] / temperature))}
    scaled = logits / temperature
    p = np.exp(scaled - scaled.max())
    p = p / p.sum()
    dist = {key: float(v) for key, v in zip(options, p)}
    if kind == "score":
        return {
            "type": "score",
            "score": float(sum(i * v for i, v in enumerate(p))),
            "legend": legend({"criteria": criteria}),
            "confidence": _linden_confidence(p),
            "probabilities": dist,
        }
    return {"type": "choice", "choice": max(dist, key=dist.__getitem__), "confidence": _linden_confidence(p), "probabilities": dist}
