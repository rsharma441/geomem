"""Training loop for geomem models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from geomem.models.base import BaseModel
from geomem.training.config import ModelConfig, TrainConfig
from geomem.utils.seed import set_seed


def train_model(
    model: BaseModel,
    dataset: dict[str, Tensor],
    config: TrainConfig,
    auxiliary_losses: Optional[List] = None,
    graph_context: Any = None,
) -> dict[str, list]:
    """Train a model on a tokenized dataset.

    Calls :func:`~geomem.utils.seed.set_seed` at the start so that training
    is deterministic given the same ``config.seed``.  For full reproducibility,
    also seed before constructing the model.

    Args:
        model: A :class:`~geomem.models.base.BaseModel` instance.
        dataset: Dict with ``'input_ids'`` and ``'labels'`` tensors.
        config: Training configuration.
        auxiliary_losses: Optional list of
            :class:`~geomem.losses.LaplacianAlignmentLoss` / similar modules.
            Each is called as ``aux(model, graph_context)`` and its scalar
            output is added to the main loss.
        graph_context: Passed verbatim to each auxiliary loss.

    Returns:
        Dict with lists ``'steps'``, ``'loss'``, and ``'accuracy'``.
    """
    set_seed(config.seed)

    device = torch.device(config.device)
    model = model.to(device)

    input_ids = dataset["input_ids"].to(device)
    labels = dataset["labels"].to(device)

    loader = DataLoader(
        TensorDataset(input_ids, labels),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    metrics: dict[str, list] = {"steps": [], "loss": [], "accuracy": []}
    step = 0

    model.train()
    while step < config.max_steps:
        for batch_input, batch_labels in loader:
            if step >= config.max_steps:
                break

            optimizer.zero_grad()
            out = model(batch_input, labels=batch_labels)
            loss: Tensor = out["loss"]

            if auxiliary_losses:
                for aux in auxiliary_losses:
                    loss = loss + aux(model, graph_context)

            loss.backward()
            optimizer.step()

            if step % config.log_every == 0:
                acc = _compute_accuracy(out["logits"], batch_labels)
                metrics["steps"].append(step)
                metrics["loss"].append(loss.item())
                metrics["accuracy"].append(acc)
                print(
                    f"Step {step:5d} | loss={loss.item():.4f} | acc={acc:.3f}"
                )

            step += 1

    return metrics


def evaluate_model(
    model: BaseModel,
    dataset: dict[str, Tensor],
    config: TrainConfig,
) -> dict[str, float]:
    """Evaluate a model on a dataset.

    Args:
        model: A :class:`~geomem.models.base.BaseModel` instance.
        dataset: Dict with ``'input_ids'`` and ``'labels'`` tensors.
        config: Training config (used for device selection).

    Returns:
        Dict with ``'loss'`` and ``'accuracy'``.
    """
    device = torch.device(config.device)
    model = model.to(device).eval()

    input_ids = dataset["input_ids"].to(device)
    labels = dataset["labels"].to(device)

    with torch.no_grad():
        out = model(input_ids, labels=labels)

    return {
        "loss": out["loss"].item(),
        "accuracy": _compute_accuracy(out["logits"], labels),
    }


def save_checkpoint(
    model: BaseModel,
    train_config: TrainConfig,
    model_config: ModelConfig,
    metrics: dict,
    step: int,
    path: str | Path,
) -> None:
    """Save a model checkpoint together with configs and metrics.

    Also writes a ``<path>.metrics.json`` sidecar for quick inspection.

    Args:
        model: Trained model.
        train_config: Training configuration.
        model_config: Model architecture configuration.
        metrics: Logged training metrics dict.
        step: Current training step.
        path: Destination ``.pt`` file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "train_config": train_config.__dict__,
            "model_config": model_config.__dict__,
            "metrics": metrics,
            "step": step,
        },
        path,
    )

    metrics_path = path.with_suffix(".metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)


def load_checkpoint(path: str | Path) -> dict:
    """Load a checkpoint from disk.

    Args:
        path: Path to a ``.pt`` checkpoint file.

    Returns:
        Dict with ``model_state_dict``, ``train_config``, ``model_config``,
        ``metrics``, and ``step``.
    """
    return torch.load(Path(path), map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compute_accuracy(logits: Tensor, labels: Tensor) -> float:
    """Per-token accuracy, ignoring positions where ``labels == -100``."""
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0
    preds = logits.argmax(dim=-1)
    correct = (preds[mask] == labels[mask]).float().sum()
    return (correct / mask.sum()).item()
