"""Configuration dataclasses for geomem experiments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Configuration for model architecture."""

    d_model: int = 64
    n_layer: int = 2
    n_head: int = 4
    tied_embeddings: bool = True
    max_seq_len: int = 32


@dataclass
class TrainConfig:
    """Configuration for the training loop."""

    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    max_steps: int = 1000
    seed: int = 42
    log_every: int = 100
    save_every: int = 500
    checkpoint_dir: str = "checkpoints"
    device: str = "cpu"
