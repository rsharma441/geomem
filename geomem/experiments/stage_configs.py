"""Reproducible experiment preset configurations.

Each ``ExperimentConfig`` bundles a graph specification, a model architecture,
and training hyperparameters into a single importable object.  Pass one of
these to ``scripts/run_stage.py`` to reproduce a full experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

from geomem.training.config import ModelConfig, TrainConfig


@dataclass
class GraphConfig:
    """Parameters for synthetic path-star graph generation."""

    degree: int
    path_length: int
    k_eigenvectors: int
    holdout_fraction: float = 0.2


@dataclass
class ExperimentConfig:
    """Bundled configuration for a full experiment run."""

    name: str
    graph: GraphConfig
    model: ModelConfig
    train: TrainConfig


# ---------------------------------------------------------------------------
# Stage 0 — tiny model, small graph.  Good for sanity-checking geometry code.
# ---------------------------------------------------------------------------

Stage0Config = ExperimentConfig(
    name="stage0",
    graph=GraphConfig(degree=5, path_length=4, k_eigenvectors=3),
    model=ModelConfig(
        d_model=32, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=16
    ),
    train=TrainConfig(
        batch_size=16, lr=1e-3, weight_decay=1e-2, max_steps=500, seed=0
    ),
)

# ---------------------------------------------------------------------------
# Stage 1 — standard experiment.  Medium model, medium graph.
# ---------------------------------------------------------------------------

Stage1Config = ExperimentConfig(
    name="stage1",
    graph=GraphConfig(degree=8, path_length=5, k_eigenvectors=4),
    model=ModelConfig(
        d_model=64, n_layer=2, n_head=4, tied_embeddings=True, max_seq_len=32
    ),
    train=TrainConfig(
        batch_size=32, lr=1e-3, weight_decay=1e-2, max_steps=2000, seed=42
    ),
)

# ---------------------------------------------------------------------------
# Associative control — untied embeddings, used to study embedding vs
# output projection geometry independently.
# ---------------------------------------------------------------------------

AssocControlConfig = ExperimentConfig(
    name="assoc_control",
    graph=GraphConfig(degree=10, path_length=3, k_eigenvectors=5),
    model=ModelConfig(
        d_model=64, n_layer=2, n_head=4, tied_embeddings=False, max_seq_len=16
    ),
    train=TrainConfig(
        batch_size=32, lr=5e-4, weight_decay=1e-2, max_steps=3000, seed=7
    ),
)

# Convenience mapping used by CLI scripts
STAGE_MAP: dict[str, ExperimentConfig] = {
    "stage0": Stage0Config,
    "stage1": Stage1Config,
    "assoc_control": AssocControlConfig,
}
