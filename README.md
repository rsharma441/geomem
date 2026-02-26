# geomem

A modular Python research library for studying **geometric memory and
representation structure** in small sequence models trained on synthetic graph
tasks.

## What it does

Train a tiny transformer on a path-star graph, then ask:

- Is the embedding matrix spectrally aligned with the graph Laplacian?
- Is the residual stream low-rank?
- Where does geometric structure emerge across layers?
- Does an auxiliary Laplacian-alignment loss change the subspace structure?

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.0.

## Quick start

### Run a stage from the CLI

```bash
python scripts/run_stage.py --stage stage0
```

Outputs in `runs/stage0/`:
- `checkpoint.pt` — model weights + configs
- `embedding_diagnostics.json` — stable rank, eigenspace gap, principal angles
- `residual_diagnostics.json` — per-layer residual geometry
- `eval_metrics.json` — final loss & accuracy
- `config.json` — full experiment config snapshot

### Analyse an existing checkpoint

```bash
python scripts/analyze_checkpoint.py --ckpt runs/stage1/checkpoint.pt --stage stage1
```

### Python API

```python
from geomem.data.graphs import generate_path_star
from geomem.data.datasets import build_edge_dataset
from geomem.models.transformer import SmallTransformer
from geomem.training.config import ModelConfig, TrainConfig
from geomem.training.trainer import train_model
from geomem.diagnostics.embedding import run_embedding_diagnostics
from geomem.utils.seed import set_seed

# Graph
graph = generate_path_star(degree=8, path_length=5)
dataset = build_edge_dataset(graph)

# Model
model_cfg = ModelConfig(d_model=64, n_layer=2, n_head=4, tied_embeddings=True)
set_seed(42)
model = SmallTransformer(model_cfg, vocab_size=len(graph.nodes))

# Train
train_cfg = TrainConfig(batch_size=32, lr=1e-3, max_steps=2000, seed=42)
metrics = train_model(model, dataset, train_cfg)

# Diagnose
diag = run_embedding_diagnostics(model, graph, k=4)
print(diag)
# {
#   'stable_rank': 3.7,
#   'eigenspace_gap': 0.12,
#   'projection_energy': 0.88,
#   'principal_angles_min': 4.2,
#   ...
# }
```

### Adding an auxiliary loss

```python
from geomem.losses.laplacian_alignment import LaplacianAlignmentLoss

aux = LaplacianAlignmentLoss(graph, k=4, weight=0.1)
metrics = train_model(model, dataset, train_cfg, auxiliary_losses=[aux], graph_context=graph)
```

## Project layout

```
geomem/
├── data/
│   ├── graphs.py          # Path-star graph generation + Laplacian
│   └── datasets.py        # Edge / path datasets, train/test splits
├── models/
│   ├── base.py            # Abstract BaseModel interface
│   └── transformer.py     # Decoder-only transformer
├── training/
│   ├── config.py          # ModelConfig, TrainConfig dataclasses
│   └── trainer.py         # train_model, evaluate_model, checkpointing
├── geometry/              # Pure math — no model dependencies
│   ├── rank.py            # stable_rank, gram_spectrum, spectral_gap_ratio
│   ├── spectral.py        # projection_energy, laplacian_eigenspace_gap
│   └── alignment.py       # principal_angles, subspace_overlap
├── diagnostics/
│   ├── embedding.py       # run_embedding_diagnostics
│   └── residual.py        # run_layerwise_residual_diagnostics
├── losses/
│   ├── laplacian_alignment.py
│   └── low_rank.py
├── experiments/
│   └── stage_configs.py   # Stage0Config, Stage1Config, AssocControlConfig
└── utils/
    ├── seed.py
    └── logging.py
scripts/
├── run_stage.py
└── analyze_checkpoint.py
tests/
├── test_geometry.py
├── test_data.py
└── test_training.py
```

## Running tests

```bash
pytest
```

## Key geometry metrics

| Metric | What it measures |
|---|---|
| `stable_rank` | Continuous rank: `‖E‖_F² / ‖E‖_2²` |
| `projection_energy` | Fraction of embedding energy in Laplacian k-eigenspace |
| `eigenspace_gap` | `1 − projection_energy`; lower = more aligned |
| `principal_angles` | Angles between embedding column space and Laplacian eigenspace |
| `subspace_overlap` | Sum of squared cosines of principal angles |
| `gram_spectrum` | Eigenvalues of `E Eᵀ`, reveals rank structure |

## Experiment presets

| Name | Graph | d_model | Layers | Steps |
|---|---|---|---|---|
| `stage0` | 5-arm × 4-deep | 32 | 1 | 500 |
| `stage1` | 8-arm × 5-deep | 64 | 2 | 2 000 |
| `assoc_control` | 10-arm × 3-deep | 64 | 2 | 3 000 |

## Design principles

1. **Strict separation** — geometry math never imports from models; diagnostics never import training code.
2. **Tensor-only geometry** — every function in `geomem.geometry` takes plain tensors and returns plain tensors.
3. **Inspectable models** — every model exposes `get_embedding_matrix()` and `get_residual_stream(layer_idx)`.
4. **Config-driven** — no magic constants; everything lives in dataclasses.
5. **Reproducible** — every run seeds Python, NumPy, and PyTorch before anything random happens.
