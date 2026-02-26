#!/usr/bin/env python3
"""Run a full geomem experiment stage.

Usage
-----
    python scripts/run_stage.py --stage stage0
    python scripts/run_stage.py --stage stage1 --output-dir my_runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the package importable when running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geomem.data.datasets import build_edge_dataset
from geomem.data.graphs import generate_path_star
from geomem.diagnostics.embedding import run_embedding_diagnostics
from geomem.diagnostics.residual import run_layerwise_residual_diagnostics
from geomem.experiments.stage_configs import STAGE_MAP
from geomem.models.transformer import SmallTransformer
from geomem.training.trainer import evaluate_model, save_checkpoint, train_model
from geomem.utils.logging import save_json, setup_logging
from geomem.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a geomem experiment stage.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=list(STAGE_MAP),
        help="Experiment stage name",
    )
    parser.add_argument(
        "--output-dir",
        default="runs",
        help="Root directory for output artefacts (default: runs/)",
    )
    args = parser.parse_args()

    setup_logging()

    cfg = STAGE_MAP[args.stage]
    output_dir = Path(args.output_dir) / cfg.name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== geomem | stage: {cfg.name} ===")

    # ---- Graph ----
    set_seed(cfg.train.seed)
    graph = generate_path_star(cfg.graph.degree, cfg.graph.path_length)
    n_nodes = len(graph.nodes)
    print(f"Graph: {n_nodes} nodes, {len(graph.edges)} edges")

    # ---- Dataset ----
    dataset = build_edge_dataset(graph)

    # ---- Model ----
    set_seed(cfg.train.seed)
    model = SmallTransformer(cfg.model, vocab_size=n_nodes)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # ---- Train ----
    metrics = train_model(model, dataset, cfg.train)

    # ---- Evaluate ----
    eval_metrics = evaluate_model(model, dataset, cfg.train)
    print(
        f"Eval — loss: {eval_metrics['loss']:.4f}  "
        f"acc: {eval_metrics['accuracy']:.3f}"
    )

    # ---- Checkpoint ----
    ckpt_path = output_dir / "checkpoint.pt"
    save_checkpoint(model, cfg.train, cfg.model, metrics, cfg.train.max_steps, ckpt_path)
    print(f"Checkpoint saved: {ckpt_path}")

    # ---- Diagnostics ----
    k = cfg.graph.k_eigenvectors
    emb_diag = run_embedding_diagnostics(model, graph, k)
    res_diag = run_layerwise_residual_diagnostics(model, graph, k)

    # ---- Save artefacts ----
    save_json(emb_diag, output_dir / "embedding_diagnostics.json")
    save_json({str(i): v for i, v in res_diag.items()}, output_dir / "residual_diagnostics.json")
    save_json(eval_metrics, output_dir / "eval_metrics.json")
    save_json(
        {
            "name": cfg.name,
            "graph": cfg.graph.__dict__,
            "model": cfg.model.__dict__,
            "train": cfg.train.__dict__,
        },
        output_dir / "config.json",
    )

    print(f"\nAll artefacts saved to: {output_dir}")
    print("\nEmbedding diagnostics:")
    for k_, v in emb_diag.items():
        print(f"  {k_}: {v}")


if __name__ == "__main__":
    main()
