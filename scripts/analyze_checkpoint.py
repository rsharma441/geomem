#!/usr/bin/env python3
"""Analyse a saved geomem checkpoint and print a JSON diagnostic report.

Usage
-----
    # Using a known stage to recover graph/model config automatically:
    python scripts/analyze_checkpoint.py --ckpt runs/stage1/checkpoint.pt --stage stage1

    # Or supply graph geometry manually:
    python scripts/analyze_checkpoint.py --ckpt path.pt --degree 8 --path-length 5 --k 4

    # Write report to file instead of stdout:
    python scripts/analyze_checkpoint.py --ckpt path.pt --stage stage1 --output report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geomem.data.datasets import build_edge_dataset
from geomem.data.graphs import generate_path_star
from geomem.diagnostics.embedding import run_embedding_diagnostics
from geomem.diagnostics.residual import run_layerwise_residual_diagnostics
from geomem.experiments.stage_configs import STAGE_MAP
from geomem.models.transformer import SmallTransformer
from geomem.training.config import ModelConfig
from geomem.training.trainer import load_checkpoint
from geomem.utils.logging import save_json, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute geometric diagnostics for a saved checkpoint."
    )
    parser.add_argument("--ckpt", required=True, help="Path to .pt checkpoint file")
    parser.add_argument(
        "--stage",
        choices=list(STAGE_MAP),
        help="Stage name — auto-recovers graph and model config from preset",
    )
    parser.add_argument("--degree", type=int, help="Graph degree (if not using --stage)")
    parser.add_argument("--path-length", type=int, dest="path_length", help="Arm length (if not using --stage)")
    parser.add_argument("--k", type=int, default=4, help="Number of Laplacian eigenvectors (default: 4)")
    parser.add_argument("--output", help="Write JSON report to this path instead of stdout")
    args = parser.parse_args()

    setup_logging()

    ckpt = load_checkpoint(args.ckpt)

    # ---- Recover graph / model config ----
    if args.stage:
        exp_cfg = STAGE_MAP[args.stage]
        degree = exp_cfg.graph.degree
        path_length = exp_cfg.graph.path_length
        k = exp_cfg.graph.k_eigenvectors
        model_cfg = exp_cfg.model
    else:
        if not (args.degree and args.path_length):
            parser.error("Provide --stage or both --degree and --path-length")
        degree = args.degree
        path_length = args.path_length
        k = args.k
        saved_mc = ckpt.get("model_config", {})
        model_cfg = ModelConfig(**saved_mc) if saved_mc else ModelConfig()

    graph = generate_path_star(degree, path_length)
    n_nodes = len(graph.nodes)

    # ---- Rebuild model ----
    model = SmallTransformer(model_cfg, vocab_size=n_nodes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ---- Diagnostics ----
    emb_diag = run_embedding_diagnostics(model, graph, k)
    res_diag = run_layerwise_residual_diagnostics(model, graph, k)

    report = {
        "checkpoint": args.ckpt,
        "step": ckpt.get("step"),
        "embedding_diagnostics": emb_diag,
        "residual_diagnostics": {str(i): v for i, v in res_diag.items()},
    }

    if args.output:
        save_json(report, args.output)
        print(f"Report saved to {args.output}")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
