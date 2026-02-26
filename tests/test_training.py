"""Unit tests for training determinism, model interface, and diagnostics."""

from __future__ import annotations

import torch

from geomem.data.datasets import build_edge_dataset
from geomem.data.graphs import generate_path_star
from geomem.diagnostics.embedding import run_embedding_diagnostics
from geomem.diagnostics.residual import run_layerwise_residual_diagnostics
from geomem.losses.laplacian_alignment import LaplacianAlignmentLoss
from geomem.losses.low_rank import LowRankPenalty
from geomem.models.transformer import SmallTransformer
from geomem.training.config import ModelConfig, TrainConfig
from geomem.training.trainer import evaluate_model, train_model
from geomem.utils.seed import set_seed


def _make_config() -> tuple[SmallTransformer, dict, TrainConfig, ModelConfig]:
    graph = generate_path_star(degree=3, path_length=2)
    n_nodes = len(graph.nodes)
    dataset = build_edge_dataset(graph)
    model_cfg = ModelConfig(d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8)
    train_cfg = TrainConfig(
        batch_size=8, lr=1e-3, weight_decay=1e-2, max_steps=10, seed=42, log_every=5
    )
    set_seed(train_cfg.seed)
    model = SmallTransformer(model_cfg, vocab_size=n_nodes)
    return model, dataset, train_cfg, model_cfg


class TestDeterministicTraining:
    def test_same_seed_same_metrics(self) -> None:
        graph = generate_path_star(degree=3, path_length=2)
        n_nodes = len(graph.nodes)
        dataset = build_edge_dataset(graph)
        model_cfg = ModelConfig(
            d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8
        )
        train_cfg = TrainConfig(
            batch_size=8, lr=1e-3, weight_decay=1e-2, max_steps=10, seed=42, log_every=5
        )

        set_seed(42)
        model1 = SmallTransformer(model_cfg, vocab_size=n_nodes)
        metrics1 = train_model(model1, dataset, train_cfg)

        set_seed(42)
        model2 = SmallTransformer(model_cfg, vocab_size=n_nodes)
        metrics2 = train_model(model2, dataset, train_cfg)

        assert metrics1["loss"] == metrics2["loss"]
        assert metrics1["accuracy"] == metrics2["accuracy"]


class TestModelInterface:
    def test_embedding_matrix_shape(self) -> None:
        model, _, _, cfg = _make_config()
        E = model.get_embedding_matrix()
        n_nodes = 1 + 3 * 2
        assert E.shape == (n_nodes, cfg.d_model)

    def test_residual_stream_cached_after_forward(self) -> None:
        model, dataset, _, _ = _make_config()
        model.eval()
        x = dataset["input_ids"][:2]
        with torch.no_grad():
            model(x)
        H = model.get_residual_stream(0)
        assert H.shape[0] == 2

    def test_residual_stream_raises_before_forward(self) -> None:
        graph = generate_path_star(degree=2, path_length=2)
        n = len(graph.nodes)
        cfg = ModelConfig(d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8)
        model = SmallTransformer(cfg, vocab_size=n)
        try:
            model.get_residual_stream(0)
            assert False, "Expected RuntimeError"
        except RuntimeError:
            pass

    def test_forward_returns_loss_with_labels(self) -> None:
        model, dataset, _, _ = _make_config()
        x = dataset["input_ids"][:4]
        y = dataset["labels"][:4]
        out = model(x, labels=y)
        assert "loss" in out
        assert out["loss"].item() >= 0


class TestEvaluate:
    def test_evaluate_returns_loss_and_acc(self) -> None:
        model, dataset, train_cfg, _ = _make_config()
        metrics = evaluate_model(model, dataset, train_cfg)
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] >= 0
        assert 0.0 <= metrics["accuracy"] <= 1.0


class TestLosses:
    def test_laplacian_loss_scalar(self) -> None:
        graph = generate_path_star(degree=3, path_length=2)
        n = len(graph.nodes)
        model_cfg = ModelConfig(d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8)
        model = SmallTransformer(model_cfg, vocab_size=n)
        loss_fn = LaplacianAlignmentLoss(graph, k=2, weight=1.0)
        loss = loss_fn(model)
        assert loss.ndim == 0
        assert 0.0 <= loss.item() <= 1.0 + 1e-5

    def test_low_rank_penalty_scalar(self) -> None:
        graph = generate_path_star(degree=3, path_length=2)
        n = len(graph.nodes)
        model_cfg = ModelConfig(d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8)
        model = SmallTransformer(model_cfg, vocab_size=n)
        loss_fn = LowRankPenalty(weight=1.0)
        loss = loss_fn(model)
        assert loss.ndim == 0
        assert loss.item() > 0

    def test_laplacian_loss_has_gradient(self) -> None:
        graph = generate_path_star(degree=3, path_length=2)
        n = len(graph.nodes)
        model_cfg = ModelConfig(d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8)
        model = SmallTransformer(model_cfg, vocab_size=n)
        loss_fn = LaplacianAlignmentLoss(graph, k=2)
        loss = loss_fn(model)
        loss.backward()
        grad = model.token_embed.weight.grad
        assert grad is not None
        assert grad.abs().sum().item() > 0


class TestDiagnostics:
    def test_embedding_diagnostics_keys(self) -> None:
        graph = generate_path_star(degree=3, path_length=2)
        n = len(graph.nodes)
        model_cfg = ModelConfig(d_model=16, n_layer=1, n_head=2, tied_embeddings=True, max_seq_len=8)
        model = SmallTransformer(model_cfg, vocab_size=n)
        diag = run_embedding_diagnostics(model, graph, k=2)
        for key in ("stable_rank", "eigenspace_gap", "projection_energy", "subspace_overlap"):
            assert key in diag

    def test_residual_diagnostics_layer_count(self) -> None:
        graph = generate_path_star(degree=3, path_length=2)
        n = len(graph.nodes)
        model_cfg = ModelConfig(d_model=16, n_layer=2, n_head=2, tied_embeddings=True, max_seq_len=8)
        model = SmallTransformer(model_cfg, vocab_size=n)
        diag = run_layerwise_residual_diagnostics(model, graph, k=2)
        # layer 0 (embedding) + 2 blocks = 3 total
        assert len(diag) == 3
