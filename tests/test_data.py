"""Unit tests for geomem.data — graph generation and dataset construction."""

from __future__ import annotations

import pytest
import torch

from geomem.data.datasets import build_edge_dataset, build_path_dataset, split_leaves
from geomem.data.graphs import (
    PathStarGraph,
    compute_adjacency_matrix,
    compute_laplacian_eigenvectors,
    compute_laplacian_matrix,
    generate_path_star,
)


class TestGeneratePathStar:
    def test_node_count(self) -> None:
        g = generate_path_star(degree=4, path_length=3)
        assert len(g.nodes) == 1 + 4 * 3

    def test_edge_count(self) -> None:
        degree, path_length = 4, 3
        g = generate_path_star(degree=degree, path_length=path_length)
        # One edge per step per arm = degree * path_length
        assert len(g.edges) == degree * path_length

    def test_hub_metadata(self) -> None:
        g = generate_path_star(degree=3, path_length=2)
        assert g.arm_index[0] == -1
        assert g.depth[0] == 0

    def test_leaf_depth(self) -> None:
        path_length = 4
        g = generate_path_star(degree=3, path_length=path_length)
        leaves = [n for n, d in g.depth.items() if d == path_length]
        assert len(leaves) == 3  # one per arm

    def test_all_nodes_have_metadata(self) -> None:
        g = generate_path_star(degree=5, path_length=3)
        for node in g.nodes:
            assert node in g.arm_index
            assert node in g.depth


class TestAdjacencyMatrix:
    def test_shape(self) -> None:
        g = generate_path_star(degree=3, path_length=3)
        A = compute_adjacency_matrix(g)
        n = len(g.nodes)
        assert A.shape == (n, n)

    def test_symmetric(self) -> None:
        g = generate_path_star(degree=4, path_length=4)
        A = compute_adjacency_matrix(g)
        assert torch.allclose(A, A.T)

    def test_binary(self) -> None:
        g = generate_path_star(degree=3, path_length=2)
        A = compute_adjacency_matrix(g)
        assert ((A == 0.0) | (A == 1.0)).all()


class TestLaplacianMatrix:
    def test_shape(self) -> None:
        g = generate_path_star(degree=3, path_length=3)
        L = compute_laplacian_matrix(g)
        n = len(g.nodes)
        assert L.shape == (n, n)

    def test_symmetric(self) -> None:
        g = generate_path_star(degree=4, path_length=3)
        L = compute_laplacian_matrix(g)
        assert torch.allclose(L, L.T, atol=1e-6)

    def test_positive_semidefinite(self) -> None:
        g = generate_path_star(degree=3, path_length=4)
        L = compute_laplacian_matrix(g)
        eigenvalues = torch.linalg.eigvalsh(L)
        assert (eigenvalues >= -1e-5).all()

    def test_row_sums_zero(self) -> None:
        g = generate_path_star(degree=5, path_length=2)
        L = compute_laplacian_matrix(g)
        assert torch.allclose(L.sum(dim=1), torch.zeros(len(g.nodes)), atol=1e-5)


class TestLaplacianEigenvectors:
    def test_shape(self) -> None:
        g = generate_path_star(degree=4, path_length=4)
        L = compute_laplacian_matrix(g)
        k = 3
        V_k = compute_laplacian_eigenvectors(L, k)
        assert V_k.shape == (len(g.nodes), k)

    def test_orthonormal_columns(self) -> None:
        g = generate_path_star(degree=3, path_length=3)
        L = compute_laplacian_matrix(g)
        k = 4
        V_k = compute_laplacian_eigenvectors(L, k)
        # V_k^T V_k should be close to I_k
        gram = V_k.T @ V_k
        assert torch.allclose(gram, torch.eye(k), atol=1e-5)


class TestBuildEdgeDataset:
    def test_shape(self) -> None:
        g = generate_path_star(degree=3, path_length=2)
        ds = build_edge_dataset(g)
        n_edges = len(g.edges)
        assert ds["input_ids"].shape == (2 * n_edges, 2)
        assert ds["labels"].shape == (2 * n_edges, 2)

    def test_dtype(self) -> None:
        g = generate_path_star(degree=2, path_length=2)
        ds = build_edge_dataset(g)
        assert ds["input_ids"].dtype == torch.long
        assert ds["labels"].dtype == torch.long

    def test_position_zero_masked(self) -> None:
        g = generate_path_star(degree=2, path_length=2)
        ds = build_edge_dataset(g)
        assert (ds["labels"][:, 0] == -100).all()

    def test_label_matches_destination(self) -> None:
        g = generate_path_star(degree=2, path_length=2)
        ds = build_edge_dataset(g)
        for i in range(len(ds["input_ids"])):
            assert ds["input_ids"][i, 1] == ds["labels"][i, 1]


class TestBuildPathDataset:
    def test_shape(self) -> None:
        degree, path_length = 4, 3
        g = generate_path_star(degree=degree, path_length=path_length)
        ds = build_path_dataset(g)
        assert ds["input_ids"].shape == (degree, path_length + 1)
        assert ds["labels"].shape == (degree, path_length + 1)

    def test_hub_label_masked(self) -> None:
        g = generate_path_star(degree=3, path_length=4)
        ds = build_path_dataset(g)
        assert (ds["labels"][:, 0] == -100).all()

    def test_all_paths_start_at_hub(self) -> None:
        g = generate_path_star(degree=5, path_length=3)
        ds = build_path_dataset(g)
        assert (ds["input_ids"][:, 0] == 0).all()


class TestSplitLeaves:
    def test_returns_two_subgraphs(self) -> None:
        g = generate_path_star(degree=6, path_length=3)
        train_g, test_g = split_leaves(g, holdout_fraction=0.2)
        assert isinstance(train_g, PathStarGraph)
        assert isinstance(test_g, PathStarGraph)

    def test_disjoint_arm_sets(self) -> None:
        g = generate_path_star(degree=6, path_length=3)
        train_g, test_g = split_leaves(g, holdout_fraction=0.33)
        train_arms = set(v for v in train_g.arm_index.values() if v != -1)
        test_arms = set(v for v in test_g.arm_index.values() if v != -1)
        assert train_arms.isdisjoint(test_arms)

    def test_hub_present_in_both(self) -> None:
        g = generate_path_star(degree=4, path_length=2)
        train_g, test_g = split_leaves(g, holdout_fraction=0.25)
        assert 0 in train_g.nodes
        assert 0 in test_g.nodes
