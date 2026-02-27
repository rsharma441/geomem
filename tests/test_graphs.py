"""Tests for the generalised graph types and Graph.from_adjacency."""

from __future__ import annotations

import math

import pytest
import torch

from geomem.data.graphs import (
    Graph,
    BalancedTreeGraph,
    CycleGraph,
    GridGraph,
    RandomRegularGraph,
    SBMGraph,
    compute_adjacency_matrix,
    compute_laplacian_eigenvectors,
    compute_laplacian_matrix,
    generate_balanced_tree,
    generate_cycle,
    generate_grid,
    generate_random_regular,
    generate_sbm,
)
from geomem.data.datasets import build_edge_dataset


# ---------------------------------------------------------------------------
# Graph.from_adjacency
# ---------------------------------------------------------------------------


class TestFromAdjacency:
    def test_triangle(self):
        A = torch.zeros(3, 3)
        A[0, 1] = A[1, 0] = 1
        A[1, 2] = A[2, 1] = 1
        A[0, 2] = A[2, 0] = 1
        g = Graph.from_adjacency(A)
        assert set(g.nodes) == {0, 1, 2}
        # Each undirected edge appears in both directions
        assert len(g.edges) == 6

    def test_returns_graph_instance(self):
        A = torch.eye(3) * 0  # no edges
        A[0, 1] = A[1, 0] = 1
        g = Graph.from_adjacency(A)
        assert isinstance(g, Graph)

    def test_round_trip(self):
        """from_adjacency → compute_adjacency_matrix round-trips correctly."""
        A_orig = torch.zeros(4, 4)
        for u, v in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            A_orig[u, v] = A_orig[v, u] = 1.0
        g = Graph.from_adjacency(A_orig)
        A_rt = compute_adjacency_matrix(g)
        assert torch.allclose(A_orig, A_rt)

    def test_weighted_treated_as_binary(self):
        A = torch.zeros(3, 3)
        A[0, 1] = A[1, 0] = 5.0  # weight > 1 still yields one edge
        g = Graph.from_adjacency(A)
        edge_pairs = {(u, v) for u, v in g.edges}
        assert (0, 1) in edge_pairs and (1, 0) in edge_pairs

    def test_pipeline_compatibility(self):
        """A graph built from_adjacency works with build_edge_dataset."""
        A = torch.zeros(4, 4)
        for u, v in [(0, 1), (1, 2), (2, 3)]:
            A[u, v] = A[v, u] = 1.0
        g = Graph.from_adjacency(A)
        ds = build_edge_dataset(g)
        assert ds["input_ids"].shape[1] == 2
        assert ds["labels"].shape[1] == 2


# ---------------------------------------------------------------------------
# CycleGraph
# ---------------------------------------------------------------------------


class TestCycleGraph:
    def test_type(self):
        g = generate_cycle(6)
        assert isinstance(g, CycleGraph)
        assert isinstance(g, Graph)

    @pytest.mark.parametrize("n", [3, 5, 8, 12])
    def test_node_count(self, n):
        g = generate_cycle(n)
        assert len(g.nodes) == n

    @pytest.mark.parametrize("n", [3, 5, 8, 12])
    def test_edge_count(self, n):
        g = generate_cycle(n)
        assert len(g.edges) == n  # one undirected edge per node

    def test_every_node_degree_2(self):
        g = generate_cycle(8)
        A = compute_adjacency_matrix(g)
        assert (A.sum(dim=1) == 2).all()

    def test_too_small_raises(self):
        with pytest.raises(ValueError):
            generate_cycle(2)

    def test_laplacian_pipeline(self):
        g = generate_cycle(6)
        L = compute_laplacian_matrix(g)
        assert L.shape == (6, 6)
        assert torch.allclose(L.sum(dim=1), torch.zeros(6), atol=1e-5)

    def test_build_edge_dataset(self):
        g = generate_cycle(5)
        ds = build_edge_dataset(g)
        # Both directions included → 2 * n_edges rows
        assert ds["input_ids"].shape == (2 * len(g.edges), 2)


# ---------------------------------------------------------------------------
# GridGraph
# ---------------------------------------------------------------------------


class TestGridGraph:
    def test_type(self):
        g = generate_grid(3, 4)
        assert isinstance(g, GridGraph)
        assert isinstance(g, Graph)

    @pytest.mark.parametrize("rows,cols", [(2, 2), (3, 4), (1, 5)])
    def test_node_count(self, rows, cols):
        g = generate_grid(rows, cols)
        assert len(g.nodes) == rows * cols

    def test_edge_count_2x2(self):
        g = generate_grid(2, 2)
        # Horizontal: 2 rows * 1 = 2; vertical: 1 col_pair * 2 = 2 → 4 total
        assert len(g.edges) == 4

    def test_edge_count_formula(self):
        rows, cols = 3, 4
        g = generate_grid(rows, cols)
        expected = rows * (cols - 1) + (rows - 1) * cols
        assert len(g.edges) == expected

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            generate_grid(0, 3)

    def test_laplacian_sum_rows_zero(self):
        g = generate_grid(3, 3)
        L = compute_laplacian_matrix(g)
        assert torch.allclose(L.sum(dim=1), torch.zeros(9), atol=1e-5)

    def test_build_edge_dataset(self):
        g = generate_grid(2, 3)
        ds = build_edge_dataset(g)
        assert ds["labels"][:, 0].eq(-100).all()


# ---------------------------------------------------------------------------
# BalancedTreeGraph
# ---------------------------------------------------------------------------


class TestBalancedTreeGraph:
    def test_type(self):
        g = generate_balanced_tree(branching=2, depth=3)
        assert isinstance(g, BalancedTreeGraph)
        assert isinstance(g, Graph)

    @pytest.mark.parametrize("branching,depth", [(2, 1), (2, 3), (3, 2)])
    def test_node_count(self, branching, depth):
        g = generate_balanced_tree(branching, depth)
        expected = sum(branching ** lvl for lvl in range(depth + 1))
        assert len(g.nodes) == expected

    def test_edge_count(self):
        # A tree on n nodes has n-1 edges
        g = generate_balanced_tree(3, 2)
        assert len(g.edges) == len(g.nodes) - 1

    def test_invalid_branching(self):
        with pytest.raises(ValueError):
            generate_balanced_tree(1, 3)

    def test_invalid_depth(self):
        with pytest.raises(ValueError):
            generate_balanced_tree(2, 0)

    def test_laplacian(self):
        g = generate_balanced_tree(2, 2)
        L = compute_laplacian_matrix(g)
        n = len(g.nodes)
        assert L.shape == (n, n)
        assert torch.allclose(L.sum(dim=1), torch.zeros(n), atol=1e-5)

    def test_eigenvectors_shape(self):
        g = generate_balanced_tree(2, 3)
        L = compute_laplacian_matrix(g)
        V = compute_laplacian_eigenvectors(L, k=3)
        assert V.shape == (len(g.nodes), 3)


# ---------------------------------------------------------------------------
# SBMGraph
# ---------------------------------------------------------------------------


class TestSBMGraph:
    def test_type(self):
        g = generate_sbm(3, 5, 0.8, 0.1, seed=0)
        assert isinstance(g, SBMGraph)
        assert isinstance(g, Graph)

    def test_node_count(self):
        g = generate_sbm(4, 6, 0.9, 0.05, seed=1)
        assert len(g.nodes) == 24

    def test_community_index_assigned(self):
        g = generate_sbm(3, 4, 0.9, 0.05, seed=0)
        # Nodes 0-3 → community 0, 4-7 → 1, 8-11 → 2
        for node in range(4):
            assert g.community_index[node] == 0
        for node in range(4, 8):
            assert g.community_index[node] == 1
        for node in range(8, 12):
            assert g.community_index[node] == 2

    def test_reproducible(self):
        g1 = generate_sbm(3, 5, 0.8, 0.1, seed=42)
        g2 = generate_sbm(3, 5, 0.8, 0.1, seed=42)
        assert sorted(g1.edges) == sorted(g2.edges)

    def test_different_seeds_differ(self):
        g1 = generate_sbm(4, 10, 0.8, 0.1, seed=0)
        g2 = generate_sbm(4, 10, 0.8, 0.1, seed=99)
        assert sorted(g1.edges) != sorted(g2.edges)

    def test_full_intra_no_inter(self):
        g = generate_sbm(2, 4, 1.0, 0.0, seed=0)
        # Only within-community edges: 2 * C(4,2) = 12
        assert len(g.edges) == 2 * math.comb(4, 2)

    def test_pipeline(self):
        g = generate_sbm(3, 5, 0.8, 0.05, seed=0)
        L = compute_laplacian_matrix(g)
        n = len(g.nodes)
        assert torch.allclose(L.sum(dim=1), torch.zeros(n), atol=1e-5)


# ---------------------------------------------------------------------------
# RandomRegularGraph
# ---------------------------------------------------------------------------


class TestRandomRegularGraph:
    def test_type(self):
        g = generate_random_regular(10, 3, seed=0)
        assert isinstance(g, RandomRegularGraph)
        assert isinstance(g, Graph)

    def test_node_count(self):
        g = generate_random_regular(8, 3, seed=0)
        assert len(g.nodes) == 8

    def test_every_node_has_correct_degree(self):
        n, d = 10, 4
        g = generate_random_regular(n, d, seed=7)
        A = compute_adjacency_matrix(g)
        assert (A.sum(dim=1) == d).all()

    def test_reproducible(self):
        g1 = generate_random_regular(10, 3, seed=42)
        g2 = generate_random_regular(10, 3, seed=42)
        assert sorted(g1.edges) == sorted(g2.edges)

    def test_invalid_odd_product_raises(self):
        with pytest.raises(ValueError):
            generate_random_regular(3, 3, seed=0)  # 3*3=9 is odd

    def test_invalid_degree_gte_n_raises(self):
        with pytest.raises(ValueError):
            generate_random_regular(4, 4, seed=0)

    def test_laplacian(self):
        g = generate_random_regular(8, 3, seed=0)
        L = compute_laplacian_matrix(g)
        n = len(g.nodes)
        assert torch.allclose(L.sum(dim=1), torch.zeros(n), atol=1e-5)

    def test_build_edge_dataset(self):
        g = generate_random_regular(6, 3, seed=0)
        ds = build_edge_dataset(g)
        assert ds["input_ids"].shape[1] == 2
