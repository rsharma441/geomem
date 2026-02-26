"""Unit tests for geomem.geometry — pure math, no model dependencies."""

from __future__ import annotations

import pytest
import torch

from geomem.geometry.alignment import principal_angles, subspace_overlap
from geomem.geometry.rank import (
    gram_matrix,
    gram_spectrum,
    spectral_gap_ratio,
    stable_rank,
)
from geomem.geometry.spectral import gap_vs_k, laplacian_eigenspace_gap, projection_energy


# ---- stable_rank -----------------------------------------------------------


class TestStableRank:
    def test_rank_one_matrix(self) -> None:
        v = torch.zeros(5)
        v[0] = 1.0
        E = v.unsqueeze(1) @ v.unsqueeze(0)  # rank-1
        assert abs(stable_rank(E) - 1.0) < 1e-4

    def test_identity(self) -> None:
        E = torch.eye(4)
        assert abs(stable_rank(E) - 4.0) < 1e-4

    def test_zero_matrix(self) -> None:
        assert stable_rank(torch.zeros(3, 3)) == 0.0

    def test_geq_one_for_nonzero(self) -> None:
        E = torch.randn(10, 5)
        assert stable_rank(E) >= 1.0 - 1e-4

    def test_leq_min_dim(self) -> None:
        E = torch.randn(6, 4)
        assert stable_rank(E) <= min(6, 4) + 1e-4


# ---- gram_matrix / gram_spectrum -------------------------------------------


class TestGramMatrix:
    def test_shape(self) -> None:
        E = torch.randn(5, 3)
        assert gram_matrix(E).shape == (5, 5)

    def test_symmetric(self) -> None:
        E = torch.randn(6, 4)
        G = gram_matrix(E)
        assert torch.allclose(G, G.T, atol=1e-5)


class TestGramSpectrum:
    def test_nonnegative(self) -> None:
        E = torch.randn(8, 4)
        assert (gram_spectrum(E) >= -1e-5).all()

    def test_descending(self) -> None:
        E = torch.randn(6, 4)
        s = gram_spectrum(E)
        assert (s[:-1] >= s[1:] - 1e-5).all()


class TestSpectralGapRatio:
    def test_ratio_positive(self) -> None:
        E = torch.randn(5, 3)
        assert spectral_gap_ratio(E) > 0

    def test_rank_one_very_large(self) -> None:
        # A (n, 1) matrix has Gram rank 1; λ₂ is near-zero numerically,
        # so the ratio is very large (not necessarily exactly inf due to fp).
        v = torch.randn(5)
        E = v.unsqueeze(1)
        ratio = spectral_gap_ratio(E)
        assert ratio > 1e5


# ---- projection_energy -----------------------------------------------------


class TestProjectionEnergy:
    def test_full_projection_is_one(self) -> None:
        n, d = 6, 4
        E = torch.randn(n, d)
        Q, _ = torch.linalg.qr(E)  # orthonormal basis for col(E) in R^n
        # V_k spans same column space as E (just orthonormalized)
        # projection energy should be 1
        energy = projection_energy(E, Q)
        assert abs(energy - 1.0) < 1e-4

    def test_zero_matrix(self) -> None:
        E = torch.zeros(5, 3)
        V_k = torch.eye(5)[:, :2]
        assert projection_energy(E, V_k) == 0.0

    def test_energy_in_range(self) -> None:
        E = torch.randn(8, 4)
        V_k, _ = torch.linalg.qr(torch.randn(8, 3))
        energy = projection_energy(E, V_k)
        assert 0.0 - 1e-5 <= energy <= 1.0 + 1e-5


class TestLaplacianEigenspaceGap:
    def test_gap_plus_energy_equals_one(self) -> None:
        E = torch.randn(7, 4)
        V_k, _ = torch.linalg.qr(torch.randn(7, 2))
        gap = laplacian_eigenspace_gap(E, V_k)
        energy = projection_energy(E, V_k)
        assert abs(gap + energy - 1.0) < 1e-5

    def test_gap_in_range(self) -> None:
        E = torch.randn(6, 3)
        V_k, _ = torch.linalg.qr(torch.randn(6, 2))
        gap = laplacian_eigenspace_gap(E, V_k)
        assert 0.0 - 1e-5 <= gap <= 1.0 + 1e-5


class TestGapVsK:
    def test_returns_dict_with_right_keys(self) -> None:
        E = torch.randn(6, 4)
        V = torch.randn(6, 6)
        result = gap_vs_k(E, V, [1, 2, 3])
        assert set(result.keys()) == {1, 2, 3}

    def test_monotone_decreasing(self) -> None:
        # More eigenvectors → smaller gap
        n = 8
        E = torch.randn(n, 4)
        _, V = torch.linalg.eigh(torch.eye(n))  # identity Laplacian (trivial)
        result = gap_vs_k(E, V, [1, 2, 3, 4])
        gaps = [result[k] for k in [1, 2, 3, 4]]
        for i in range(len(gaps) - 1):
            assert gaps[i] >= gaps[i + 1] - 1e-5


# ---- principal_angles ------------------------------------------------------


class TestPrincipalAngles:
    def test_same_subspace_zero_angles(self) -> None:
        n, k = 10, 3
        V = torch.randn(n, k)
        # E with same column space
        E = V @ torch.randn(k, k)
        angles = principal_angles(E, V)
        assert (angles < 0.5).all()  # < 0.5 degrees

    def test_degrees_range(self) -> None:
        E = torch.randn(8, 4)
        V_k = torch.randn(8, 3)
        angles = principal_angles(E, V_k)
        assert (angles >= 0.0 - 1e-3).all()
        assert (angles <= 90.0 + 1e-3).all()

    def test_sorted_ascending(self) -> None:
        E = torch.randn(8, 4)
        V_k = torch.randn(8, 3)
        angles = principal_angles(E, V_k)
        if len(angles) > 1:
            assert (angles[1:] >= angles[:-1] - 1e-5).all()

    def test_trivial_subspace_empty(self) -> None:
        E = torch.zeros(5, 3)
        V_k = torch.randn(5, 2)
        angles = principal_angles(E, V_k)
        assert len(angles) == 0


# ---- subspace_overlap ------------------------------------------------------


class TestSubspaceOverlap:
    def test_same_subspace_max_overlap(self) -> None:
        n, k = 10, 3
        V = torch.randn(n, k)
        E = V @ torch.randn(k, k)  # same column space
        overlap = subspace_overlap(E, V)
        assert abs(overlap - k) < 0.05

    def test_nonnegative(self) -> None:
        E = torch.randn(8, 4)
        V_k = torch.randn(8, 3)
        assert subspace_overlap(E, V_k) >= -1e-5

    def test_zero_matrix(self) -> None:
        E = torch.zeros(5, 3)
        V_k = torch.randn(5, 2)
        assert subspace_overlap(E, V_k) == 0.0
