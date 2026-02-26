"""Subspace alignment metrics via principal angles.

All functions operate on plain tensors with no model dependencies.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _column_space_basis(M: Tensor, tol_factor: float = 1e-5) -> Tensor:
    """Return an orthonormal basis for the numerical column space of M.

    Uses SVD and discards singular vectors whose singular value is below
    ``tol_factor * sigma_max``.

    Args:
        M: Float tensor of shape ``(n, d)``.
        tol_factor: Relative threshold for numerical rank.

    Returns:
        Orthonormal matrix of shape ``(n, r)`` where ``r`` is the numerical rank.
    """
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    if S.numel() == 0 or S.max().item() == 0.0:
        return U[:, :0]
    tol = tol_factor * S.max().item()
    r = int((S > tol).sum().item())
    return U[:, :r]


def principal_angles(E: Tensor, V_k: Tensor) -> Tensor:
    """Compute principal angles between the column spaces of E and V_k.

    Uses the SVD of the cross-Gram matrix between orthonormal bases of the
    two subspaces (both embedded in Rⁿ).

    Args:
        E: Float tensor of shape ``(n, d)``.
        V_k: Float tensor of shape ``(n, k)``.

    Returns:
        1-D tensor of principal angles **in degrees**, sorted ascending.
        Length equals ``min(rank(E), rank(V_k))``.  Returns an empty tensor
        if either subspace is trivial.
    """
    Q_E = _column_space_basis(E)
    Q_V = _column_space_basis(V_k)

    if Q_E.shape[1] == 0 or Q_V.shape[1] == 0:
        return torch.tensor([])

    # Singular values of the cross-Gram are cosines of principal angles
    M = Q_E.T @ Q_V
    sigma = torch.linalg.svdvals(M).clamp(-1.0, 1.0)
    angles_deg = torch.acos(sigma) * (180.0 / math.pi)
    return angles_deg.sort().values


def subspace_overlap(E: Tensor, V_k: Tensor) -> float:
    """Scalar overlap between the column spaces of E and V_k.

    Defined as the sum of squared cosines of the principal angles:

        overlap = ∑ᵢ cos²(θᵢ)

    Range: ``[0, min(rank(E), rank(V_k))]``.  Full overlap equals
    ``min(rank(E), rank(V_k))``.

    Args:
        E: Float tensor of shape ``(n, d)``.
        V_k: Float tensor of shape ``(n, k)``.

    Returns:
        Overlap scalar as a Python float.
    """
    Q_E = _column_space_basis(E)
    Q_V = _column_space_basis(V_k)

    if Q_E.shape[1] == 0 or Q_V.shape[1] == 0:
        return 0.0

    M = Q_E.T @ Q_V
    sigma = torch.linalg.svdvals(M)
    return (sigma ** 2).sum().item()
