"""Rank-based geometry metrics.

All functions operate on plain tensors with no model dependencies.
"""

from __future__ import annotations

import torch
from torch import Tensor


def stable_rank(E: Tensor) -> float:
    """Compute the stable rank of a matrix.

    Stable rank = ``||E||_F² / ||E||_2²`` where ``||·||_2`` is the spectral
    norm (largest singular value).  This is a continuous relaxation of matrix
    rank in the range ``[1, min(rows, cols)]``.

    Args:
        E: Float tensor of shape ``(n, d)``.

    Returns:
        Stable rank as a Python float.  Returns ``0.0`` for the zero matrix.
    """
    frob_sq = (E ** 2).sum().item()
    sigma_max = torch.linalg.matrix_norm(E, ord=2).item()
    if sigma_max == 0.0:
        return 0.0
    return frob_sq / (sigma_max ** 2)


def gram_matrix(E: Tensor) -> Tensor:
    """Compute the Gram matrix ``G = E @ Eᵀ``.

    Args:
        E: Float tensor of shape ``(n, d)``.

    Returns:
        Gram matrix of shape ``(n, n)``.
    """
    return E @ E.T


def gram_spectrum(E: Tensor) -> Tensor:
    """Compute the eigenvalue spectrum of the Gram matrix in descending order.

    Args:
        E: Float tensor of shape ``(n, d)``.

    Returns:
        1-D tensor of non-negative eigenvalues, largest first.
    """
    G = gram_matrix(E)
    eigenvalues = torch.linalg.eigvalsh(G)
    return eigenvalues.flip(0)


def spectral_gap_ratio(E: Tensor) -> float:
    """Compute ``λ₁ / λ₂`` of the Gram spectrum.

    A large ratio indicates dominant low-rank structure.

    Args:
        E: Float tensor of shape ``(n, d)``.

    Returns:
        Ratio as a Python float.  Returns ``inf`` if ``λ₂ == 0``.
    """
    spectrum = gram_spectrum(E)
    if len(spectrum) < 2 or spectrum[1].item() == 0.0:
        return float("inf")
    return (spectrum[0] / spectrum[1]).item()
