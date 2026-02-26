"""Spectral alignment metrics.

Measures how well an embedding or residual matrix aligns with the
low-frequency eigenspace of a graph Laplacian.

All functions operate on plain tensors with no model dependencies.
"""

from __future__ import annotations

import torch
from torch import Tensor


def projection_energy(E: Tensor, V_k: Tensor) -> float:
    """Fraction of E's total energy captured by projection onto ``V_k``.

    For each column of E (a vector in Rⁿ), compute its projection onto the
    column space of ``V_k`` and measure the retained Frobenius energy:

        energy = ``‖V_k Vₖᵀ E‖_F² / ‖E‖_F²``

    Args:
        E: Float tensor of shape ``(n, d)``.
        V_k: Orthonormal Laplacian eigenvectors of shape ``(n, k)``.

    Returns:
        Energy fraction in ``[0, 1]``.  Returns ``0.0`` for the zero matrix.
    """
    E_proj = V_k @ (V_k.T @ E)
    proj_energy = (E_proj ** 2).sum().item()
    total_energy = (E ** 2).sum().item()
    if total_energy == 0.0:
        return 0.0
    return proj_energy / total_energy


def laplacian_eigenspace_gap(E: Tensor, V_k: Tensor) -> float:
    """Energy fraction of E that lies *outside* the Laplacian k-eigenspace.

        gap = 1 − projection_energy(E, V_k)

    Lower gap means better alignment with the graph's low-frequency structure.

    Args:
        E: Float tensor of shape ``(n, d)``.
        V_k: Orthonormal Laplacian eigenvectors of shape ``(n, k)``.

    Returns:
        Gap value in ``[0, 1]``.
    """
    return 1.0 - projection_energy(E, V_k)


def gap_vs_k(E: Tensor, V: Tensor, k_list: list[int]) -> dict[int, float]:
    """Compute the eigenspace gap for each ``k`` in ``k_list``.

    Args:
        E: Float tensor of shape ``(n, d)``.
        V: Full eigenvector matrix of shape ``(n, n)``, columns sorted by
           eigenvalue ascending (as returned by ``torch.linalg.eigh``).
        k_list: Values of k to sweep over.

    Returns:
        Dict mapping ``k -> gap``.
    """
    return {k: laplacian_eigenspace_gap(E, V[:, :k]) for k in k_list}
