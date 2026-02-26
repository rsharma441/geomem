"""Embedding-level geometry diagnostics."""

from __future__ import annotations

import torch

from geomem.data.graphs import (
    PathStarGraph,
    compute_laplacian_eigenvectors,
    compute_laplacian_matrix,
)
from geomem.geometry import alignment as alignment_mod
from geomem.geometry import rank as rank_mod
from geomem.geometry import spectral as spectral_mod
from geomem.models.base import BaseModel


def run_embedding_diagnostics(
    model: BaseModel,
    graph: PathStarGraph,
    k: int,
) -> dict:
    """Run geometric diagnostics on the model's token embedding matrix.

    Extracts the ``n_nodes`` node embedding rows and measures their alignment
    with the first ``k`` Laplacian eigenvectors.

    Args:
        model: A trained :class:`~geomem.models.base.BaseModel`.
        graph: The :class:`~geomem.data.graphs.PathStarGraph` the model was
               trained on.
        k: Number of Laplacian eigenvectors to use as the reference subspace.

    Returns:
        Dict with keys:
            ``stable_rank``, ``spectral_gap_ratio``, ``eigenspace_gap``,
            ``projection_energy``, ``principal_angles_min``,
            ``principal_angles_mean``, ``subspace_overlap``,
            ``gram_spectrum_top5``.
    """
    model.eval()
    n_nodes = len(graph.nodes)

    L = compute_laplacian_matrix(graph)
    V_k = compute_laplacian_eigenvectors(L, k)

    with torch.no_grad():
        E = model.get_embedding_matrix()
        E_nodes = E[:n_nodes].detach()

    sr = rank_mod.stable_rank(E_nodes)
    gap_ratio = rank_mod.spectral_gap_ratio(E_nodes)
    eigenspace_gap = spectral_mod.laplacian_eigenspace_gap(E_nodes, V_k)
    proj_energy = spectral_mod.projection_energy(E_nodes, V_k)
    angles = alignment_mod.principal_angles(E_nodes, V_k)
    overlap = alignment_mod.subspace_overlap(E_nodes, V_k)
    spectrum = rank_mod.gram_spectrum(E_nodes)

    return {
        "stable_rank": sr,
        "spectral_gap_ratio": gap_ratio,
        "eigenspace_gap": eigenspace_gap,
        "projection_energy": proj_energy,
        "principal_angles_min": angles[0].item() if len(angles) > 0 else None,
        "principal_angles_mean": angles.mean().item() if len(angles) > 0 else None,
        "subspace_overlap": overlap,
        "gram_spectrum_top5": spectrum[:5].tolist(),
    }
