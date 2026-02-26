"""Layer-wise residual stream geometry diagnostics."""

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


def run_layerwise_residual_diagnostics(
    model: BaseModel,
    graph: PathStarGraph,
    k: int,
) -> dict[int, dict]:
    """Run layer-wise geometry diagnostics on the model's residual stream.

    Feeds each graph node as a single-token input to extract its representation
    at every layer, yielding a matrix ``H`` of shape ``(n_nodes, d_model)``
    per layer.  This matrix is then analysed against the Laplacian eigenspace
    in the same way as the embedding matrix.

    A forward pass is run internally; no external ``input_ids`` argument is
    needed.

    Args:
        model: A trained :class:`~geomem.models.base.BaseModel`.
        graph: The :class:`~geomem.data.graphs.PathStarGraph` the model was
               trained on.
        k: Number of Laplacian eigenvectors to use.

    Returns:
        Dict mapping ``layer_idx -> metric dict``.  Layer 0 is the post-
        embedding residual; higher indices are post-block outputs.
        Each metric dict has the same keys as
        :func:`~geomem.diagnostics.embedding.run_embedding_diagnostics` minus
        ``gram_spectrum_top5`` and ``spectral_gap_ratio``.
    """
    model.eval()

    n_nodes = len(graph.nodes)
    node_ids = torch.arange(n_nodes, dtype=torch.long).unsqueeze(1)  # (n, 1)

    L = compute_laplacian_matrix(graph)
    V_k = compute_laplacian_eigenvectors(L, k)

    with torch.no_grad():
        model(node_ids)

    results: dict[int, dict] = {}
    layer_idx = 0

    while True:
        try:
            H = model.get_residual_stream(layer_idx)  # (n_nodes, 1, d_model)
        except (IndexError, RuntimeError):
            break

        H_nodes = H[:, 0, :]  # (n_nodes, d_model)

        sr = rank_mod.stable_rank(H_nodes)
        eigenspace_gap = spectral_mod.laplacian_eigenspace_gap(H_nodes, V_k)
        proj_energy = spectral_mod.projection_energy(H_nodes, V_k)
        angles = alignment_mod.principal_angles(H_nodes, V_k)

        results[layer_idx] = {
            "stable_rank": sr,
            "eigenspace_gap": eigenspace_gap,
            "projection_energy": proj_energy,
            "principal_angles_min": angles[0].item() if len(angles) > 0 else None,
            "principal_angles_mean": angles.mean().item() if len(angles) > 0 else None,
        }

        layer_idx += 1

    return results
