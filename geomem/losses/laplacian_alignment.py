"""Laplacian alignment auxiliary loss."""

from __future__ import annotations

import torch
import torch.nn as nn

from geomem.data.graphs import (
    PathStarGraph,
    compute_laplacian_eigenvectors,
    compute_laplacian_matrix,
)
from geomem.models.base import BaseModel


class LaplacianAlignmentLoss(nn.Module):
    """Penalise embedding energy outside the Laplacian k-eigenspace.

    Loss = 1 − ``‖Vₖ Vₖᵀ E‖_F² / (‖E‖_F² + ε)``

    Minimising this loss encourages the node embedding matrix to align with
    the low-frequency eigenvectors of the graph Laplacian, i.e. to represent
    nodes that are graph-close with similar embeddings.

    The eigenvectors ``Vₖ`` are pre-computed and stored as a non-trainable
    buffer.

    Args:
        graph: Training graph used to compute the Laplacian.
        k: Number of eigenvectors defining the target subspace.
        weight: Scalar multiplier applied to the loss term.
    """

    def __init__(
        self,
        graph: PathStarGraph,
        k: int,
        weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.k = k
        self.weight = weight
        self.n_nodes = len(graph.nodes)

        L = compute_laplacian_matrix(graph)
        V_k = compute_laplacian_eigenvectors(L, k)
        self.register_buffer("V_k", V_k)

    def forward(self, model: BaseModel, graph_context=None) -> torch.Tensor:
        """Compute the alignment loss.

        Gradients flow through the model's embedding weights.

        Args:
            model: The model being trained.  Must implement
                   :meth:`~geomem.models.base.BaseModel.get_embedding_matrix`.
            graph_context: Unused (present for interface consistency).

        Returns:
            Scalar loss tensor.
        """
        E = model.get_embedding_matrix()
        E_nodes = E[: self.n_nodes]  # (n_nodes, d_model)

        E_proj = self.V_k @ (self.V_k.T @ E_nodes)
        proj_energy = (E_proj ** 2).sum()
        total_energy = (E_nodes ** 2).sum()

        gap = 1.0 - proj_energy / (total_energy + 1e-8)
        return self.weight * gap
