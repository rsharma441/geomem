"""Low-rank regularisation auxiliary loss."""

from __future__ import annotations

import torch
import torch.nn as nn

from geomem.models.base import BaseModel


class LowRankPenalty(nn.Module):
    """Penalise a high spectral-norm-to-Frobenius-norm ratio in the embedding.

    Loss = ``‖E‖_2 / (‖E‖_F + ε)``

    The spectral norm is the largest singular value; the Frobenius norm
    captures total energy.  A large ratio indicates that most of the embedding
    energy is concentrated in one direction (i.e. already low-rank).
    Minimising this pushes energy to spread across more directions, which can
    serve as a *soft low-rank* regulariser when combined with other objectives.

    Note: in some experimental settings you may instead want to *minimise*
    stable rank (force low rank).  In that case flip the sign or use the
    negative of this loss.

    Args:
        weight: Scalar multiplier applied to the loss term.
    """

    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, model: BaseModel, graph_context=None) -> torch.Tensor:
        """Compute the low-rank penalty.

        Gradients flow through the model's embedding weights.

        Args:
            model: The model being trained.
            graph_context: Unused (present for interface consistency).

        Returns:
            Scalar loss tensor.
        """
        E = model.get_embedding_matrix()
        frob = torch.norm(E, p="fro")
        spec = torch.linalg.matrix_norm(E, ord=2)
        return self.weight * spec / (frob + 1e-8)
