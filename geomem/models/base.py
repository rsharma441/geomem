"""Abstract base model interface for geomem."""

from __future__ import annotations

import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """Abstract base class for all geomem models.

    Subclasses must implement :meth:`forward`, :meth:`get_embedding_matrix`,
    and :meth:`get_residual_stream` so that diagnostics work universally
    without inspecting model internals.
    """

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:
        """Run the forward pass.

        Args:
            input_ids: LongTensor of shape ``(batch, seq_len)``.
            labels: Optional LongTensor of the same shape for loss computation.

        Returns:
            Dict containing at least ``'logits'``.  If ``labels`` is provided,
            also contains ``'loss'``.
        """
        raise NotImplementedError

    def get_embedding_matrix(self) -> torch.Tensor:
        """Return the token embedding weight matrix.

        Returns:
            Float tensor of shape ``(vocab_size, d_model)``.
        """
        raise NotImplementedError

    def get_residual_stream(self, layer_idx: int) -> torch.Tensor:
        """Return the cached residual stream at a given layer.

        A forward pass must be run first to populate the cache.

        Args:
            layer_idx: 0 = post-embedding (before any blocks),
                       1..n_layer = post-block output.

        Returns:
            Float tensor of shape ``(batch, seq_len, d_model)``.

        Raises:
            RuntimeError: If no forward pass has been run.
            IndexError: If ``layer_idx`` is out of range.
        """
        raise NotImplementedError
