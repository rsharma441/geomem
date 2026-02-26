"""Decoder-only transformer for geomem experiments.

Design:
  - Pre-LayerNorm (GPT-2 style)
  - Causal self-attention with a causal mask
  - Learned positional embeddings
  - Optional tied input/output embeddings
  - Residual stream cached at every layer during forward pass
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from geomem.models.base import BaseModel
from geomem.training.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_head == 0, (
            f"d_model ({config.d_model}) must be divisible by n_head ({config.n_head})"
        )
        self.n_head = config.n_head
        self.d_head = config.d_model // config.n_head
        self.d_model = config.d_model

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=2)

        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        scale = math.sqrt(self.d_head)
        att = (q @ k.transpose(-2, -1)) / scale

        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        att = att.masked_fill(~causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)

        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class MLP(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, 4 * config.d_model, bias=False)
        self.fc2 = nn.Linear(4 * config.d_model, config.d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: LN → Attn → residual → LN → MLP → residual."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SmallTransformer(BaseModel):
    """Decoder-only transformer with pre-norm and optional tied embeddings.

    Residual streams at every layer are cached during :meth:`forward` and
    accessible via :meth:`get_residual_stream`.

    Args:
        config: Model hyperparameters.
        vocab_size: Size of the token vocabulary.
    """

    def __init__(self, config: ModelConfig, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size

        self.token_embed = nn.Embedding(vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False)

        if config.tied_embeddings:
            self.lm_head.weight = self.token_embed.weight

        # Layer 0 = post-embedding; layers 1..n_layer = post-block
        self._residual_streams: list[torch.Tensor] = []

        self._init_weights()

    def _init_weights(self) -> None:
        """GPT-2 style weight initialisation."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:
        """Run the forward pass and cache residual streams.

        Args:
            input_ids: LongTensor of shape ``(batch, seq_len)``.
            labels: Optional LongTensor for cross-entropy loss (``-100`` ignored).

        Returns:
            Dict with ``'logits'`` and, if ``labels`` provided, ``'loss'``.
        """
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        pos = torch.arange(T, device=input_ids.device)
        x = self.token_embed(input_ids) + self.pos_embed(pos)

        self._residual_streams = [x.detach()]

        for block in self.blocks:
            x = block(x)
            self._residual_streams.append(x.detach())

        x = self.ln_f(x)
        logits = self.lm_head(x)

        result: dict = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
            result["loss"] = loss

        return result

    def get_embedding_matrix(self) -> torch.Tensor:
        """Return the token embedding weight matrix ``(vocab_size, d_model)``."""
        return self.token_embed.weight

    def get_residual_stream(self, layer_idx: int) -> torch.Tensor:
        """Return the cached residual stream at ``layer_idx``.

        Must be called after :meth:`forward`.

        Args:
            layer_idx: 0 = post-embedding, 1..n_layer = post-block.

        Returns:
            Float tensor of shape ``(batch, seq_len, d_model)``.

        Raises:
            RuntimeError: If :meth:`forward` has not been called yet.
            IndexError: If ``layer_idx`` is out of range.
        """
        if not self._residual_streams:
            raise RuntimeError(
                "No residual streams cached. Call forward() before get_residual_stream()."
            )
        if layer_idx >= len(self._residual_streams):
            raise IndexError(
                f"layer_idx {layer_idx} out of range "
                f"(0..{len(self._residual_streams) - 1})"
            )
        return self._residual_streams[layer_idx]
