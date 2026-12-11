"""Attentive probe for aggregating 3-D spatial features into a classification token.

An *attentive probe* goes beyond a simple global average pool: it learns to
**selectively attend** to the most discriminative spatial locations in the
feature map before projecting to class scores.  This is especially important for
multi-label abdominal CT classification, where different diseases are localised
in different anatomical regions.

Architecture (single call to :meth:`AttentiveProbe.forward`)::

    Input: backbone feature map (B, C_in, D, H, W)
        │
        ▼
    Spatial flatten → token sequence (B, N, C_in)   N = D * H * W
        │
        ▼  linear projection to hidden_dim
    Token embedding (B, N, hidden_dim)
        │
        ▼  prepend learnable [CLS] token
    (B, N+1, hidden_dim)
        │
        ▼  num_attn_layers × (LayerNorm + MHA + residual + LayerNorm + FFN + residual)
    Transformer encoding (B, N+1, hidden_dim)
        │  extract [CLS] token
        ▼
    (B, hidden_dim)
        │
        ▼  LayerNorm + dropout + Linear
    logits (B, num_classes)

Notes
-----
* The transformer blocks here are **standard** ViT-style blocks (full-sequence
  self-attention), not Swin window attention, so the probe is model-agnostic.
* The input projection allows the probe to accept features of any channel
  dimension (96 / 192 / 384 / 768 / 1536 from the VoCo-L stages).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentiveProbeBlock(nn.Module):
    """Single transformer block: LayerNorm → MHA → residual + LayerNorm → FFN → residual."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        ffn_dim = int(hidden_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(ffn_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Multi-head self-attention with pre-norm
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        # Feed-forward with pre-norm
        x = x + self.ffn(self.norm2(x))
        return x


class AttentiveProbe(nn.Module):
    """Multi-task attentive probe for 3-D backbone feature aggregation.

    Parameters
    ----------
    in_channels:
        Number of channels in the backbone's output feature map.
    num_classes:
        Number of output classification heads (e.g. 15 for the challenge).
    hidden_dim:
        Internal transformer dimension.  If ``None``, uses ``in_channels``.
    num_attn_layers:
        Number of transformer blocks.  One or two layers are usually sufficient
        for a probe (deeper probes start to resemble full fine-tuning).
    num_heads:
        Number of attention heads in each transformer block.
    mlp_ratio:
        Expansion ratio of the feed-forward network inside each block.
    attn_dropout:
        Dropout inside multi-head attention.
    ffn_dropout:
        Dropout inside the feed-forward network.
    head_dropout:
        Dropout applied to the [CLS] token just before the final linear
        classification head.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_dim: int | None = None,
        num_attn_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        hidden_dim = hidden_dim if hidden_dim is not None else in_channels

        # Project backbone features to probe hidden dimension
        self.input_proj = nn.Linear(in_channels, hidden_dim) if in_channels != hidden_dim else nn.Identity()

        # Learnable [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                AttentiveProbeBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_dropout=attn_dropout,
                    ffn_dropout=ffn_dropout,
                )
                for _ in range(num_attn_layers)
            ]
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.head_dropout = nn.Dropout(head_dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialise the classifier head with small weights."""
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """Aggregate spatial features and produce per-class logits.

        Parameters
        ----------
        feature_map:
            Backbone feature map ``(B, C_in, D, H, W)`` or ``(B, C_in, N)``
            for an already-flattened sequence.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, num_classes)``.
        """
        B = feature_map.shape[0]

        # Flatten spatial dimensions: (B, C, D, H, W) → (B, N, C)
        if feature_map.ndim == 5:
            feature_map = feature_map.flatten(2).transpose(1, 2)  # (B, N, C)
        elif feature_map.ndim == 4:
            feature_map = feature_map.flatten(2).transpose(1, 2)

        # Project to hidden_dim
        tokens = self.input_proj(feature_map)  # (B, N, hidden_dim)

        # Prepend [CLS] token
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, hidden_dim)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, N+1, hidden_dim)

        # Transformer encoding
        for block in self.blocks:
            tokens = block(tokens)

        # Extract [CLS] token, normalise, and classify
        cls_out = self.norm(tokens[:, 0])  # (B, hidden_dim)
        logits = self.classifier(self.head_dropout(cls_out))  # (B, num_classes)
        return logits
