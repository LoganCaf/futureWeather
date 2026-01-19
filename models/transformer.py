"""
Core Transformer model components for the WeatherGamble project.

This module defines a lightweight PyTorch-based Transformer encoder that can be
used for prediction-market style sequence modeling. The implementation focuses
on clarity and includes inline comments to highlight the role of each part.
"""

from typing import Optional

import torch
from torch import Tensor, nn


class PredictionTransformer(nn.Module):
    """Simple Transformer encoder tailored for structured, tabular time series."""

    def __init__(
        self,
        input_dim: int,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: Optional[int] = None,
        dropout: float = 0.4,
        max_seq_len: int = 512,
    ) -> None:
        """
        Args:
            input_dim: Number of features in each timestep of the sequence.
            model_dim: Dimension of the token embeddings / hidden states.
            num_heads: Number of attention heads in each encoder layer.
            num_layers: Number of stacked encoder blocks.
            ff_dim: Hidden size of the feed-forward network; defaults to 4 * model_dim.
            dropout: Dropout rate applied throughout the encoder.
        """
        super().__init__()
        ff_dim = ff_dim or model_dim * 4
        self.model_dim = model_dim
        self.max_seq_len = max_seq_len

        # Project raw features from the environment onto the model dimension. This
        # can be swapped with a learned embedding for categorical features.
        self.input_projection = nn.Linear(input_dim, model_dim)

        # Positional encoding ensures the model can reason about order in the
        # sequence. We use a learnable embedding for simplicity.
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_len, model_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,  # Work with (batch, seq_len, dim) tensors.
        )
        # Stack multiple encoder layers to deepen the model.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            inputs: Tensor of shape (batch, seq_len, input_dim).
            mask: Optional attention mask with True values marking positions to ignore.

        Returns:
            Tensor of shape (batch, model_dim) representing the pooled embedding.
        """
        _, seq_len, _ = inputs.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured max_seq_len={self.max_seq_len}."
            )

        x = self.input_projection(inputs)
        x = self.dropout(x)

        # Add positional information (we slice to the current sequence length).
        pos = self.positional_encoding[:, :seq_len, :]
        x = x + pos

        # The attention mask expects False for valid tokens when using batch_first.
        encoded = self.encoder(x, src_key_padding_mask=mask)

        # Pool the encoded sequence (use mean pooling as a simple baseline).
        pooled = encoded.mean(dim=1)
        return pooled


__all__ = ["PredictionTransformer"]
