"""Siamese-style pose similarity model with PyTorch (and cosine fallback)."""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class PoseSimilarityNet(nn.Module):
        """Siamese-style shared encoder for comparing two pose feature vectors."""

        def __init__(self, input_dim: int = 28, embedding_dim: int = 16):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, embedding_dim),
            )

        def forward_one(self, x: torch.Tensor) -> torch.Tensor:
            emb = self.encoder(x)
            return nn.functional.normalize(emb, p=2, dim=-1)

        def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
            e1 = self.forward_one(x1)
            e2 = self.forward_one(x2)
            return torch.sum(e1 * e2, dim=-1)


def compute_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute cosine similarity between two pose feature vectors."""
    n1 = float(np.linalg.norm(vec1))
    n2 = float(np.linalg.norm(vec2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return float(np.clip(np.dot(vec1, vec2) / (n1 * n2), 0.0, 1.0))
