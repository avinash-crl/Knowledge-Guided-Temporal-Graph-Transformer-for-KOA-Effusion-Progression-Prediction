"""Trainable temporal graph Transformer scaffold.

The application uses predictor.py until a reviewed checkpoint is trained.
This module defines the intended neural architecture for OAI-scale training.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - guidance for minimal environments
    raise ImportError("Install requirements.txt to use the trainable model.") from exc


class TemporalGraphTransformer(nn.Module):
    """Fuse image, temporal clinical nodes, and a fixed clinical graph."""

    def __init__(
        self,
        clinical_features: int = 7,
        hidden_size: int = 128,
        classes: int = 3,
        transformer_layers: int = 2,
    ) -> None:
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, hidden_size),
        )
        self.clinical_projection = nn.Linear(clinical_features, hidden_size)
        self.graph_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, transformer_layers)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, classes),
        )

    def forward(
        self,
        images: "torch.Tensor",
        clinical_sequence: "torch.Tensor",
        knowledge_adjacency: "torch.Tensor",
        padding_mask: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        """
        Args:
            images: [batch, 1, height, width]
            clinical_sequence: [batch, visits, clinical_features]
            knowledge_adjacency: [clinical_features, clinical_features]
            padding_mask: [batch, visits], True for padded visits
        """
        image_embedding = self.image_encoder(images)
        normalized_graph = knowledge_adjacency / knowledge_adjacency.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0)
        graph_sequence = torch.matmul(clinical_sequence, normalized_graph)
        clinical_embedding = self.clinical_projection(graph_sequence)
        clinical_embedding = clinical_embedding + self.graph_projection(clinical_embedding)
        temporal = self.temporal_encoder(
            clinical_embedding, src_key_padding_mask=padding_mask
        )

        if padding_mask is None:
            temporal_summary = temporal.mean(dim=1)
        else:
            valid = (~padding_mask).unsqueeze(-1)
            temporal_summary = (temporal * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        return self.classifier(torch.cat([image_embedding, temporal_summary], dim=-1))
