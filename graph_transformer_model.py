"""Graph Transformer fallback model for clinically supervised knee X-rays."""

from __future__ import annotations

import torch
from torch import nn


class SpatialGraphMessagePassing(nn.Module):
    """Learn messages between neighboring anatomical image-region nodes."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.neighbor_messages = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.mix = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        self.activation = nn.GELU()

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        messages = self.mix(self.neighbor_messages(nodes))
        return self.activation(self.norm(nodes + messages))


class XrayGraphTransformer(nn.Module):
    """CNN regions → graph messages → Transformer attention → clinical heads."""

    def __init__(self, width: int = 48) -> None:
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        )
        self.graph_layers = nn.Sequential(
            SpatialGraphMessagePassing(width),
            SpatialGraphMessagePassing(width),
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position_embedding = nn.Parameter(torch.zeros(1, 17, width))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=width * 2,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=1, enable_nested_tensor=False
        )
        self.shared = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Dropout(0.2))
        self.kl_head = nn.Linear(64, 5)
        self.future_effusion_head = nn.Linear(64, 1)
        self.current_effusion_head = nn.Linear(64, 1)
        self.pain_head = nn.Linear(64, 1)
        self.pain_change_head = nn.Linear(64, 1)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        regions = self.graph_layers(self.image_encoder(image))
        tokens = regions.flatten(2).transpose(1, 2)
        cls = self.class_token.expand(image.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1) + self.position_embedding
        features = self.shared(self.transformer(tokens)[:, 0])
        return {
            "kl_logits": self.kl_head(features),
            "future_effusion_logit": self.future_effusion_head(features).squeeze(1),
            "current_effusion_logit": self.current_effusion_head(features).squeeze(1),
            "pain": self.pain_head(features).squeeze(1),
            "pain_change": self.pain_change_head(features).squeeze(1),
        }
