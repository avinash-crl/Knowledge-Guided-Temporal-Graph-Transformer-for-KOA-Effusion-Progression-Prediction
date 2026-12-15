"""Pretrained 224px X-ray encoder with graph mixing and Transformer heads."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


IMAGE_SIZE = 224


def prepare_xray_image(
    source: str | Path | BinaryIO | bytes,
    *,
    augment: bool = False,
    seed: int | None = None,
) -> torch.Tensor:
    """Create a standardized 3-channel 224px knee crop."""
    if isinstance(source, bytes):
        source = BytesIO(source)
    image = Image.open(source).convert("L")
    width, height = image.size
    # Remove common radiograph borders while retaining the complete joint.
    margin_x, margin_y = int(width * 0.035), int(height * 0.035)
    if width - 2 * margin_x > 32 and height - 2 * margin_y > 32:
        image = image.crop((margin_x, margin_y, width - margin_x, height - margin_y))
    image = ImageOps.autocontrast(image, cutoff=0.5)

    if augment:
        rng = np.random.default_rng(seed)
        image = image.rotate(float(rng.uniform(-5.0, 5.0)), resample=Image.Resampling.BILINEAR, fillcolor=0)
        image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.88, 1.12)))
        image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.92, 1.08)))
        if rng.random() < 0.5:
            image = ImageOps.mirror(image)

    image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std


class TokenGraphMixer(nn.Module):
    """Mix each 2x2 anatomical token with its immediate grid neighbours."""

    def __init__(self, width: int) -> None:
        super().__init__()
        adjacency = torch.tensor(
            [[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]],
            dtype=torch.float32,
        )
        adjacency = adjacency / adjacency.sum(1, keepdim=True)
        self.register_buffer("adjacency", adjacency)
        self.message = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        neighbours = torch.einsum("ij,bjd->bid", self.adjacency, tokens)
        return tokens + self.message(neighbours)


class ImprovedXrayGraphTransformer(nn.Module):
    """Frozen pretrained ResNet tokens plus a trainable graph-Transformer head."""

    def __init__(self, *, pretrained: bool = False, width: int = 128) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.token_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.token_projection = nn.Linear(512, width)
        self.graph = TokenGraphMixer(width)
        self.class_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position_embedding = nn.Parameter(torch.zeros(1, 5, width))
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=width * 3,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.shared = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Dropout(0.3))
        self.kl_head = nn.Linear(128, 5)
        self.future_effusion_head = nn.Linear(128, 1)
        self.current_effusion_head = nn.Linear(128, 1)
        self.pain_head = nn.Linear(128, 1)
        self.pain_change_head = nn.Linear(128, 1)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.token_pool(self.backbone(image)).flatten(2).transpose(1, 2)

    def forward_tokens(self, encoded_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.graph(self.token_projection(encoded_tokens))
        cls = self.class_token.expand(tokens.shape[0], -1, -1)
        sequence = torch.cat((cls, tokens), dim=1) + self.position_embedding
        features = self.shared(self.transformer(sequence)[:, 0])
        return {
            "kl_logits": self.kl_head(features),
            "future_effusion_logit": self.future_effusion_head(features).squeeze(1),
            "current_effusion_logit": self.current_effusion_head(features).squeeze(1),
            "pain": self.pain_head(features).squeeze(1),
            "pain_change": self.pain_change_head(features).squeeze(1),
        }

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.forward_tokens(self.encode(image))

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()
