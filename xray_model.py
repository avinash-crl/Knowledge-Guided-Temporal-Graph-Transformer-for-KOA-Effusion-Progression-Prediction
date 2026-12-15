"""Small dependency-free multi-task CNN for OAI knee radiographs."""

from __future__ import annotations

import torch
from torch import nn


class XrayMultiTaskCNN(nn.Module):
    """Predict radiographic and clinically supervised outcomes from one X-ray."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            self._block(1, 16),
            self._block(16, 32),
            self._block(32, 64),
            self._block(64, 96),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
        )
        self.shared = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Dropout(0.20))
        self.kl_head = nn.Linear(64, 5)
        self.future_effusion_head = nn.Linear(64, 1)
        self.current_effusion_head = nn.Linear(64, 1)
        self.pain_head = nn.Linear(64, 1)
        self.pain_change_head = nn.Linear(64, 1)

    @staticmethod
    def _block(input_channels: int, output_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.shared(self.encoder(image))
        return {
            "kl_logits": self.kl_head(features),
            "future_effusion_logit": self.future_effusion_head(features).squeeze(1),
            "current_effusion_logit": self.current_effusion_head(features).squeeze(1),
            "pain": self.pain_head(features).squeeze(1),
            "pain_change": self.pain_change_head(features).squeeze(1),
        }
