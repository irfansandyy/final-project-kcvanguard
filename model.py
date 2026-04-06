from __future__ import annotations

import torch
from torch import nn


class MarioCNNPolicy(nn.Module):
    def __init__(self, input_channels: int, n_actions: int) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((5, 5))

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 384),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Linear(384, n_actions),
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_uniform_(module.weight, a=0.1, nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.head(x)