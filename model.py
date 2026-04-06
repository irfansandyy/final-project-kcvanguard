from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def _orthogonal_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.apply(lambda m: _orthogonal_init(m, gain=nn.init.calculate_gain("relu")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(x)
        h = F.relu(self.conv1(h))
        h = self.conv2(h)
        return x + h


class ImpalaBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.res1 = ResidualBlock(out_channels)
        self.res2 = ResidualBlock(out_channels)
        self.apply(lambda m: _orthogonal_init(m, gain=nn.init.calculate_gain("relu")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.res1(x)
        x = self.res2(x)
        return x


class MarioEncoder(nn.Module):
    def __init__(self, input_channels: int = 4, output_dim: int = 512) -> None:
        super().__init__()
        self.block1 = ImpalaBlock(input_channels, 16)
        self.block2 = ImpalaBlock(16, 32)
        self.block3 = ImpalaBlock(32, 32)
        self.fc = nn.Linear(32 * 11 * 11, output_dim)
        _orthogonal_init(self.fc, gain=nn.init.calculate_gain("relu"))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.block1(obs)
        x = self.block2(x)
        x = self.block3(x)
        x = F.relu(x)
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc(x))
        return x


@dataclass
class RecurrentState:
    hx: torch.Tensor
    cx: torch.Tensor


class MarioActorCritic(nn.Module):
    def __init__(
        self,
        n_actions: int,
        input_channels: int = 4,
        aux_dim: int = 0,
        use_lstm: bool = True,
        lstm_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = MarioEncoder(input_channels=input_channels, output_dim=512)
        self.aux_dim = int(aux_dim)
        self.use_lstm = bool(use_lstm)

        trunk_in = 512 + self.aux_dim
        if self.use_lstm:
            self.rnn = nn.LSTM(trunk_in, lstm_hidden, num_layers=1)
            trunk_out = lstm_hidden
            for name, param in self.rnn.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param)
                else:
                    nn.init.zeros_(param)
        else:
            self.rnn = None
            trunk_out = trunk_in

        self.policy_head = nn.Linear(trunk_out, n_actions)
        self.value_ext_head = nn.Linear(trunk_out, 1)
        self.value_int_head = nn.Linear(trunk_out, 1)

        _orthogonal_init(self.policy_head, gain=0.01)
        _orthogonal_init(self.value_ext_head, gain=1.0)
        _orthogonal_init(self.value_int_head, gain=1.0)

    def initial_state(self, batch_size: int, device: torch.device) -> RecurrentState:
        if not self.use_lstm or self.rnn is None:
            empty = torch.empty(0, device=device)
            return RecurrentState(hx=empty, cx=empty)
        hidden = self.rnn.hidden_size
        hx = torch.zeros(1, batch_size, hidden, device=device)
        cx = torch.zeros(1, batch_size, hidden, device=device)
        return RecurrentState(hx=hx, cx=cx)

    def encode(self, obs: torch.Tensor, aux: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.encoder(obs)
        if self.aux_dim > 0:
            if aux is None:
                raise ValueError("aux input is required when aux_dim > 0")
            z = torch.cat([z, aux], dim=-1)
        return z

    def _apply_rnn(
        self,
        z: torch.Tensor,
        state: Optional[RecurrentState],
        mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, RecurrentState]:
        if not self.use_lstm or self.rnn is None:
            if state is None:
                state = RecurrentState(
                    hx=torch.empty(0, device=z.device),
                    cx=torch.empty(0, device=z.device),
                )
            return z, state

        if state is None or state.hx.numel() == 0 or state.cx.numel() == 0:
            state = self.initial_state(batch_size=z.size(0), device=z.device)

        if mask is not None:
            m = mask.view(1, -1, 1)
            state = RecurrentState(hx=state.hx * m, cx=state.cx * m)

        z_out, (hx, cx) = self.rnn(z.unsqueeze(0), (state.hx, state.cx))
        return z_out.squeeze(0), RecurrentState(hx=hx, cx=cx)

    def forward_step(
        self,
        obs: torch.Tensor,
        aux: Optional[torch.Tensor] = None,
        state: Optional[RecurrentState] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, RecurrentState]:
        z = self.encode(obs, aux)
        z, next_state = self._apply_rnn(z, state, mask)
        logits = self.policy_head(z)
        value_ext = self.value_ext_head(z).squeeze(-1)
        value_int = self.value_int_head(z).squeeze(-1)
        return logits, value_ext, value_int, next_state


class RNDModel(nn.Module):
    def __init__(self, in_dim: int = 512, rnd_dim: int = 256) -> None:
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(in_dim, rnd_dim),
            nn.ReLU(inplace=True),
            nn.Linear(rnd_dim, rnd_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, rnd_dim),
            nn.ReLU(inplace=True),
            nn.Linear(rnd_dim, rnd_dim),
            nn.ReLU(inplace=True),
            nn.Linear(rnd_dim, rnd_dim),
        )

        self.target.apply(lambda m: _orthogonal_init(m, gain=1.0))
        self.predictor.apply(lambda m: _orthogonal_init(m, gain=1.0))

        for param in self.target.parameters():
            param.requires_grad = False

    def forward(self, encoded_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred = self.predictor(encoded_obs)
        with torch.no_grad():
            target = self.target(encoded_obs)
        return pred, target


class MarioCNNPolicy(nn.Module):
    """Compatibility wrapper for inference/dashboard code paths."""

    def __init__(self, input_channels: int, n_actions: int) -> None:
        super().__init__()
        self.policy = MarioActorCritic(
            n_actions=n_actions,
            input_channels=input_channels,
            aux_dim=0,
            use_lstm=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self.policy.forward_step(obs=x, aux=None, state=None, mask=None)
        return logits
