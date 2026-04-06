from __future__ import annotations

import copy
import random

import numpy as np
import torch

from model import MarioCNNPolicy


class PopulationAgent:
    def __init__(
        self,
        input_channels: int,
        n_actions: int,
        device: str,
    ) -> None:
        self.device = torch.device(device)
        self.input_channels = int(input_channels)
        self.n_actions = int(n_actions)
        self.model = MarioCNNPolicy(input_channels=input_channels, n_actions=n_actions).to(self.device)
        self.model.eval()

    def clone(self) -> "PopulationAgent":
        cloned = PopulationAgent(
            input_channels=self.input_channels,
            n_actions=self.n_actions,
            device=str(self.device),
        )
        cloned.model.load_state_dict(copy.deepcopy(self.model.state_dict()))
        return cloned

    @torch.no_grad()
    def act(self, state: np.ndarray) -> int:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.model(state_tensor)
        action_idx = int(torch.argmax(logits, dim=1).item())
        return action_idx

    def mutate(self, mutation_rate: float, mutation_std: float) -> None:
        with torch.no_grad():
            for param in self.model.parameters():
                mask = torch.rand_like(param) < mutation_rate
                noise = torch.randn_like(param) * mutation_std
                param.add_(mask * noise)

    @staticmethod
    def crossover(parent_a: "PopulationAgent", parent_b: "PopulationAgent") -> "PopulationAgent":
        child = parent_a.clone()
        with torch.no_grad():
            for child_param, a_param, b_param in zip(
                child.model.parameters(),
                parent_a.model.parameters(),
                parent_b.model.parameters(),
            ):
                selector = torch.randint(0, 2, size=child_param.shape, device=child_param.device)
                child_param.copy_(torch.where(selector == 1, a_param, b_param))
        return child

    def to_checkpoint(self) -> dict:
        return {"model_state_dict": self.model.state_dict()}

    def load_checkpoint(self, ckpt: dict) -> None:
        self.model.load_state_dict(ckpt["model_state_dict"])


def sample_parents(elites: list[PopulationAgent]) -> tuple[PopulationAgent, PopulationAgent]:
    p1 = random.choice(elites)
    p2 = random.choice(elites)
    return p1, p2