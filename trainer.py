from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import copy
import multiprocessing as mp
import os
import random
from collections import deque
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm

from config import TrainConfig
from environment import MarioEnv
from model import MarioActorCritic, MarioCNNPolicy, RNDModel, RecurrentState
from utils.gym_noise_control import silence_gym_noise
from utils.logging_utils import MetricsLogger
from utils.plotting import save_training_plots
from utils.reward import RewardShaper

silence_gym_noise()


def _pack_obs_u8(obs: np.ndarray) -> np.ndarray:
    # Pipe IPC is a major hotspot; ship uint8 observations to cut payload size.
    if obs.dtype == np.uint8:
        return obs
    max_val = float(np.max(obs)) if obs.size > 0 else 0.0
    scale = 255.0 if max_val <= 1.5 else 1.0
    obs_u8 = np.clip(obs * scale, 0.0, 255.0).astype(np.uint8)
    return obs_u8


class RunningMeanStd:
    def __init__(self, epsilon: float = 1e-4, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = m2 / total_count

        self.mean = new_mean
        self.var = new_var
        self.count = float(total_count)

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        x_norm = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(x_norm, -clip, clip)


def _worker_process(
    conn: Any,
    env_cfg: Any,
    reward_cfg: Any,
) -> None:
    env = MarioEnv(env_cfg, reward_cfg)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                seed = data
                obs, info = env.reset(seed=seed)
                conn.send((_pack_obs_u8(obs), info))
            elif cmd == "step":
                action = int(data)
                obs, reward, done, info, _ = env.step(action, render=False)
                if done:
                    obs, _ = env.reset(seed=None)
                conn.send((_pack_obs_u8(obs), float(reward), bool(done), info))
            elif cmd == "close":
                env.close()
                conn.close()
                break
            else:
                raise RuntimeError(f"Unknown worker command: {cmd}")
    finally:
        try:
            env.close()
        except Exception:
            pass


class SubprocMarioVecEnv:
    def __init__(
        self,
        env_cfg_template: Any,
        reward_cfg: Any,
        env_ids: list[str],
        start_method: Optional[str] = None,
    ) -> None:
        self.n_envs = len(env_ids)
        self._closed = False

        if start_method is None:
            start_method = "fork" if os.name == "posix" else "spawn"

        ctx = mp.get_context(start_method)
        self.parent_conns: list[Any] = []
        self.processes: list[mp.Process] = []
        self._conn_to_idx: dict[Any, int] = {}

        for env_id in env_ids:
            env_cfg = copy.deepcopy(env_cfg_template)
            env_cfg.env_id = env_id
            env_cfg.render = False

            parent_conn, child_conn = ctx.Pipe()
            process = ctx.Process(
                target=_worker_process,
                args=(child_conn, env_cfg, copy.deepcopy(reward_cfg)),
                daemon=True,
            )
            process.start()
            child_conn.close()
            self._conn_to_idx[parent_conn] = len(self.parent_conns)
            self.parent_conns.append(parent_conn)
            self.processes.append(process)

        self._probe_env = MarioEnv(copy.deepcopy(env_cfg_template), copy.deepcopy(reward_cfg))
        self.n_actions = int(self._probe_env.n_actions)
        self._probe_env.close()

    def reset(self, seeds: Optional[list[int]] = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if seeds is None:
            seeds = [None for _ in range(self.n_envs)]
        for conn, seed in zip(self.parent_conns, seeds):
            conn.send(("reset", seed))
        results: list[Any] = [None] * self.n_envs
        pending = set(self.parent_conns)
        while pending:
            ready = mp.connection.wait(pending)
            for conn in ready:
                results[self._conn_to_idx[conn]] = conn.recv()
                pending.remove(conn)
        obs = np.stack([r[0] for r in results], axis=0)
        infos = [r[1] for r in results]
        return obs, infos

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for conn, action in zip(self.parent_conns, actions):
            conn.send(("step", int(action)))
        results: list[Any] = [None] * self.n_envs
        pending = set(self.parent_conns)
        while pending:
            ready = mp.connection.wait(pending)
            for conn in ready:
                results[self._conn_to_idx[conn]] = conn.recv()
                pending.remove(conn)
        obs = np.stack([r[0] for r in results], axis=0)
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=np.bool_)
        infos = [r[3] for r in results]
        return obs, rewards, dones, infos

    def close(self) -> None:
        if self._closed:
            return
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for process in self.processes:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
        self._closed = True


@dataclass
class RolloutData:
    obs: torch.Tensor
    next_obs: torch.Tensor
    aux: Optional[torch.Tensor]
    next_aux: Optional[torch.Tensor]
    actions: torch.Tensor
    logprobs: torch.Tensor
    rewards_ext: torch.Tensor
    rewards_int: torch.Tensor
    dones: torch.Tensor
    masks: torch.Tensor
    values_ext: torch.Tensor
    values_int: torch.Tensor
    returns_ext: torch.Tensor
    returns_int: torch.Tensor
    advantages: torch.Tensor
    start_state: RecurrentState


class RolloutBuffer:
    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        obs_shape: tuple[int, int, int],
        aux_dim: int,
        start_state: RecurrentState,
        device: torch.device,
    ) -> None:
        c, h, w = obs_shape
        t, n = rollout_steps, num_envs

        self.obs = torch.zeros((t, n, c, h, w), dtype=torch.uint8)
        self.next_obs = torch.zeros((t, n, c, h, w), dtype=torch.uint8)
        self.aux = torch.zeros((t, n, aux_dim), dtype=torch.float32) if aux_dim > 0 else None
        self.next_aux = torch.zeros((t, n, aux_dim), dtype=torch.float32) if aux_dim > 0 else None

        self.actions = torch.zeros((t, n), dtype=torch.long)
        self.logprobs = torch.zeros((t, n), dtype=torch.float32)
        self.rewards_ext = torch.zeros((t, n), dtype=torch.float32)
        self.rewards_int = torch.zeros((t, n), dtype=torch.float32)
        self.dones = torch.zeros((t, n), dtype=torch.float32)
        self.masks = torch.zeros((t, n), dtype=torch.float32)
        self.values_ext = torch.zeros((t, n), dtype=torch.float32)
        self.values_int = torch.zeros((t, n), dtype=torch.float32)

        self.returns_ext = torch.zeros((t, n), dtype=torch.float32)
        self.returns_int = torch.zeros((t, n), dtype=torch.float32)
        self.advantages = torch.zeros((t, n), dtype=torch.float32)

        self.rollout_steps = t
        self.num_envs = n
        self.aux_dim = aux_dim
        self.device = device

        self.start_state = RecurrentState(
            hx=start_state.hx.detach().clone(),
            cx=start_state.cx.detach().clone(),
        )

    def add(
        self,
        t: int,
        obs: np.ndarray,
        next_obs: np.ndarray,
        aux: Optional[np.ndarray],
        next_aux: Optional[np.ndarray],
        actions: torch.Tensor,
        logprobs: torch.Tensor,
        rewards_ext: np.ndarray,
        rewards_int: torch.Tensor,
        dones: np.ndarray,
        masks: np.ndarray,
        values_ext: torch.Tensor,
        values_int: torch.Tensor,
    ) -> None:
        self.obs[t] = torch.as_tensor(obs, dtype=torch.uint8)
        self.next_obs[t] = torch.as_tensor(next_obs, dtype=torch.uint8)
        if self.aux is not None and aux is not None:
            self.aux[t] = torch.as_tensor(aux, dtype=torch.float32)
        if self.next_aux is not None and next_aux is not None:
            self.next_aux[t] = torch.as_tensor(next_aux, dtype=torch.float32)

        self.actions[t] = actions.detach().cpu()
        self.logprobs[t] = logprobs.detach().cpu()
        self.rewards_ext[t] = torch.as_tensor(rewards_ext, dtype=torch.float32)
        self.rewards_int[t] = rewards_int.detach().cpu().to(torch.float32)
        self.dones[t] = torch.as_tensor(dones.astype(np.float32), dtype=torch.float32)
        self.masks[t] = torch.as_tensor(masks.astype(np.float32), dtype=torch.float32)
        self.values_ext[t] = values_ext.detach().cpu()
        self.values_int[t] = values_int.detach().cpu()

    def normalize_intrinsic_rewards(self, rms: RunningMeanStd) -> None:
        raw = self.rewards_int.numpy().reshape(-1, 1)
        rms.update(raw)
        normalized = raw / np.sqrt(rms.var + 1e-8)
        normalized = np.clip(normalized, -5.0, 5.0)
        self.rewards_int = torch.as_tensor(normalized.reshape(self.rewards_int.shape), dtype=torch.float32)

    def compute_returns_and_advantages(
        self,
        next_value_ext: torch.Tensor,
        next_value_int: torch.Tensor,
        gamma_ext: float,
        gamma_int: float,
        gae_lambda: float,
        intrinsic_adv_coef: float,
        advantage_scale: float,
    ) -> None:
        next_value_ext = next_value_ext.detach().cpu()
        next_value_int = next_value_int.detach().cpu()

        adv_ext = torch.zeros((self.num_envs,), dtype=torch.float32)
        adv_int = torch.zeros((self.num_envs,), dtype=torch.float32)

        for t in reversed(range(self.rollout_steps)):
            next_nonterminal = 1.0 - self.dones[t]
            if t == self.rollout_steps - 1:
                next_values_ext_t = next_value_ext
                next_values_int_t = next_value_int
            else:
                next_values_ext_t = self.values_ext[t + 1]
                next_values_int_t = self.values_int[t + 1]

            delta_ext = self.rewards_ext[t] + gamma_ext * next_values_ext_t * next_nonterminal - self.values_ext[t]
            delta_int = self.rewards_int[t] + gamma_int * next_values_int_t * next_nonterminal - self.values_int[t]

            adv_ext = delta_ext + gamma_ext * gae_lambda * next_nonterminal * adv_ext
            adv_int = delta_int + gamma_int * gae_lambda * next_nonterminal * adv_int

            self.returns_ext[t] = adv_ext + self.values_ext[t]
            self.returns_int[t] = adv_int + self.values_int[t]

        ext_flat = (self.returns_ext - self.values_ext).reshape(-1)
        int_flat = (self.returns_int - self.values_int).reshape(-1)

        ext_norm = (ext_flat - ext_flat.mean()) / (ext_flat.std() + 1e-8)
        int_norm = (int_flat - int_flat.mean()) / (int_flat.std() + 1e-8)
        combined = advantage_scale * (ext_norm + intrinsic_adv_coef * int_norm)
        self.advantages = combined.reshape(self.rollout_steps, self.num_envs)

    def to_rollout_data(self) -> RolloutData:
        return RolloutData(
            obs=self.obs,
            next_obs=self.next_obs,
            aux=self.aux,
            next_aux=self.next_aux,
            actions=self.actions,
            logprobs=self.logprobs,
            rewards_ext=self.rewards_ext,
            rewards_int=self.rewards_int,
            dones=self.dones,
            masks=self.masks,
            values_ext=self.values_ext,
            values_int=self.values_int,
            returns_ext=self.returns_ext,
            returns_int=self.returns_int,
            advantages=self.advantages,
            start_state=self.start_state,
        )


class PPOTrainer:
    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.metrics_logger = MetricsLogger(config.logging.logs_dir)

        cpu_count = os.cpu_count() or 1
        if self.config.ppo.num_envs < max(2, cpu_count - 2):
            self.config.ppo.num_envs = max(2, cpu_count - 2)

        self._set_seeds(config.env.seed)

        probe_env = MarioEnv(config.env, config.reward)
        self.n_actions = int(probe_env.n_actions)
        probe_env.close()

        self.aux_dim = config.ppo.aux_dim if config.ppo.use_aux_input else 0
        self.model = MarioActorCritic(
            n_actions=self.n_actions,
            input_channels=config.env.stack_frames,
            aux_dim=self.aux_dim,
            use_lstm=config.ppo.use_lstm,
            lstm_hidden=config.ppo.lstm_hidden,
        ).to(self.device)
        self.rnd = RNDModel(in_dim=512 + self.aux_dim, rnd_dim=config.ppo.rnd_dim).to(self.device)

        if config.ppo.torch_compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.ppo.lr, eps=1e-5)
        self.rnd_optimizer = torch.optim.Adam(self.rnd.predictor.parameters(), lr=config.ppo.rnd_lr)

        self.use_amp = bool(config.ppo.amp and self.device.type == "cuda")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        worker_env_ids = self._worker_env_ids()
        self.vec_env = SubprocMarioVecEnv(
            env_cfg_template=config.env,
            reward_cfg=config.reward,
            env_ids=worker_env_ids,
            start_method=None,
        )

        init_seeds = [int(config.env.seed + i) for i in range(config.ppo.num_envs)]
        self.obs, infos = self.vec_env.reset(seeds=init_seeds)
        self.current_aux = self._build_aux(infos)
        self.prev_dones = np.zeros((config.ppo.num_envs,), dtype=np.bool_)
        self.rnn_state = self.model.initial_state(config.ppo.num_envs, self.device)

        self.int_rms = RunningMeanStd(shape=(1,))

        self.ep_rewards = np.zeros((config.ppo.num_envs,), dtype=np.float32)
        self.ep_lengths = np.zeros((config.ppo.num_envs,), dtype=np.int32)
        self.recent_rewards: deque[float] = deque(maxlen=200)
        self.recent_lengths: deque[int] = deque(maxlen=200)
        self.recent_distances: deque[float] = deque(maxlen=200)

        self.best_checkpoint_score = float("-inf")
        self.pbt_anchor_score = float("-inf")

    @staticmethod
    def _set_seeds(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _worker_env_ids(self) -> list[str]:
        env_pool = self.config.env.env_ids if self.config.env.env_ids else [self.config.env.env_id]
        ids: list[str] = []
        for i in range(self.config.ppo.num_envs):
            ids.append(env_pool[i % len(env_pool)])
        return ids

    def _build_aux(self, infos: list[dict[str, Any]]) -> Optional[np.ndarray]:
        if self.aux_dim <= 0:
            return None
        rows: list[list[float]] = []
        for info in infos:
            m = RewardShaper.extract_metrics(info or {})
            rows.append(
                [
                    float(np.clip(m.get("x_pos", 0.0) / 4000.0, -1.0, 2.0)),
                    float(np.clip(m.get("score", 0.0) / 6000.0, -1.0, 5.0)),
                    float(np.clip(m.get("timer", 0.0) / 400.0, 0.0, 1.0)),
                    float(np.clip(m.get("lives", 2.0) / 3.0, 0.0, 1.0)),
                ]
            )
        return np.asarray(rows, dtype=np.float32)

    def _autocast(self):
        if self.use_amp:
            return torch.cuda.amp.autocast()
        return nullcontext()

    def _intrinsic_coef(self, update: int) -> float:
        start = float(self.config.ppo.rnd_coef_start)
        end = float(self.config.ppo.rnd_coef_end)
        anneal = max(1, int(self.config.ppo.rnd_anneal_updates))
        frac = min(1.0, update / float(anneal))
        return start + frac * (end - start)

    def _collect_rollout(self) -> tuple[RolloutBuffer, torch.Tensor, torch.Tensor]:
        ppo_cfg = self.config.ppo
        buffer = RolloutBuffer(
            rollout_steps=ppo_cfg.rollout_steps,
            num_envs=ppo_cfg.num_envs,
            obs_shape=(self.config.env.stack_frames, self.config.env.frame_height, self.config.env.frame_width),
            aux_dim=self.aux_dim,
            start_state=self.rnn_state,
            device=self.device,
        )

        for t in range(ppo_cfg.rollout_steps):
            mask_np = 1.0 - self.prev_dones.astype(np.float32)
            mask_t = torch.as_tensor(mask_np, dtype=torch.float32, device=self.device)

            obs_t = torch.as_tensor(self.obs, dtype=torch.float32, device=self.device).mul_(1.0 / 255.0)
            aux_t = (
                torch.as_tensor(self.current_aux, dtype=torch.float32, device=self.device)
                if self.current_aux is not None
                else None
            )

            with torch.inference_mode():
                with self._autocast():
                    logits, values_ext, values_int, next_state = self.model.forward_step(
                        obs=obs_t,
                        aux=aux_t,
                        state=self.rnn_state,
                        mask=mask_t,
                    )
                dist = Categorical(logits=logits)
                actions = dist.sample()
                logprobs = dist.log_prob(actions)

            next_obs, rewards_ext, dones, infos = self.vec_env.step(actions.detach().cpu().numpy())
            next_aux = self._build_aux(infos)

            next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device).mul_(1.0 / 255.0)
            next_aux_t = (
                torch.as_tensor(next_aux, dtype=torch.float32, device=self.device)
                if next_aux is not None
                else None
            )
            with torch.inference_mode():
                encoded_next = self.model.encode(next_obs_t, next_aux_t).detach()
                rnd_pred, rnd_target = self.rnd(encoded_next)
                rewards_int = ((rnd_pred - rnd_target) ** 2).mean(dim=1)
                # Workers auto-reset on done; avoid rewarding novelty from reset frames.
                done_mask_t = torch.as_tensor(1.0 - dones.astype(np.float32), dtype=torch.float32, device=self.device)
                rewards_int = rewards_int * done_mask_t

            buffer.add(
                t=t,
                obs=self.obs,
                next_obs=next_obs,
                aux=self.current_aux,
                next_aux=next_aux,
                actions=actions,
                logprobs=logprobs,
                rewards_ext=rewards_ext,
                rewards_int=rewards_int,
                dones=dones,
                masks=mask_np,
                values_ext=values_ext,
                values_int=values_int,
            )

            self.ep_rewards += rewards_ext
            self.ep_lengths += 1
            for i, done in enumerate(dones):
                if bool(done):
                    self.recent_rewards.append(float(self.ep_rewards[i]))
                    self.recent_lengths.append(int(self.ep_lengths[i]))
                    x_pos = float(RewardShaper.extract_metrics(infos[i] or {}).get("x_pos", 0.0))
                    self.recent_distances.append(x_pos)
                    self.ep_rewards[i] = 0.0
                    self.ep_lengths[i] = 0

            self.obs = next_obs
            self.current_aux = next_aux
            self.prev_dones = dones
            self.rnn_state = next_state

        mask_np = 1.0 - self.prev_dones.astype(np.float32)
        mask_t = torch.as_tensor(mask_np, dtype=torch.float32, device=self.device)
        obs_t = torch.as_tensor(self.obs, dtype=torch.float32, device=self.device).mul_(1.0 / 255.0)
        aux_t = (
            torch.as_tensor(self.current_aux, dtype=torch.float32, device=self.device)
            if self.current_aux is not None
            else None
        )
        with torch.inference_mode():
            with self._autocast():
                _, next_value_ext, next_value_int, _ = self.model.forward_step(
                    obs=obs_t,
                    aux=aux_t,
                    state=self.rnn_state,
                    mask=mask_t,
                )

        return buffer, next_value_ext, next_value_int

    def _iter_env_minibatches(self, rollout: RolloutData):
        n_envs = self.config.ppo.num_envs
        indices = np.arange(n_envs)
        np.random.shuffle(indices)
        batch_size = max(1, n_envs // self.config.ppo.minibatches)

        for start in range(0, n_envs, batch_size):
            env_idx = indices[start : start + batch_size]
            init_state = RecurrentState(
                hx=rollout.start_state.hx[:, env_idx].to(self.device)
                if rollout.start_state.hx.numel() > 0
                else rollout.start_state.hx,
                cx=rollout.start_state.cx[:, env_idx].to(self.device)
                if rollout.start_state.cx.numel() > 0
                else rollout.start_state.cx,
            )
            yield {
                "obs": rollout.obs[:, env_idx].to(self.device),
                "next_obs": rollout.next_obs[:, env_idx].to(self.device),
                "aux": rollout.aux[:, env_idx].to(self.device) if rollout.aux is not None else None,
                "next_aux": rollout.next_aux[:, env_idx].to(self.device) if rollout.next_aux is not None else None,
                "actions": rollout.actions[:, env_idx].to(self.device),
                "old_logprobs": rollout.logprobs[:, env_idx].to(self.device),
                "returns_ext": rollout.returns_ext[:, env_idx].to(self.device),
                "returns_int": rollout.returns_int[:, env_idx].to(self.device),
                "advantages": rollout.advantages[:, env_idx].to(self.device),
                "masks": rollout.masks[:, env_idx].to(self.device),
                "dones": rollout.dones[:, env_idx].to(self.device),
                "init_state": init_state,
            }

    def _ppo_update(self, rollout: RolloutData) -> dict[str, float]:
        losses: dict[str, float] = {
            "policy": 0.0,
            "value": 0.0,
            "entropy": 0.0,
            "rnd": 0.0,
            "kl": 0.0,
        }
        updates = 0

        for _ in range(self.config.ppo.epochs):
            stop_early = False
            for batch in self._iter_env_minibatches(rollout):
                logits_seq: list[torch.Tensor] = []
                v_ext_seq: list[torch.Tensor] = []
                v_int_seq: list[torch.Tensor] = []

                state = batch["init_state"]
                t_steps = batch["obs"].shape[0]

                with self._autocast():
                    for t in range(t_steps):
                        obs_t = batch["obs"][t].to(dtype=torch.float32).mul_(1.0 / 255.0)
                        logits_t, v_ext_t, v_int_t, state = self.model.forward_step(
                            obs=obs_t,
                            aux=batch["aux"][t] if batch["aux"] is not None else None,
                            state=state,
                            mask=batch["masks"][t],
                        )
                        logits_seq.append(logits_t)
                        v_ext_seq.append(v_ext_t)
                        v_int_seq.append(v_int_t)

                    logits = torch.cat(logits_seq, dim=0)
                    v_ext = torch.cat(v_ext_seq, dim=0)
                    v_int = torch.cat(v_int_seq, dim=0)

                    actions = batch["actions"].reshape(-1)
                    old_logprobs = batch["old_logprobs"].reshape(-1)
                    advantages = batch["advantages"].reshape(-1)
                    returns_ext = batch["returns_ext"].reshape(-1)
                    returns_int = batch["returns_int"].reshape(-1)

                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(actions)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprobs - old_logprobs)
                    clipped_ratio = torch.clamp(
                        ratio,
                        1.0 - self.config.ppo.clip_range,
                        1.0 + self.config.ppo.clip_range,
                    )
                    policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

                    value_loss_ext = F.mse_loss(v_ext, returns_ext)
                    value_loss_int = F.mse_loss(v_int, returns_int)
                    value_loss = value_loss_ext + value_loss_int

                    next_obs_flat = batch["next_obs"].reshape(-1, *batch["next_obs"].shape[2:]).to(dtype=torch.float32)
                    next_obs_flat = next_obs_flat.mul_(1.0 / 255.0)
                    encoded_next = self.model.encode(
                        next_obs_flat,
                        batch["next_aux"].reshape(-1, batch["next_aux"].shape[-1])
                        if batch["next_aux"] is not None
                        else None,
                    ).detach()
                    rnd_pred, rnd_target = self.rnd(encoded_next)
                    rnd_errors = ((rnd_pred - rnd_target) ** 2).mean(dim=1)
                    not_done = (1.0 - batch["dones"].reshape(-1)).to(self.device)
                    rnd_loss = (rnd_errors * not_done).sum() / torch.clamp(not_done.sum(), min=1.0)

                    total_loss = (
                        policy_loss
                        + self.config.ppo.vf_coef * value_loss
                        + self.config.ppo.rnd_loss_coef * rnd_loss
                        - self.config.ppo.entropy_coef * entropy
                    )

                self.optimizer.zero_grad(set_to_none=True)
                self.rnd_optimizer.zero_grad(set_to_none=True)

                if self.use_amp:
                    self.scaler.scale(total_loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.ppo.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(self.rnd.predictor.parameters(), self.config.ppo.rnd_max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.step(self.rnd_optimizer)
                    self.scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.ppo.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(self.rnd.predictor.parameters(), self.config.ppo.rnd_max_grad_norm)
                    self.optimizer.step()
                    self.rnd_optimizer.step()

                approx_kl = torch.mean(old_logprobs - new_logprobs).abs().item()
                losses["policy"] += float(policy_loss.item())
                losses["value"] += float(value_loss.item())
                losses["entropy"] += float(entropy.item())
                losses["rnd"] += float(rnd_loss.item())
                losses["kl"] += float(approx_kl)
                updates += 1

                if approx_kl > self.config.ppo.target_kl * 1.5:
                    stop_early = True
                    break

            if stop_early:
                break

        if updates > 0:
            for key in losses:
                losses[key] /= updates
        return losses

    def _evaluate_policy(self) -> dict[str, float]:
        eval_env_ids = self.config.env.env_ids if self.config.env.env_ids else [self.config.env.env_id]

        rewards: list[float] = []
        distances: list[float] = []
        survivals: list[int] = []
        completions: list[float] = []

        for env_id in eval_env_ids:
            env_cfg = copy.deepcopy(self.config.env)
            env_cfg.env_id = env_id
            env = MarioEnv(env_cfg, self.config.reward)

            obs, info = env.reset(seed=self.config.env.seed)
            done = False
            total_reward = 0.0
            steps = 0
            best_x = 0.0
            completed = 0.0

            state = self.model.initial_state(batch_size=1, device=self.device)
            prev_done = np.array([False], dtype=np.bool_)

            while not done:
                mask = torch.as_tensor(1.0 - prev_done.astype(np.float32), dtype=torch.float32, device=self.device)
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                aux = self._build_aux([info])
                aux_t = torch.as_tensor(aux, dtype=torch.float32, device=self.device) if aux is not None else None

                with torch.no_grad():
                    logits, _, _, state = self.model.forward_step(obs_t, aux_t, state, mask)
                    action = int(torch.argmax(logits, dim=1).item())

                obs, reward, done, info, _ = env.step(action, render=self.config.env.render)
                total_reward += float(reward)
                steps += 1
                best_x = max(best_x, float(RewardShaper.extract_metrics(info or {}).get("x_pos", 0.0)))
                if done and bool(info.get("flag_get", False)):
                    completed = 1.0
                prev_done = np.array([done], dtype=np.bool_)

            env.close()
            rewards.append(total_reward)
            distances.append(best_x)
            survivals.append(steps)
            completions.append(completed)

        return {
            "avg_reward": float(np.mean(rewards) if rewards else 0.0),
            "avg_distance": float(np.mean(distances) if distances else 0.0),
            "avg_survival": float(np.mean(survivals) if survivals else 0.0),
            "completion_rate": float(np.mean(completions) if completions else 0.0),
            "max_reward": float(np.max(rewards) if rewards else 0.0),
            "max_distance": float(np.max(distances) if distances else 0.0),
            "max_survival": float(np.max(survivals) if survivals else 0.0),
        }

    def _pbt_perturb(self, update: int, eval_score: float) -> None:
        if not self.config.pbt.enabled:
            return
        if update % int(self.config.pbt.interval_updates) != 0:
            return

        if eval_score > self.pbt_anchor_score:
            self.pbt_anchor_score = eval_score
            return

        factors = list(self.config.pbt.perturb_factors)
        lr_factor = random.choice(factors)
        ent_factor = random.choice(factors)
        clip_factor = random.choice(factors)

        self.config.ppo.lr = float(np.clip(self.config.ppo.lr * lr_factor, 1e-5, 1e-3))
        self.config.ppo.entropy_coef = float(np.clip(self.config.ppo.entropy_coef * ent_factor, 1e-4, 0.05))
        self.config.ppo.clip_range = float(np.clip(self.config.ppo.clip_range * clip_factor, 0.05, 0.3))

        for group in self.optimizer.param_groups:
            group["lr"] = self.config.ppo.lr

        self.pbt_anchor_score = max(self.pbt_anchor_score, eval_score)

    def _checkpoint_payload(self, update: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "update": update,
            "policy_state_dict": self.model.state_dict(),
            "rnd_predictor_state_dict": self.rnd.predictor.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "rnd_optimizer_state_dict": self.rnd_optimizer.state_dict(),
            "n_actions": self.n_actions,
            "stack_frames": self.config.env.stack_frames,
            "policy_kwargs": {
                "input_channels": self.config.env.stack_frames,
                "aux_dim": self.aux_dim,
                "use_lstm": bool(self.config.ppo.use_lstm),
                "lstm_hidden": int(self.config.ppo.lstm_hidden),
            },
        }

        if (not self.config.ppo.use_lstm) and (self.aux_dim == 0):
            compat = MarioCNNPolicy(input_channels=self.config.env.stack_frames, n_actions=self.n_actions)
            mapped = {f"policy.{k}": v for k, v in self.model.state_dict().items()}
            compat.load_state_dict(mapped, strict=False)
            payload["model_state_dict"] = compat.state_dict()

        return payload

    def _save_checkpoint(self, filename: str, update: int) -> None:
        ckpt_path = Path(self.config.logging.checkpoints_dir) / filename
        torch.save(self._checkpoint_payload(update), ckpt_path)

    def train(self) -> None:
        try:
            update_iter = tqdm(range(1, self.config.ppo.total_updates + 1), desc="PPO updates")
            for update in update_iter:
                intrinsic_coef = self._intrinsic_coef(update)
                rollout_buffer, next_v_ext, next_v_int = self._collect_rollout()
                rollout_buffer.normalize_intrinsic_rewards(self.int_rms)
                rollout_buffer.compute_returns_and_advantages(
                    next_value_ext=next_v_ext,
                    next_value_int=next_v_int,
                    gamma_ext=self.config.ppo.gamma_ext,
                    gamma_int=self.config.ppo.gamma_int,
                    gae_lambda=self.config.ppo.gae_lambda,
                    intrinsic_adv_coef=intrinsic_coef,
                    advantage_scale=self.config.ppo.advantage_scale,
                )
                rollout = rollout_buffer.to_rollout_data()
                loss_stats = self._ppo_update(rollout)

                avg_train_reward = float(np.mean(self.recent_rewards)) if self.recent_rewards else 0.0
                avg_train_distance = float(np.mean(self.recent_distances)) if self.recent_distances else 0.0
                update_iter.set_postfix(
                    {
                        "train_r": f"{avg_train_reward:.2f}",
                        "train_x": f"{avg_train_distance:.1f}",
                        "pi": f"{loss_stats['policy']:.3f}",
                        "kl": f"{loss_stats['kl']:.4f}",
                    }
                )

                if update % self.config.ppo.eval_interval == 0:
                    eval_stats = self._evaluate_policy()
                    eval_score = (
                        1000.0 * eval_stats["completion_rate"]
                        + eval_stats["avg_distance"]
                        + 0.01 * eval_stats["avg_reward"]
                    )

                    self._pbt_perturb(update, eval_score)

                    row = {
                        "generation": update,
                        "envs": ",".join(self.config.env.env_ids if self.config.env.env_ids else [self.config.env.env_id]),
                        "max_reward": eval_stats["max_reward"],
                        "avg_reward": eval_stats["avg_reward"],
                        "max_distance": eval_stats["max_distance"],
                        "avg_distance": eval_stats["avg_distance"],
                        "max_survival": eval_stats["max_survival"],
                        "avg_survival": eval_stats["avg_survival"],
                        "max_fitness": eval_score,
                        "avg_fitness": eval_score,
                    }
                    self.metrics_logger.log_generation(row)

                    if eval_score > self.best_checkpoint_score:
                        self.best_checkpoint_score = eval_score
                        if self.config.logging.save_best_every_eval:
                            self._save_checkpoint("best_overall.pt", update)

                    if update % self.config.ppo.save_interval == 0:
                        self._save_checkpoint(f"update_{update:05d}.pt", update)

                    print(
                        f"Update {update}: eval_reward={eval_stats['avg_reward']:.2f}, "
                        f"eval_distance={eval_stats['avg_distance']:.1f}, "
                        f"completion={eval_stats['completion_rate']:.3f}, "
                        f"score={eval_score:.2f}"
                    )

            save_training_plots(self.metrics_logger.rows, self.config.logging.plots_dir)
        finally:
            self.vec_env.close()


# Backward compatibility alias for older imports.
EvolutionTrainer = PPOTrainer
