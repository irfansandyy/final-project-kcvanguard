from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import copy
import multiprocessing as mp
import random
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from agent import PopulationAgent, sample_parents
from config import TrainConfig
from environment import MarioEnv
from model import MarioCNNPolicy
from utils.gym_noise_control import silence_gym_noise
from utils.logging_utils import MetricsLogger
from utils.plotting import save_training_plots
from utils.reward import RewardShaper
from utils.video import combine_parallel_episode_grid, save_gif

silence_gym_noise()


@dataclass
class EvalResult:
    reward: float
    distance: float
    survival: int
    reward_breakdown_avg: dict[str, float]


@dataclass
class EvalTask:
    agent_idx: int
    model_state_dict: dict[str, np.ndarray]
    env_ids: list[str]
    seeds: list[int]
    env_config: object
    reward_config: object
    early_stop_weak_agents: bool
    weak_agent_min_steps: int
    weak_agent_min_distance: float
    stack_frames: int
    n_actions: int


def _pool_worker_init() -> None:
    # Avoid CPU oversubscription when many workers run Torch inference.
    torch.set_num_threads(1)


def _state_dict_to_numpy(state_dict: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    # Use NumPy payloads for IPC to avoid torch shared-memory FD passing overhead.
    return {k: np.ascontiguousarray(v.detach().cpu().numpy()) for k, v in state_dict.items()}


def _state_dict_from_numpy(state_dict: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in state_dict.items()}


def _evaluate_single_rollout(
    model: MarioCNNPolicy,
    env_cfg: object,
    reward_cfg: object,
    early_stop_weak_agents: bool,
    weak_agent_min_steps: int,
    weak_agent_min_distance: float,
    episode_seed: int,
) -> EvalResult:
    env = MarioEnv(env_cfg, reward_cfg)
    state, _ = env.reset(seed=episode_seed)
    done = False

    total_reward = 0.0
    prev_x: Optional[float] = None
    segment_start_x: Optional[float] = None
    segment_best_x: Optional[float] = None
    global_offset: float = 0.0
    best_global_progress: float = 0.0
    steps = 0

    reward_totals = {
        "progress": 0.0,
        "score": 0.0,
        "survival": 0.0,
        "stillness": 0.0,
        "death": 0.0,
        "left_penalty": 0.0,
        "jump_bonus": 0.0,
    }

    while not done:
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            logits = model(state_tensor)
            action_idx = int(torch.argmax(logits, dim=1).item())

        state, reward, done, info, breakdown = env.step(action_idx, render=False)

        steps += 1
        total_reward += reward

        metrics = RewardShaper.extract_metrics(info)
        curr_x = float(metrics.get("x_pos", 0.0))
        if prev_x is None:
            prev_x = curr_x
            segment_start_x = curr_x
            segment_best_x = curr_x

        if segment_start_x is None:
            segment_start_x = curr_x
        if segment_best_x is None:
            segment_best_x = curr_x

        dx_raw = curr_x - prev_x
        transition_reset = dx_raw < float(reward_cfg.transition_reset_dx_threshold)

        segment_best_x = max(segment_best_x, curr_x)
        if transition_reset:
            segment_advance = float(segment_best_x - segment_start_x)
            if segment_advance >= float(reward_cfg.transition_min_segment_advance):
                global_offset += segment_advance
            segment_start_x = curr_x
            segment_best_x = curr_x

        curr_global_progress = global_offset + (curr_x - segment_start_x)
        best_global_progress = max(best_global_progress, curr_global_progress)
        prev_x = curr_x

        reward_totals["progress"] += breakdown.progress
        reward_totals["score"] += breakdown.score
        reward_totals["survival"] += breakdown.survival
        reward_totals["stillness"] += breakdown.stillness
        reward_totals["death"] += breakdown.death
        reward_totals["left_penalty"] += breakdown.left_penalty
        reward_totals["jump_bonus"] += breakdown.jump_bonus

        if (
            early_stop_weak_agents
            and steps >= weak_agent_min_steps
            and float(best_global_progress) < weak_agent_min_distance
        ):
            break

    env.close()

    avg_breakdown = {k: v / max(1, steps) for k, v in reward_totals.items()}
    return EvalResult(
        reward=float(total_reward),
        distance=float(best_global_progress),
        survival=steps,
        reward_breakdown_avg=avg_breakdown,
    )


def _evaluate_agent_task(task: EvalTask) -> tuple[int, EvalResult]:
    model = MarioCNNPolicy(input_channels=task.stack_frames, n_actions=task.n_actions)
    model.load_state_dict(_state_dict_from_numpy(task.model_state_dict))
    model.eval()

    env_results: list[EvalResult] = []
    for env_j, env_id in enumerate(task.env_ids):
        env_cfg = replace(task.env_config, env_id=env_id)
        eval_result = _evaluate_single_rollout(
            model=model,
            env_cfg=env_cfg,
            reward_cfg=task.reward_config,
            early_stop_weak_agents=task.early_stop_weak_agents,
            weak_agent_min_steps=task.weak_agent_min_steps,
            weak_agent_min_distance=task.weak_agent_min_distance,
            episode_seed=int(task.seeds[env_j]),
        )
        env_results.append(eval_result)

    avg_result = EvalResult(
        reward=float(np.mean([r.reward for r in env_results])),
        distance=float(np.mean([r.distance for r in env_results])),
        survival=int(np.mean([r.survival for r in env_results])),
        reward_breakdown_avg={
            k: float(np.mean([r.reward_breakdown_avg.get(k, 0.0) for r in env_results]))
            for k in env_results[0].reward_breakdown_avg.keys()
        },
    )
    return task.agent_idx, avg_result


class EvolutionTrainer:
    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.metrics_logger = MetricsLogger(config.logging.logs_dir)
        self.global_best_fitness = float("-inf")
        self.global_best_agent: Optional[PopulationAgent] = None
        self.global_best_generation = -1

        self._set_seeds(config.env.seed)
        probe_env_id = (
            config.env.env_ids[0]
            if getattr(config.env, "env_ids", None)
            else config.env.env_id
        )
        probe_env = MarioEnv(replace(config.env, env_id=probe_env_id), config.reward)
        self.n_actions = probe_env.n_actions
        probe_env.close()

    @staticmethod
    def _set_seeds(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _initial_population(self) -> list[PopulationAgent]:
        population = []
        for _ in range(self.config.population.population_size):
            population.append(
                PopulationAgent(
                    input_channels=self.config.env.stack_frames,
                    n_actions=self.n_actions,
                    device=self.config.device,
                )
            )
        return population

    def _evaluate_agent(
        self,
        agent: PopulationAgent,
        force_render: bool,
        capture_frames: bool = False,
        episode_seed: Optional[int] = None,
        env_id: Optional[str] = None,
    ) -> tuple[EvalResult, list[np.ndarray]]:
        env_config = self.config.env
        if env_id is not None:
            env_config = replace(env_config, env_id=env_id)
        env = MarioEnv(env_config, self.config.reward)
        state, info = env.reset(seed=episode_seed)
        done = False
        captured_frames: list[np.ndarray] = []

        if capture_frames:
            first_frame = env.get_last_raw_frame()
            if first_frame is not None:
                captured_frames.append(first_frame)

        total_reward = 0.0
        prev_x: Optional[float] = None
        segment_start_x: Optional[float] = None
        segment_best_x: Optional[float] = None
        global_offset: float = 0.0
        best_global_progress: float = 0.0
        steps = 0

        reward_totals = {
            "progress": 0.0,
            "score": 0.0,
            "survival": 0.0,
            "stillness": 0.0,
            "death": 0.0,
            "left_penalty": 0.0,
            "jump_bonus": 0.0,
        }

        render_agent = (
            self.config.env.render
            and (self.config.env.render_all_agents or force_render)
        )

        while not done:
            action_idx = agent.act(state)
            state, reward, done, info, breakdown = env.step(action_idx, render=render_agent)

            if capture_frames:
                latest_frame = env.get_last_raw_frame()
                if latest_frame is not None:
                    captured_frames.append(latest_frame)

            steps += 1
            total_reward += reward

            metrics = RewardShaper.extract_metrics(info)

            curr_x = float(metrics.get("x_pos", 0.0))
            if prev_x is None:
                prev_x = curr_x
                segment_start_x = curr_x
                segment_best_x = curr_x

            if segment_start_x is None:
                segment_start_x = curr_x
            if segment_best_x is None:
                segment_best_x = curr_x

            # Detect room/warp x_pos resets.
            dx_raw = curr_x - prev_x
            transition_reset = dx_raw < float(self.config.reward.transition_reset_dx_threshold)

            segment_best_x = max(segment_best_x, curr_x)
            if transition_reset:
                segment_advance = float(segment_best_x - segment_start_x)
                if segment_advance >= float(self.config.reward.transition_min_segment_advance):
                    global_offset += segment_advance
                segment_start_x = curr_x
                segment_best_x = curr_x

            curr_global_progress = global_offset + (curr_x - segment_start_x)
            best_global_progress = max(best_global_progress, curr_global_progress)

            prev_x = curr_x

            reward_totals["progress"] += breakdown.progress
            reward_totals["score"] += breakdown.score
            reward_totals["survival"] += breakdown.survival
            reward_totals["stillness"] += breakdown.stillness
            reward_totals["death"] += breakdown.death
            reward_totals["left_penalty"] += breakdown.left_penalty
            reward_totals["jump_bonus"] += breakdown.jump_bonus

            if (
                self.config.population.early_stop_weak_agents
                and steps >= self.config.population.weak_agent_min_steps
                and float(best_global_progress) < self.config.population.weak_agent_min_distance
            ):
                break

        env.close()
        avg_breakdown = {k: v / max(1, steps) for k, v in reward_totals.items()}
        eval_result = EvalResult(
            reward=float(total_reward),
            distance=float(best_global_progress),
            survival=steps,
            reward_breakdown_avg=avg_breakdown,
        )
        return eval_result, captured_frames

    def _evaluate_population_parallel(
        self,
        population: list[PopulationAgent],
        env_ids_for_generation: list[str],
        generation: int,
    ) -> list[EvalResult]:
        pop_cfg = self.config.population
        num_workers = max(1, int(pop_cfg.num_workers))
        if num_workers <= 1:
            serial_results: list[EvalResult] = []
            eval_iter = tqdm(
                range(len(population)),
                desc=f"Generation {generation}/{self.config.population.generations}",
                leave=False,
            )
            for agent_idx in eval_iter:
                env_results: list[EvalResult] = []
                for env_j, env_id in enumerate(env_ids_for_generation):
                    episode_seed = int(self.config.env.seed + generation * 100_000 + agent_idx * 10 + env_j)
                    eval_result, _ = self._evaluate_agent(
                        population[agent_idx],
                        force_render=False,
                        capture_frames=False,
                        episode_seed=episode_seed,
                        env_id=env_id,
                    )
                    env_results.append(eval_result)
                avg_result = EvalResult(
                    reward=float(np.mean([r.reward for r in env_results])),
                    distance=float(np.mean([r.distance for r in env_results])),
                    survival=int(np.mean([r.survival for r in env_results])),
                    reward_breakdown_avg={
                        k: float(np.mean([r.reward_breakdown_avg.get(k, 0.0) for r in env_results]))
                        for k in env_results[0].reward_breakdown_avg.keys()
                    },
                )
                serial_results.append(avg_result)
                eval_iter.set_postfix({"reward": f"{avg_result.reward:.2f}", "dist": f"{avg_result.distance:.1f}"})
            eval_iter.close()
            return serial_results

        tasks: list[EvalTask] = []
        for agent_idx, agent in enumerate(population):
            seeds = [
                int(self.config.env.seed + generation * 100_000 + agent_idx * 10 + env_j)
                for env_j in range(len(env_ids_for_generation))
            ]
            tasks.append(
                EvalTask(
                    agent_idx=agent_idx,
                    model_state_dict=_state_dict_to_numpy(agent.model.state_dict()),
                    env_ids=list(env_ids_for_generation),
                    seeds=seeds,
                    env_config=copy.deepcopy(self.config.env),
                    reward_config=copy.deepcopy(self.config.reward),
                    early_stop_weak_agents=bool(pop_cfg.early_stop_weak_agents),
                    weak_agent_min_steps=int(pop_cfg.weak_agent_min_steps),
                    weak_agent_min_distance=float(pop_cfg.weak_agent_min_distance),
                    stack_frames=int(self.config.env.stack_frames),
                    n_actions=int(self.n_actions),
                )
            )

        ctx = mp.get_context(pop_cfg.mp_start_method)
        collected: list[Optional[EvalResult]] = [None] * len(population)

        print(
            f"Parallel rollout evaluation: workers={num_workers}, "
            f"start_method={pop_cfg.mp_start_method}, envs_per_agent={len(env_ids_for_generation)}"
        )

        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=ctx,
            initializer=_pool_worker_init,
        ) as executor:
            # Keep the process queue bounded to avoid excessive IPC objects/fds.
            max_in_flight = max(num_workers * 2, 1)
            next_task_idx = 0
            in_flight = set()

            while next_task_idx < len(tasks) and len(in_flight) < max_in_flight:
                in_flight.add(executor.submit(_evaluate_agent_task, tasks[next_task_idx]))
                next_task_idx += 1

            progress = tqdm(
                total=len(tasks),
                desc=f"Generation {generation}/{self.config.population.generations}",
                leave=False,
            )

            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    agent_idx, result = fut.result()
                    collected[agent_idx] = result
                    progress.set_postfix({"reward": f"{result.reward:.2f}", "dist": f"{result.distance:.1f}"})
                    progress.update(1)

                while next_task_idx < len(tasks) and len(in_flight) < max_in_flight:
                    in_flight.add(executor.submit(_evaluate_agent_task, tasks[next_task_idx]))
                    next_task_idx += 1

            progress.close()

        missing = [idx for idx, item in enumerate(collected) if item is None]
        if missing:
            raise RuntimeError(f"Parallel evaluation failed for agent indices: {missing}")
        return [item for item in collected if item is not None]

    @staticmethod
    def _fitness(result: EvalResult) -> float:
        return result.reward + 0.05 * result.distance + 0.01 * result.survival

    def _save_agent(self, agent: PopulationAgent, generation: int, filename: str) -> None:
        ckpt_path = Path(self.config.logging.checkpoints_dir) / filename
        torch.save(
            {
                "generation": generation,
                "model_state_dict": agent.model.state_dict(),
                "n_actions": self.n_actions,
                "stack_frames": self.config.env.stack_frames,
            },
            ckpt_path,
        )

    def _next_generation(self, ranked_population: list[tuple[PopulationAgent, EvalResult]]) -> list[PopulationAgent]:
        pop_cfg = self.config.population
        size = pop_cfg.population_size
        elite_count = max(1, int(size * pop_cfg.elite_fraction))
        parent_pool_count = max(2, int(size * pop_cfg.selection_top_fraction))

        elites = [agent.clone() for agent, _ in ranked_population[:elite_count]]
        parent_pool = [agent for agent, _ in ranked_population[:parent_pool_count]]

        next_population: list[PopulationAgent] = list(elites)
        while len(next_population) < size:
            p1, p2 = sample_parents(parent_pool)
            if random.random() < pop_cfg.crossover_rate:
                child = PopulationAgent.crossover(p1, p2)
            else:
                child = p1.clone()
            child.mutate(pop_cfg.mutation_rate, pop_cfg.mutation_std)
            next_population.append(child)

        return next_population

    def train(self) -> None:
        population = self._initial_population()
        for generation in range(1, self.config.population.generations + 1):
            env_ids = getattr(self.config.env, "env_ids", [])
            if env_ids:
                k = min(len(env_ids), int(getattr(self.config.env, "envs_per_eval", 1)))
                start = ((generation - 1) * k) % len(env_ids)
                env_ids_for_generation = [env_ids[(start + i) % len(env_ids)] for i in range(k)]
            else:
                env_ids_for_generation = [self.config.env.env_id]

            # For video/replay we pick a stable env to render from.
            active_env_id = env_ids_for_generation[0]
            eval_results = self._evaluate_population_parallel(
                population=population,
                env_ids_for_generation=env_ids_for_generation,
                generation=generation,
            )
            results: list[tuple[PopulationAgent, EvalResult]] = [
                (population[i], eval_results[i]) for i in range(len(population))
            ]

            ranked = sorted(results, key=lambda pair: self._fitness(pair[1]), reverse=True)
            best_agent, best_result = ranked[0]

            should_replay_best = self.config.env.render and self.config.env.render_best_only
            should_capture_video = self.config.logging.save_videos
            video_top_k = min(self.config.logging.video_top_k_agents, len(ranked))

            if should_replay_best or should_capture_video:
                print(
                    f"Rendering generation {generation} best agent | "
                    f"reward={best_result.reward:.2f}, distance={best_result.distance:.1f}, "
                    f"survival={best_result.survival}"
                )
                _, replay_frames = self._evaluate_agent(
                    best_agent,
                    force_render=should_replay_best,
                    capture_frames=should_capture_video,
                    episode_seed=int(self.config.env.seed + generation * 100_000 + 9999),
                    env_id=active_env_id,
                )
                if should_capture_video:
                    top_episodes: list[list[np.ndarray]] = []
                    if replay_frames:
                        top_episodes.append(replay_frames)

                    for agent_rank in range(1, video_top_k):
                        candidate_agent, _ = ranked[agent_rank]
                        _, candidate_frames = self._evaluate_agent(
                            candidate_agent,
                            force_render=False,
                            capture_frames=True,
                            episode_seed=int(self.config.env.seed + generation * 100_000 + 10_000 + agent_rank),
                            env_id=active_env_id,
                        )
                        if candidate_frames:
                            top_episodes.append(candidate_frames)

                    merged_frames = combine_parallel_episode_grid(top_episodes, max_cols=5, gutter=2)
                    video_path = Path(self.config.logging.videos_dir) / f"gen_{generation:04d}_best.gif"
                    save_gif(merged_frames, str(video_path), fps=30)

            if self._fitness(best_result) > self.global_best_fitness:
                self.global_best_fitness = self._fitness(best_result)
                self.global_best_agent = best_agent.clone()
                self.global_best_generation = generation
                self._save_agent(best_agent, generation, "best_overall.pt")

            if self.config.logging.save_best_every_generation:
                self._save_agent(best_agent, generation, f"gen_{generation:04d}_best.pt")

            rewards = np.array([res.reward for _, res in ranked], dtype=np.float32)
            distances = np.array([res.distance for _, res in ranked], dtype=np.float32)
            survivals = np.array([res.survival for _, res in ranked], dtype=np.float32)
            fitnesses = np.array([self._fitness(res) for _, res in ranked], dtype=np.float32)

            row = {
                "generation": generation,
                "envs": ",".join(env_ids_for_generation),
                "max_reward": float(np.max(rewards)),
                "avg_reward": float(np.mean(rewards)),
                "max_distance": float(np.max(distances)),
                "avg_distance": float(np.mean(distances)),
                "max_survival": float(np.max(survivals)),
                "avg_survival": float(np.mean(survivals)),
                "max_fitness": float(np.max(fitnesses)),
                "avg_fitness": float(np.mean(fitnesses)),
            }
            self.metrics_logger.log_generation(row)

            print(
                f"Generation {generation}: "
                f"max_reward={row['max_reward']:.2f}, avg_reward={row['avg_reward']:.2f}, "
                f"max_distance={row['max_distance']:.1f}, avg_distance={row['avg_distance']:.1f}"
            )

            population = self._next_generation(ranked)

        save_training_plots(self.metrics_logger.rows, self.config.logging.plots_dir)
