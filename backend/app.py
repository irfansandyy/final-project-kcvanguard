from __future__ import annotations

import base64
import io
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO
from flask_socketio import emit
from PIL import Image

# Ensure project root is importable so existing training modules can be reused.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import EnvConfig, RewardConfig  # noqa: E402
from environment import MarioEnv  # noqa: E402
from model import MarioActorCritic, MarioCNNPolicy  # noqa: E402
from utils.actions import action_mode_names  # noqa: E402
from utils.reward import RewardShaper  # noqa: E402


ALLOWED_EXTENSIONS = {".pt", ".pth"}
DEFAULT_STREAM_FPS = 12


def _encode_frame_base64(frame: Any) -> str:
    image = Image.fromarray(frame)
    buff = io.BytesIO()
    image.save(buff, format="JPEG", quality=70)
    return base64.b64encode(buff.getvalue()).decode("ascii")


def discover_models(base_dir: Path) -> list[str]:
    matches: list[str] = []
    for model_path in sorted(base_dir.rglob("*.pt")):
        if model_path.is_file():
            matches.append(str(model_path.relative_to(base_dir)))
    for model_path in sorted(base_dir.rglob("*.pth")):
        if model_path.is_file():
            rel = str(model_path.relative_to(base_dir))
            if rel not in matches:
                matches.append(rel)
    return matches


def discover_levels() -> list[str]:
    names: list[str] = []
    try:
        import gym  # type: ignore

        names = sorted([k for k in gym.envs.registry.keys() if "SuperMarioBros" in str(k)])
    except Exception:
        names = []

    if not names:
        names = [
            "SuperMarioBros-1-1-v0",
            "SuperMarioBros-1-2-v0",
            "SuperMarioBros-2-1-v0",
            "SuperMarioBros-4-1-v0",
            "SuperMarioBros-8-4-v0",
            "SuperMarioBros-v3",
        ]
    return names


@dataclass
class SimulationConfig:
    model_path: str
    env_id: str
    action_mode: str = "simple"
    max_steps: int = 2400
    seed: int = 42
    stream_fps: int = DEFAULT_STREAM_FPS


@dataclass
class SimulationState:
    run_id: str
    status: str = "idle"
    message: str = ""
    started_at: float | None = None
    finished_at: float | None = None
    steps: int = 0
    cumulative_reward: float = 0.0
    latest_metrics: dict[str, float] = field(default_factory=dict)


class SimulationManager:
    def __init__(self, socketio: SocketIO, project_root: Path) -> None:
        self.socketio = socketio
        self.project_root = project_root
        self._lock = threading.Lock()
        self._thread: Any | None = None
        self._stop_event = threading.Event()
        self.state = SimulationState(run_id="")

    def is_running(self) -> bool:
        if self._thread is None:
            return False
        if hasattr(self._thread, "is_alive"):
            return bool(self._thread.is_alive())
        if hasattr(self._thread, "dead"):
            return not bool(self._thread.dead)
        return False

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()

    def start(self, config: SimulationConfig) -> SimulationState:
        with self._lock:
            if self.is_running():
                raise RuntimeError("A simulation is already running. Stop it first.")

            self._stop_event.clear()
            run_id = str(uuid.uuid4())
            self.state = SimulationState(
                run_id=run_id,
                status="running",
                message="Simulation started",
                started_at=time.time(),
            )
            self._thread = self.socketio.start_background_task(
                self._run_simulation,
                config,
                run_id,
            )
            return self.state

    def _build_env(self, env_id: str, action_mode: str, seed: int) -> MarioEnv:
        env_cfg = EnvConfig(
            env_id=env_id,
            action_mode=action_mode,
            render=False,
            seed=seed,
        )
        reward_cfg = RewardConfig()
        return MarioEnv(env_cfg, reward_cfg)

    def _load_model(self, model_path: Path, input_channels: int, n_actions: int) -> Any:
        checkpoint = torch.load(model_path, map_location="cpu")

        if isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
            kwargs = checkpoint.get("policy_kwargs", {})
            model = MarioActorCritic(
                n_actions=n_actions,
                input_channels=int(kwargs.get("input_channels", input_channels)),
                aux_dim=int(kwargs.get("aux_dim", 0)),
                use_lstm=bool(kwargs.get("use_lstm", True)),
                lstm_hidden=int(kwargs.get("lstm_hidden", 256)),
            )
            model.load_state_dict(checkpoint["policy_state_dict"])
            model.eval()
            return model

        model = MarioCNNPolicy(input_channels=input_channels, n_actions=n_actions)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise RuntimeError("Unsupported checkpoint format.")

        model.load_state_dict(state_dict)
        model.eval()
        return model

    @staticmethod
    def _aux_from_info(info: dict[str, Any], expected_dim: int) -> torch.Tensor | None:
        if expected_dim <= 0:
            return None
        metrics = RewardShaper.extract_metrics(info or {})
        aux = [
            float(max(-1.0, min(2.0, metrics.get("x_pos", 0.0) / 4000.0))),
            float(max(-1.0, min(5.0, metrics.get("score", 0.0) / 6000.0))),
            float(max(0.0, min(1.0, metrics.get("timer", 0.0) / 400.0))),
            float(max(0.0, min(1.0, metrics.get("lives", 2.0) / 3.0))),
        ]
        aux = aux[:expected_dim]
        if len(aux) < expected_dim:
            aux.extend([0.0] * (expected_dim - len(aux)))
        return torch.as_tensor(aux, dtype=torch.float32).unsqueeze(0)

    def _emit_error(self, run_id: str, message: str) -> None:
        self.socketio.emit(
            "simulation_error",
            {"runId": run_id, "message": message},
            namespace="/sim",
        )

    def _run_simulation(self, config: SimulationConfig, run_id: str) -> None:
        env: MarioEnv | None = None
        try:
            rel_model_path = Path(config.model_path)
            model_path = rel_model_path if rel_model_path.is_absolute() else self.project_root / rel_model_path
            if model_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                raise RuntimeError("Model must be a .pt or .pth file")
            if not model_path.exists():
                raise RuntimeError(f"Model not found: {model_path}")

            env = self._build_env(config.env_id, config.action_mode, config.seed)
            model = self._load_model(model_path, input_channels=4, n_actions=env.n_actions)

            state, _ = env.reset(seed=config.seed)
            frame_interval = 1.0 / max(1, config.stream_fps)
            next_frame_deadline = time.perf_counter()
            model_state = model.initial_state(batch_size=1, device=torch.device("cpu")) if isinstance(model, MarioActorCritic) else None
            prev_done = np.array([False], dtype=np.bool_)
            last_info: dict[str, Any] = {}

            while not self._stop_event.is_set() and self.state.steps < int(config.max_steps):
                with torch.no_grad():
                    state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
                    if isinstance(model, MarioActorCritic):
                        mask = torch.as_tensor(1.0 - prev_done.astype(np.float32), dtype=torch.float32)
                        aux = self._aux_from_info(last_info, expected_dim=int(model.aux_dim))
                        logits, _, _, model_state = model.forward_step(
                            obs=state_tensor,
                            aux=aux,
                            state=model_state,
                            mask=mask,
                        )
                    else:
                        logits = model(state_tensor)
                    action_idx = int(torch.argmax(logits, dim=1).item())

                state, reward, done, info, breakdown = env.step(action_idx, render=False)
                last_info = info
                prev_done = np.array([done], dtype=np.bool_)
                frame = env.get_last_raw_frame()

                self.state.steps += 1
                self.state.cumulative_reward += float(reward)

                metrics = RewardShaper.extract_metrics(info)
                self.state.latest_metrics = {
                    "x_pos": float(metrics.get("x_pos", 0.0)),
                    "score": float(metrics.get("score", 0.0)),
                    "lives": float(metrics.get("lives", 0.0)),
                    "timer": float(metrics.get("timer", 0.0)),
                    "y_pos": float(metrics.get("y_pos", 0.0)),
                    "reward": float(reward),
                    "progress_component": float(breakdown.progress),
                }

                if frame is not None:
                    payload = {
                        "runId": run_id,
                        "step": self.state.steps,
                        "done": done,
                        "cumulativeReward": round(self.state.cumulative_reward, 4),
                        "reward": round(float(reward), 4),
                        "metrics": self.state.latest_metrics,
                        "frameBase64": _encode_frame_base64(frame),
                    }
                    self.socketio.emit("simulation_update", payload, namespace="/sim")

                # Keep simulation and stream cadence aligned to target FPS.
                next_frame_deadline += frame_interval
                sleep_for = next_frame_deadline - time.perf_counter()
                if sleep_for > 0:
                    self.socketio.sleep(sleep_for)
                else:
                    # Yield control even when behind schedule so emits flush promptly.
                    self.socketio.sleep(0)

                if done:
                    break

            self.state.status = "completed"
            self.state.message = "Simulation finished"
            self.state.finished_at = time.time()
            self.socketio.emit(
                "simulation_complete",
                {
                    "runId": run_id,
                    "steps": self.state.steps,
                    "cumulativeReward": round(self.state.cumulative_reward, 4),
                    "metrics": self.state.latest_metrics,
                },
                namespace="/sim",
            )
        except Exception as exc:
            self.state.status = "error"
            self.state.message = str(exc)
            self.state.finished_at = time.time()
            self._emit_error(run_id, str(exc))
        finally:
            if env is not None:
                env.close()


def create_app() -> tuple[Flask, SocketIO, SimulationManager]:
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")
    manager = SimulationManager(socketio=socketio, project_root=PROJECT_ROOT)

    # Explicitly register the /sim namespace so clients can connect.
    @socketio.on("connect", namespace="/sim")
    def sim_connect() -> None:
        emit(
            "simulation_status",
            {
                "status": manager.state.status,
                "runId": manager.state.run_id,
                "running": manager.is_running(),
            },
            namespace="/sim",
        )

    @socketio.on("disconnect", namespace="/sim")
    def sim_disconnect() -> None:
        return None

    @app.get("/api/health")
    def health() -> Any:
        return jsonify({"ok": True})

    @app.get("/api/meta")
    def meta() -> Any:
        return jsonify(
            {
                "levels": discover_levels(),
                "actionModes": list(action_mode_names()),
                "models": discover_models(PROJECT_ROOT),
                "running": manager.is_running(),
                "state": {
                    "runId": manager.state.run_id,
                    "status": manager.state.status,
                    "message": manager.state.message,
                    "steps": manager.state.steps,
                    "cumulativeReward": manager.state.cumulative_reward,
                    "latestMetrics": manager.state.latest_metrics,
                },
            }
        )

    @app.post("/api/simulations/start")
    def start_simulation() -> Any:
        payload = request.get_json(force=True, silent=True) or {}

        model_path = str(payload.get("modelPath", "")).strip()
        env_id = str(payload.get("envId", "")).strip()
        action_mode = str(payload.get("actionMode", "simple")).strip().lower()
        max_steps = int(payload.get("maxSteps", 2400))
        stream_fps = int(payload.get("streamFps", DEFAULT_STREAM_FPS))
        seed = int(payload.get("seed", 42))

        if not model_path:
            return jsonify({"error": "modelPath is required"}), 400
        if not env_id:
            return jsonify({"error": "envId is required"}), 400
        if action_mode not in action_mode_names():
            return jsonify({"error": f"Invalid actionMode: {action_mode}"}), 400

        cfg = SimulationConfig(
            model_path=model_path,
            env_id=env_id,
            action_mode=action_mode,
            max_steps=max_steps,
            seed=seed,
            stream_fps=stream_fps,
        )

        try:
            state = manager.start(cfg)
            return jsonify(
                {
                    "runId": state.run_id,
                    "status": state.status,
                    "message": state.message,
                }
            )
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.post("/api/simulations/stop")
    def stop_simulation() -> Any:
        manager.stop()
        return jsonify({"ok": True, "message": "Stop signal sent"})

    @app.get("/api/simulations/state")
    def simulation_state() -> Any:
        return jsonify(
            {
                "runId": manager.state.run_id,
                "status": manager.state.status,
                "message": manager.state.message,
                "steps": manager.state.steps,
                "cumulativeReward": manager.state.cumulative_reward,
                "latestMetrics": manager.state.latest_metrics,
                "running": manager.is_running(),
            }
        )

    return app, socketio, manager


app, socketio, simulation_manager = create_app()


if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000)
