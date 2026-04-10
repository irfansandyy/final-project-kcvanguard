"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { io, Socket } from "socket.io-client";

import { API_BASE, fetchMeta, startSimulation, stopSimulation } from "@/lib/api";

type Point = {
  step: number;
  reward: number;
  cumulativeReward: number;
  xPos: number;
  score: number;
  timer: number;
};

type SimulationUpdate = {
  runId: string;
  step: number;
  done: boolean;
  reward: number;
  cumulativeReward: number;
  metrics: {
    x_pos: number;
    score: number;
    timer: number;
    lives: number;
  };
  frameBase64: string;
};

const MAX_POINTS = 80;

export default function DashboardPage() {
  const [levels, setLevels] = useState<string[]>([]);
  const [models, setModels] = useState<string[]>([]);
  const [actionModes, setActionModes] = useState<string[]>([]);

  const [selectedLevel, setSelectedLevel] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedActionMode, setSelectedActionMode] = useState("simple");

  const [maxSteps, setMaxSteps] = useState(1800);
  const [streamFps, setStreamFps] = useState(12);
  const [seed, setSeed] = useState(42);

  const [runId, setRunId] = useState("");
  const [status, setStatus] = useState("idle");
  const [message, setMessage] = useState("Waiting for a run.");
  const [isBusy, setIsBusy] = useState(false);

  const [hasFrame, setHasFrame] = useState(false);
  const [latest, setLatest] = useState<Point | null>(null);
  const [history, setHistory] = useState<Point[]>([]);

  const [error, setError] = useState("");
  const frameImgRef = useRef<HTMLImageElement | null>(null);
  const hasFrameRef = useRef(false);

  useEffect(() => {
    let socket: Socket | null = null;
    let mounted = true;

    async function bootstrap() {
      try {
        const meta = await fetchMeta();
        if (!mounted) {
          return;
        }

        setLevels(meta.levels);
        setModels(meta.models);
        setActionModes(meta.actionModes);

        setSelectedLevel(meta.levels[0] ?? "");
        setSelectedModel(meta.models[0] ?? "");
        setSelectedActionMode(meta.actionModes.includes("simple") ? "simple" : meta.actionModes[0] ?? "full");

        setStatus(meta.state?.status ?? "idle");
        setMessage(meta.state?.message ?? "Ready");

        socket = io(`${API_BASE}/sim`, {
          transports: ["websocket"],
        });

        socket.on("simulation_update", (payload: SimulationUpdate) => {
          if (frameImgRef.current) {
            frameImgRef.current.src = `data:image/jpeg;base64,${payload.frameBase64}`;
          }
          if (!hasFrameRef.current) {
            hasFrameRef.current = true;
            setHasFrame(true);
          }
          setRunId(payload.runId);
          setStatus(payload.done ? "completed" : "running");
          setMessage(payload.done ? "Simulation finished." : "Simulation running.");

          const point: Point = {
            step: payload.step,
            reward: payload.reward,
            cumulativeReward: payload.cumulativeReward,
            xPos: payload.metrics.x_pos,
            score: payload.metrics.score,
            timer: payload.metrics.timer,
          };

          setLatest(point);
          setHistory((prev) => [...prev.slice(-(MAX_POINTS - 1)), point]);
        });

        socket.on("simulation_complete", () => {
          setStatus("completed");
          setMessage("Simulation completed.");
          setIsBusy(false);
        });

        socket.on("simulation_error", (payload: { runId: string; message: string }) => {
          setStatus("error");
          setMessage("Simulation error");
          setError(payload.message);
          setIsBusy(false);
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to initialize dashboard");
      }
    }

    bootstrap();

    return () => {
      mounted = false;
      if (socket) {
        socket.disconnect();
      }
    };
  }, []);

  async function handleStart(event: FormEvent) {
    event.preventDefault();
    setError("");
    setIsBusy(true);
    setStatus("starting");
    setMessage("Starting simulation...");
    setHistory([]);
    hasFrameRef.current = false;
    setHasFrame(false);
    if (frameImgRef.current) {
      frameImgRef.current.removeAttribute("src");
    }

    try {
      const started = await startSimulation({
        modelPath: selectedModel,
        envId: selectedLevel,
        actionMode: selectedActionMode,
        maxSteps,
        streamFps,
        seed,
      });
      setRunId(started.runId);
      setStatus("running");
      setMessage("Simulation running.");
    } catch (err) {
      setStatus("error");
      setMessage("Could not start simulation.");
      setError(err instanceof Error ? err.message : "Unknown start error");
      setIsBusy(false);
    }
  }

  async function handleStop() {
    try {
      await stopSimulation();
      setStatus("stopping");
      setMessage("Stop signal sent.");
      setIsBusy(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop simulation");
    }
  }

  const sparkline = useMemo(() => {
    if (history.length === 0) {
      return [];
    }

    const values = history.map((h) => h.cumulativeReward);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const spread = max - min || 1;

    return history.map((h) => {
      const normalized = ((h.cumulativeReward - min) / spread) * 100;
      return Math.max(4, normalized);
    });
  }, [history]);

  return (
    <main className="page">
      <div className="ambient" />
      <header className="title-wrap">
        <p className="eyebrow">Gym Super Mario Bros Inference</p>
        <h1>Unified Mario Dashboard</h1>
        <p className="subtitle">Load a .pt model, choose level, run real-time simulation, and inspect telemetry in one place.</p>
      </header>

      <section className="grid">
        <form className="panel controls" onSubmit={handleStart}>
          <h2>Run Controls</h2>

          <label>
            Model (.pt/.pth)
            <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)} required>
              {models.map((m) => (
                <option value={m} key={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>

          <label>
            Level (gym_super_mario_bros)
            <select value={selectedLevel} onChange={(e) => setSelectedLevel(e.target.value)} required>
              {levels.map((l) => (
                <option value={l} key={l}>
                  {l}
                </option>
              ))}
            </select>
          </label>

          <label>
            Action Mode
            <select value={selectedActionMode} onChange={(e) => setSelectedActionMode(e.target.value)} required>
              {actionModes.map((mode) => (
                <option value={mode} key={mode}>
                  {mode}
                </option>
              ))}
            </select>
          </label>

          <label>
            Max Steps
            <input
              type="number"
              min={100}
              max={10000}
              value={maxSteps}
              onChange={(e) => setMaxSteps(Number(e.target.value))}
              required
            />
          </label>

          <label>
            Stream FPS
            <input
              type="number"
              min={1}
              max={60}
              value={streamFps}
              onChange={(e) => setStreamFps(Number(e.target.value))}
              required
            />
          </label>

          <label>
            Seed
            <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} required />
          </label>

          <div className="actions">
            <button type="submit" disabled={isBusy || !selectedModel || !selectedLevel}>
              {isBusy ? "Running..." : "Start Simulation"}
            </button>
            <button type="button" className="secondary" onClick={handleStop}>
              Stop
            </button>
          </div>

          <p className={`status ${status}`}>Status: {status}</p>
          <p className="message">{message}</p>
          {runId ? <p className="runid">Run ID: {runId}</p> : null}
          {error ? <p className="error">{error}</p> : null}
        </form>

        <section className="panel video">
          <h2>Live Simulation</h2>
          <div className="screen">
            <img
              ref={frameImgRef}
              alt="Live Mario simulation"
              className={`stream-frame ${hasFrame ? "visible" : "hidden"}`}
              loading="eager"
              decoding="async"
            />
            {!hasFrame ? (
              <p>No stream yet. Start a simulation to view real-time gameplay.</p>
            ) : null}
          </div>
        </section>

        <section className="panel metrics">
          <h2>Telemetry</h2>
          <div className="metric-grid">
            <article>
              <span>Step</span>
              <strong>{latest?.step ?? 0}</strong>
            </article>
            <article>
              <span>Reward</span>
              <strong>{latest?.reward?.toFixed(3) ?? "0.000"}</strong>
            </article>
            <article>
              <span>Cumulative Reward</span>
              <strong>{latest?.cumulativeReward?.toFixed(3) ?? "0.000"}</strong>
            </article>
            <article>
              <span>X Position</span>
              <strong>{latest?.xPos?.toFixed(1) ?? "0.0"}</strong>
            </article>
            <article>
              <span>Score</span>
              <strong>{latest?.score?.toFixed(0) ?? "0"}</strong>
            </article>
            <article>
              <span>Timer</span>
              <strong>{latest?.timer?.toFixed(0) ?? "0"}</strong>
            </article>
          </div>

          <div className="sparkline" aria-label="Cumulative reward trend">
            {sparkline.map((height, index) => (
              <span key={`${index}-${height}`} style={{ height: `${height}%` }} />
            ))}
          </div>
        </section>
      </section>
    </main>
  );
}
