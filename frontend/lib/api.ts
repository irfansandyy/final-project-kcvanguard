export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:5000";

export type MetaResponse = {
  levels: string[];
  actionModes: string[];
  models: string[];
  running: boolean;
  state: {
    runId: string;
    status: string;
    message: string;
    steps: number;
    cumulativeReward: number;
    latestMetrics: Record<string, number>;
  };
};

export type StartSimulationPayload = {
  modelPath: string;
  envId: string;
  actionMode: string;
  maxSteps: number;
  streamFps: number;
  seed: number;
};

export async function fetchMeta(): Promise<MetaResponse> {
  const response = await fetch(`${API_BASE}/api/meta`, {
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch metadata (${response.status})`);
  }
  return (await response.json()) as MetaResponse;
}

export async function startSimulation(payload: StartSimulationPayload): Promise<{ runId: string }> {
  const response = await fetch(`${API_BASE}/api/simulations/start`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const json = (await response.json()) as { error?: string };
    throw new Error(json.error ?? `Failed to start simulation (${response.status})`);
  }

  return (await response.json()) as { runId: string };
}

export async function stopSimulation(): Promise<void> {
  const response = await fetch(`${API_BASE}/api/simulations/stop`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(`Failed to stop simulation (${response.status})`);
  }
}
