# Flask Backend (Inference + Simulation Stream)

## Install

From project root:

```bash
source .venv/bin/activate
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

## Run

```bash
python backend/app.py
```

The API starts on `http://127.0.0.1:5000`.

## Main Endpoints

- `GET /api/meta`: available levels, action modes, discovered models
- `POST /api/simulations/start`: start model inference simulation
- `POST /api/simulations/stop`: stop current simulation
- `GET /api/simulations/state`: current simulation state

Realtime updates are streamed over Socket.IO namespace `/sim` with events:

- `simulation_update`
- `simulation_complete`
- `simulation_error`
