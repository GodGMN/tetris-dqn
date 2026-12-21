# Tetris DQN Studio

A PyTorch (CUDA) **Twin-Critic Afterstate CNN-DQN** that learns to play Tetris from a **raw `10×20` binary grid** (zero hand-crafted board heuristics required), paired with a minimalist real-time Web UI for live GPU training, head-to-head model duels, and 60fps exhibition play with CNN attention heatmaps.

## Results (trained on a single RTX 4070)

| Metric | Trained v3 Model (`2.08M params`, `8 MB`) |
| :--- | :--- |
| **Best NES Score** | **2,570,800** *(exceeds NES maxout 999,999)* |
| **Best Single Game** | **9,267 lines** |
| **Greedy Average** | **~3,480 lines · ~936,000 NES pts** |
| **Tetris (4-line) Rate** | **88%–93%** |

Three pretrained checkpoints are included in `checkpoints/` so you can compare them side-by-side right out of the box:
1. `baseline_random.pt` — Episode 0 untrained baseline
2. `best_model_v2.pt` — v2 model (blind to next piece, pure 10×20 raw grid)
3. `v3_ep_35773_1797886783.pt` — v3 God Model (sees next piece + Solo Tetris + Potential-Based Shaping)

## How it works

- **Raw-Grid Afterstate CNN (`backend/model.py`):**
  - Takes the post-placement binary board `(1, 20, 10)` + upcoming piece ID (`0..6` embedding).
  - Parallel learned feature branches: `3×3` 2D conv stack + `1×10` horizontal row conv + `20×1` vertical column conv + `LayerNorm` MLP head.
  - **Clipped Double-Q (Twin Critics):** two independent critics (`1.04M` params each, `2.08M` total). Inference averages `0.5·(V1 + V2)`; TD targets use `min(V1_tgt, V2_tgt)` to eliminate maximization overestimation.
- **Anti-Collapse RL Setup (`backend/agent.py`):**
  - `16` parallel bitboard environments evaluated in one GPU batch (~1,350 steps/s on RTX 4070): `4` pure-greedy champions (`ε = 0`), `8` decaying explorers, and `4` permanent explorers (`ε = 12%–50%`) to prevent catastrophic forgetting.
  - `8×` replay ratio (`1` update of batch `128` per `16` env steps) over a `250k` compact `uint16` bitboard Replay Buffer.
  - Live-recalculated rewards (`NES 40/100/300/1200` or `Solo Tetris 0/0/0/1200`) + optional **Potential-Based Reward Shaping** (`F(s, s') = γ·Φ(s') − Φ(s)` on bitmask hole counts) + **2-Ply Expectimax Lookahead** at play time.

## Quickstart

### Run locally with GPU (recommended)
```bash
uv sync
uv run uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

### Run with Docker Compose
```bash
docker compose up -d --build
# Or with NVIDIA Container Toolkit for GPU inside Docker:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Open **`http://127.0.0.1:8000`** in your browser:
- **Entrenar:** Watch 8 parallel boards train live, tune rewards/γ/shaping on the fly, and save checkpoints.
- **Comparar:** Race up to 4 checkpoints head-to-head on the exact same piece seed.
- **Jugar:** Watch any model play at `0.5x–Max` speed with smooth 60fps animation, `2-Ply` lookahead, and live CNN activation heatmaps.
