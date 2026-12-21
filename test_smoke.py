"""End-to-end smoke test & RTX 4070 training speed benchmark for Tetris Raw-Grid CNN-DQN."""

import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.agent import TetrisDQNTrainer
from backend.model import TetrisAfterstateCNN
from backend.tetris import BOARD_HEIGHT, BOARD_WIDTH, FULL_ROW_MASK, RewardConfig, TetrisEnv


def test_tetris_engine():
    env = TetrisEnv(reward_config=RewardConfig(survive=1.0, nes_scale=1.0, game_over=-200.0), seed=123)
    # Verify bitboard & color_grid stay in sync over a full random game
    steps = 0
    while not env.done and steps < 200:
        cands = env.get_candidates()
        if not cands:
            _, pen, done, _ = env.trigger_game_over()
            assert done is True
            assert pen == -200.0
            break
        cand = cands[steps % len(cands)]
        env.step_candidate(cand)
        steps += 1
        # Check bitboard == color_grid occupancy
        for r in range(BOARD_HEIGHT):
            for c in range(BOARD_WIDTH):
                bit = (env.rows[r] >> c) & 1
                col = 1 if env.color_grid[r][c] > 0 else 0
                assert bit == col, f"Mismatch at ({r},{c}): bit={bit}, col={col}"

    # Verify official NES 4-line Tetris reward (1 + 1200 = 1201) and nes_score=1200
    env.reset(seed=1)
    # Fill bottom 4 rows leaving only col 0 empty, then drop vertical I-piece in col 0
    for r in range(16, 20):
        env.rows[r] = FULL_ROW_MASK ^ 1  # bits 1..9 filled, bit 0 empty
        for c in range(1, 10):
            env.color_grid[r][c] = 2
    env.current_piece = 0  # I-piece
    cands = env.get_candidates()
    tetris_cands = [c for c in cands if c.lines_cleared == 4]
    assert len(tetris_cands) == 1, f"Expected 1 Tetris clear candidate, got {len(tetris_cands)}"
    assert tetris_cands[0].reward == 1201.0
    env.step_candidate(tetris_cands[0])
    assert env.nes_score == 1200 and env.line_clears == [0, 0, 0, 1]
    assert all(r == 0 for r in env.rows)
    assert all(cell == 0 for row in env.color_grid for cell in row)
    print("[OK] Tetris bitboard + color_grid + quadratic rewards verified.")


def test_model_and_gpu_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TetrisAfterstateCNN().to(device)
    x = torch.zeros((32, 1, 20, 10), device=device)
    v, hm = model.forward_with_heatmap(x)
    assert v.shape == (32,)
    assert hm.shape == (32, 20, 10)
    params = sum(p.numel() for p in model.parameters())
    print(f"[OK] TetrisAfterstateCNN on {device} ({params:,} params).")

    with tempfile.TemporaryDirectory() as tmp:
        trainer = TetrisDQNTrainer(checkpoint_dir=Path(tmp))
        trainer.hp.min_buffer_size = 512  # warm up quickly for smoke test
        t0 = time.perf_counter()
        ticks = 0
        while time.perf_counter() - t0 < 5.0:
            trainer.train_one_tick()
            ticks += 1
        dt = time.perf_counter() - t0
        st = trainer.get_status()
        assert np.isfinite(st["loss"]), f"Non-finite loss: {st['loss']}"
        assert st["total_updates"] > 0
        assert st["total_episodes"] > 0
        print(
            f"[OK] 5s GPU Turbo Benchmark: {ticks} ticks | {st['total_steps']} env steps "
            f"({st['total_steps']/dt:.0f} steps/s) | {st['total_episodes']} episodes | "
            f"{st['total_updates']} grad updates | loss={st['loss']:.3f}"
        )


def test_api_and_websockets():
    from backend.server import app

    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200 and "Tetris" in r.text

    r = client.get("/api/meta")
    assert r.status_code == 200
    meta = r.json()
    assert len(meta["pieces"]) == 7
    assert any(c["id"] == "baseline_random" for c in meta["checkpoints"])

    # Test showcase WS
    with client.websocket_connect("/ws/showcase") as ws:
        ws.send_json({"action": "start", "model_id": "baseline_random", "seed": 42})
        dec = ws.receive_json()
        assert dec["type"] == "decision"
        assert dec["chosen"] is not None
        assert len(dec["heatmap"]) == 20
        ws.send_json({"action": "next"})
        dec2 = ws.receive_json()
        assert dec2["pieces"] == 2

    # Test arena WS
    with client.websocket_connect("/ws/arena") as ws:
        ws.send_json({
            "action": "start",
            "models": ["baseline_random", "__live__"],
            "seed": 42,
            "speed_ms": 20,
        })
        st = ws.receive_json()
        assert st["type"] == "arena_state"
        assert len(st["agents"]) == 2

    print("[OK] FastAPI routes & WebSockets (/ws/showcase, /ws/arena) verified.")


if __name__ == "__main__":
    test_tetris_engine()
    test_model_and_gpu_training()
    test_api_and_websockets()
    print("\nALL TESTS PASSED!")
