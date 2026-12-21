from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import TetrisDQNTrainer
from .tetris import TetrisEnv, get_piece_metadata

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

app = FastAPI(title="Tetris Raw-Grid CNN-DQN Studio")
trainer = TetrisDQNTrainer(checkpoint_dir=CHECKPOINT_DIR)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class ConfigUpdate(BaseModel):
    reward_mode: Optional[str] = None
    survive: Optional[float] = None
    nes_scale: Optional[float] = None
    game_over: Optional[float] = None
    hole_shaping: Optional[float] = None
    lr: Optional[float] = None
    gamma: Optional[float] = None
    eps_decay_steps: Optional[int] = None
    speed_mode: Optional[str] = None


class SaveCheckpointRequest(BaseModel):
    label: Optional[str] = None


class LoadCheckpointRequest(BaseModel):
    id: str


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/meta")
async def get_meta():
    return {
        "pieces": get_piece_metadata(),
        "status": trainer.get_status(),
        "checkpoints": trainer.list_checkpoints(),
    }


@app.post("/api/train/start")
async def train_start():
    trainer.start()
    return trainer.get_status()


@app.post("/api/train/pause")
async def train_pause():
    trainer.pause()
    return trainer.get_status()


@app.post("/api/train/reset")
async def train_reset():
    return trainer.reset_training()


@app.post("/api/train/config")
async def train_config(cfg: ConfigUpdate):
    return trainer.update_config(**cfg.model_dump())


@app.get("/api/checkpoints")
async def list_checkpoints():
    return {"checkpoints": trainer.list_checkpoints()}


@app.post("/api/checkpoints/save")
async def save_checkpoint(req: SaveCheckpointRequest):
    meta = trainer.save_checkpoint(label=req.label, tag="manual")
    return {"checkpoint": meta, "checkpoints": trainer.list_checkpoints()}


@app.post("/api/checkpoints/load")
async def load_checkpoint(req: LoadCheckpointRequest):
    ok, msg = trainer.load_checkpoint_into_trainer(req.id)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "status": trainer.get_status()}


@app.delete("/api/checkpoints/{ckpt_id}")
async def delete_checkpoint(ckpt_id: str):
    if ckpt_id == "baseline_random":
        raise HTTPException(status_code=400, detail="Cannot delete random baseline")
    filepath = CHECKPOINT_DIR / f"{ckpt_id}.pt"
    if filepath.exists():
        filepath.unlink()
    items = [x for x in trainer._load_index() if x["id"] != ckpt_id]
    trainer._save_index(items)
    trainer._eval_cache.pop(ckpt_id, None)
    return {"checkpoints": trainer.list_checkpoints()}


@app.websocket("/ws/train")
async def ws_train(websocket: WebSocket):
    await websocket.accept()
    last_ckpt_count = -1
    try:
        while True:
            snap = trainer.get_live_snapshot(max_boards=12)
            ckpts = trainer.list_checkpoints()
            if len(ckpts) != last_ckpt_count:
                snap["checkpoints"] = ckpts
                last_ckpt_count = len(ckpts)
            await websocket.send_json(snap)
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.websocket("/ws/arena")
async def ws_arena(websocket: WebSocket):
    """Compare up to 4 checkpoints head-to-head on the exact same piece seed."""
    await websocket.accept()
    envs: List[TetrisEnv] = []
    models = []
    model_ids: List[str] = []
    model_labels: List[str] = []
    running = False
    speed_ms = 140
    seed = 42
    lookahead = False

    def setup_arena(ids: List[str], new_seed: int):
        nonlocal envs, models, model_ids, model_labels, seed
        seed = new_seed
        ckpt_map = {c["id"]: c["label"] for c in trainer.list_checkpoints()}
        ckpt_map["__live__"] = f"Modelo Actual en Vivo (Ep {trainer.total_episodes})"

        envs = []
        models = []
        model_ids = []
        model_labels = []
        for mid in ids[:4]:
            try:
                m = trainer.get_eval_model(mid)
            except FileNotFoundError:
                continue
            envs.append(TetrisEnv(reward_config=trainer.reward_config, seed=seed))
            models.append(m)
            model_ids.append(mid)
            model_labels.append(ckpt_map.get(mid, mid))

    async def send_arena_state():
        payload = {
            "type": "arena_state",
            "seed": seed,
            "running": running,
            "speed_ms": speed_ms,
            "agents": [
                {
                    "model_id": mid,
                    "label": lbl,
                    "state": env.get_render_state(),
                }
                for mid, lbl, env in zip(model_ids, model_labels, envs)
            ],
        }
        await websocket.send_json(payload)

    try:
        while True:
            # Drain any pending client commands without blocking the step loop
            timeout = (speed_ms / 1000.0) if (running and envs) else 0.2
            try:
                msg = await asyncio.wait_for(websocket.receive_json(), timeout=timeout)
                action = msg.get("action")
                if action == "start":
                    ids = msg.get("models", [])
                    new_seed = msg.get("seed")
                    if new_seed is None:
                        new_seed = random.randint(1, 999999)
                    speed_ms = max(15, min(1000, int(msg.get("speed_ms", speed_ms))))
                    lookahead = bool(msg.get("lookahead", lookahead))
                    setup_arena(ids, int(new_seed))
                    running = True
                    await send_arena_state()
                elif action == "lookahead":
                    lookahead = bool(msg.get("lookahead", False))
                elif action == "pause":
                    running = False
                    await send_arena_state()
                elif action == "resume":
                    running = True
                    await send_arena_state()
                elif action == "speed":
                    speed_ms = max(15, min(1000, int(msg.get("speed_ms", 140))))
                elif action == "restart":
                    new_seed = msg.get("seed")
                    if new_seed is None:
                        new_seed = random.randint(1, 999999)
                    setup_arena(model_ids, int(new_seed))
                    running = True
                    await send_arena_state()
                continue
            except asyncio.TimeoutError:
                pass

            if running and envs:
                any_alive = False
                for env, model in zip(envs, models):
                    if env.done:
                        continue
                    cands = env.get_candidates()
                    if not cands:
                        env.trigger_game_over()
                    else:
                        best_idx, _, _ = trainer.evaluate_candidates(
                            model, cands, next_piece_id=env.next_piece, lookahead=lookahead
                        )
                        env.step_candidate(cands[best_idx])
                        any_alive = True
                if not any_alive:
                    running = False
                await send_arena_state()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.websocket("/ws/showcase")
async def ws_showcase(websocket: WebSocket):
    """
    Request-driven showcase mode for smooth 60fps normal-speed animation + X-Ray thoughts.
    Frontend asks for {"action": "start", "model_id": ...} then {"action": "next"} after each piece lands.
    """
    await websocket.accept()
    env: Optional[TetrisEnv] = None
    model = None
    model_id = ""
    model_label = ""
    lookahead = False

    def compute_next_decision() -> dict:
        assert env is not None and model is not None
        if env.done:
            return {
                "type": "decision",
                "done": True,
                "model_id": model_id,
                "model_label": model_label,
                "board_before": env.color_grid,
                "board_after": env.color_grid,
                "score": round(env.score, 1),
                "nes_score": env.nes_score,
                "line_clears": list(env.line_clears),
                "lines": env.lines,
                "pieces": env.pieces_placed,
            }

        board_before = [row[:] for row in env.color_grid]
        piece_id = env.current_piece
        next_piece = env.next_piece
        cands = env.get_candidates()

        if not cands:
            env.trigger_game_over()
            return {
                "type": "decision",
                "done": True,
                "model_id": model_id,
                "model_label": model_label,
                "piece_id": piece_id,
                "next_piece": next_piece,
                "board_before": board_before,
                "board_after": [row[:] for row in env.color_grid],
                "score": round(env.score, 1),
                "nes_score": env.nes_score,
                "line_clears": list(env.line_clears),
                "lines": env.lines,
                "pieces": env.pieces_placed,
                "chosen": None,
                "top_candidates": [],
                "heatmap": None,
            }

        best_idx, scored, heatmap = trainer.evaluate_candidates(
            model, cands, next_piece_id=next_piece, with_heatmap=True, lookahead=lookahead
        )
        chosen_cand = cands[best_idx]
        chosen_info = scored[best_idx]

        # Identify which row indices will be cleared for the flash animation
        from .tetris import FULL_ROW_MASK, PIECE_ROTATIONS

        rot = PIECE_ROTATIONS[piece_id][chosen_cand.rot_idx]
        cleared_rows = []
        for r_idx in range(20):
            mask = env.rows[r_idx]
            if chosen_cand.landing_y <= r_idx < chosen_cand.landing_y + rot.height:
                mask |= rot.shifted_masks[chosen_cand.x][r_idx - chosen_cand.landing_y]
            if mask == FULL_ROW_MASK:
                cleared_rows.append(r_idx)

        env.step_candidate(chosen_cand)
        top5 = sorted(scored, key=lambda item: item["q_value"], reverse=True)[:5]

        return {
            "type": "decision",
            "done": False,
            "model_id": model_id,
            "model_label": model_label,
            "piece_id": piece_id,
            "next_piece": next_piece,
            "board_before": board_before,
            "board_after": [row[:] for row in env.color_grid],
            "cleared_rows": cleared_rows,
            "chosen": chosen_info,
            "top_candidates": top5,
            "heatmap": heatmap,
            "score": round(env.score, 1),
            "nes_score": env.nes_score,
            "line_clears": list(env.line_clears),
            "lines": env.lines,
            "pieces": env.pieces_placed,
        }

    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action")
            if action == "start":
                model_id = msg.get("model_id", "__live__")
                seed = msg.get("seed")
                lookahead = bool(msg.get("lookahead", lookahead))
                ckpt_map = {c["id"]: c["label"] for c in trainer.list_checkpoints()}
                ckpt_map["__live__"] = f"Modelo Actual en Vivo (Ep {trainer.total_episodes})"
                model_label = ckpt_map.get(model_id, model_id)
                try:
                    model = trainer.get_eval_model(model_id)
                except FileNotFoundError:
                    await websocket.send_json({"type": "error", "message": "Modelo no encontrado"})
                    continue
                env = TetrisEnv(reward_config=trainer.reward_config, seed=seed)
                await websocket.send_json(compute_next_decision())
            elif action == "lookahead":
                lookahead = bool(msg.get("lookahead", False))
            elif action == "next":
                if env is not None and model is not None:
                    await websocket.send_json(compute_next_decision())
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
