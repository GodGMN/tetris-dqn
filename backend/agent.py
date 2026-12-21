from __future__ import annotations

import copy
import json
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    TetrisAfterstateCNN,
    TwinAfterstateNet,
    TwinAfterstateNextPieceNet,
)
from .tetris import (
    BOARD_HEIGHT,
    NES_LINE_POINTS,
    TETRIS_ONLY_POINTS,
    CandidatePlacement,
    RewardConfig,
    TetrisEnv,
    board_rows_to_tensor,
    count_holes,
    enumerate_candidates_from_rows,
)

ZERO_ROWS = (0,) * BOARD_HEIGHT
NES_POINTS_NP = np.array(NES_LINE_POINTS, dtype=np.float32)
TETRIS_ONLY_NP = np.array(TETRIS_ONLY_POINTS, dtype=np.float32)


class ReplayBuffer:
    """
    Compact bitboard replay buffer storing:
      (s'_t, p_{t+1}, lines_cleared, done, s'_{t+1}, p_{t+2})
    Storing raw lines_cleared lets live reward slider changes re-price the entire buffer
    immediately without stale reward contradictions.
    """

    def __init__(self, capacity: int = 250_000) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, BOARD_HEIGHT), dtype=np.uint16)
        self.next_pieces = np.zeros(capacity, dtype=np.uint8)
        self.next_states = np.zeros((capacity, BOARD_HEIGHT), dtype=np.uint16)
        self.next_next_pieces = np.zeros(capacity, dtype=np.uint8)
        self.lines_cleared = np.zeros(capacity, dtype=np.uint8)
        self.holes_s = np.zeros(capacity, dtype=np.uint8)
        self.holes_ns = np.zeros(capacity, dtype=np.uint8)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        state: Tuple[int, ...],
        next_piece: int,
        lines_cleared: int,
        done: bool,
        next_state: Tuple[int, ...],
        next_next_piece: int,
        holes_s: int = 0,
        holes_ns: int = 0,
    ) -> None:
        idx = self.ptr
        self.states[idx] = state
        self.next_pieces[idx] = next_piece
        self.next_states[idx] = next_state
        self.next_next_pieces[idx] = next_next_piece
        self.lines_cleared[idx] = min(lines_cleared, 4)
        self.holes_s[idx] = min(holes_s, 255)
        self.holes_ns[idx] = min(holes_ns, 255)
        self.dones[idx] = 1.0 if done else 0.0
        self.ptr = (idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(
        self, batch_size: int
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.next_pieces[indices],
            self.lines_cleared[indices],
            self.dones[indices],
            self.next_states[indices],
            self.next_next_pieces[indices],
            self.holes_s[indices],
            self.holes_ns[indices],
        )

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0


@dataclass
class HyperParams:
    num_envs: int = 16
    num_greedy_envs: int = 4       # Envs 0..3 play pure greedy (eps=0)
    num_perm_explore_envs: int = 4  # Envs 12..15 keep permanent exploration
    gamma: float = 0.985
    lr: float = 1.5e-4
    lr_min: float = 4e-5
    lr_decay_updates: int = 150_000
    batch_size: int = 128
    updates_per_tick: int = 1       # 128 / 16 = 8x replay ratio
    min_buffer_size: int = 2000
    tau: float = 0.002
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 45_000

    def to_dict(self) -> dict:
        return {
            "num_envs": self.num_envs,
            "num_greedy_envs": self.num_greedy_envs,
            "gamma": self.gamma,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "updates_per_tick": self.updates_per_tick,
            "eps_start": self.eps_start,
            "eps_end": self.eps_end,
            "eps_decay_steps": self.eps_decay_steps,
        }


class TetrisDQNTrainer:
    """
    Vectorized Twin-Critic Afterstate CNN-DQN (v3) with Next-Piece conditioning and
    official NES Tetris scoring (40 / 100 / 300 / 1200).
    Supports loading & comparing legacy v1, v2_twin, and new v3_next checkpoints.
    """

    MILESTONE_EPISODES = {50, 150, 300, 600, 1000, 2000, 4000, 8000, 15000}

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.checkpoint_dir / "index.json"

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.set_float32_matmul_precision("high")

        self.gpu_name = (
            torch.cuda.get_device_name(0)
            if self.device.type == "cuda"
            else "CPU"
        )

        self.reward_config = RewardConfig()
        self.hp = HyperParams()

        self._lock = threading.RLock()
        self._gpu_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.running = False
        self.speed_mode = "fast"

        self.policy_net = TwinAfterstateNextPieceNet().to(self.device)
        self.target_net = TwinAfterstateNextPieceNet().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(), lr=self.hp.lr, weight_decay=1e-4
        )
        self.buffer = ReplayBuffer(capacity=250_000)

        self.envs: List[TetrisEnv] = []
        self.prev_afterstates: List[Tuple[int, ...]] = []

        # Live stats
        self.total_steps = 0
        self.total_updates = 0
        self.total_episodes = 0
        self.best_lines = 0
        self.best_nes_score = 0
        self.best_score = -9999.0
        self.best_avg_nes = 0.0
        self.last_loss = 0.0
        self.steps_per_sec = 0.0

        self.recent_greedy_lines: deque[int] = deque(maxlen=40)
        self.recent_greedy_nes: deque[int] = deque(maxlen=40)
        self.recent_greedy_tetris_pct: deque[float] = deque(maxlen=40)
        self.recent_lines: deque[int] = deque(maxlen=50)
        self.recent_nes: deque[int] = deque(maxlen=50)
        self.recent_scores: deque[float] = deque(maxlen=50)
        self.recent_pieces: deque[int] = deque(maxlen=50)

        self.history: List[dict] = []
        self._saved_milestones: set[int] = set()
        self._last_best_save_steps = -10_000
        self._last_history_steps = 0

        self._eval_cache: Dict[str, Tuple[nn.Module, float]] = {}

        self._init_envs()
        self._ensure_baseline_checkpoint()

    def _init_envs(self) -> None:
        self.envs = [
            TetrisEnv(reward_config=self.reward_config)
            for _ in range(self.hp.num_envs)
        ]
        self.prev_afterstates = [ZERO_ROWS for _ in range(self.hp.num_envs)]

    @property
    def reward_scale(self) -> float:
        """Keep internal neural targets nicely bounded around [-3..+20]."""
        return max(
            200.0,
            200.0 * abs(self.reward_config.nes_scale),
            abs(self.reward_config.game_over) / 3.0,
            abs(self.reward_config.survive) * 20.0,
        )

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.hp.eps_decay_steps))
        return self.hp.eps_end + (self.hp.eps_start - self.hp.eps_end) * math.exp(
            -4.5 * frac
        )

    def _current_lr(self) -> float:
        frac = min(1.0, self.total_updates / max(1, self.hp.lr_decay_updates))
        return self.hp.lr_min + (self.hp.lr - self.hp.lr_min) * (
            0.5 * (1.0 + math.cos(math.pi * frac))
        )

    def _live_greedy_metrics(self) -> Tuple[float, float, float]:
        """
        Blend completed greedy games with any currently-alive greedy envs that have
        already surpassed the completed average — so immortal 1000+ line runs keep
        updating the chart and best-model checkpoints live instead of flatlining!
        """
        num_g = self.hp.num_greedy_envs
        alive_g = self.envs[:num_g]

        base_lines = (
            list(self.recent_greedy_lines)
            if len(self.recent_greedy_lines) >= 4
            else list(self.recent_lines)
        )
        base_nes = (
            list(self.recent_greedy_nes)
            if len(self.recent_greedy_nes) >= 4
            else list(self.recent_nes)
        )

        cur_avg_l = float(np.mean(base_lines)) if base_lines else 0.0
        cur_avg_n = float(np.mean(base_nes)) if base_nes else 0.0

        # Include live greedy boards once they beat the running average (or if no completed games yet)
        lines_samples = list(base_lines)
        nes_samples = list(base_nes)
        tetris_pcts = list(self.recent_greedy_tetris_pct)

        for env in alive_g:
            if env.lines > cur_avg_l or not base_lines:
                lines_samples.append(env.lines)
            if env.nes_score > cur_avg_n or not base_nes:
                nes_samples.append(env.nes_score)
            if env.lines >= 8:
                tetris_pcts.append((4.0 * env.line_clears[3] / env.lines) * 100.0)

        avg_l = float(np.mean(lines_samples)) if lines_samples else 0.0
        avg_n = float(np.mean(nes_samples)) if nes_samples else 0.0
        avg_tp = float(np.mean(tetris_pcts)) if tetris_pcts else 0.0
        return avg_l, avg_n, avg_tp

    def _load_index(self) -> List[dict]:
        if not self.index_path.exists():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return [
                item
                for item in data
                if (self.checkpoint_dir / item["filename"]).exists()
            ]
        except Exception:
            return []

    def _save_index(self, items: List[dict]) -> None:
        self.index_path.write_text(
            json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _ensure_baseline_checkpoint(self) -> None:
        existing = self._load_index()
        if not any(c["id"] == "baseline_random" for c in existing):
            self.save_checkpoint(
                ckpt_id="baseline_random",
                label="Ep 0 · Sin entrenar (Aleatorio)",
                tag="baseline",
            )

    def list_checkpoints(self) -> List[dict]:
        with self._lock:
            items = self._load_index()
            items.sort(
                key=lambda x: (
                    0 if x.get("tag") == "best" else 1,
                    -x.get("created_at", 0),
                )
            )
            return items

    def save_checkpoint(
        self,
        ckpt_id: Optional[str] = None,
        label: Optional[str] = None,
        tag: str = "manual",
    ) -> dict:
        with self._lock:
            ts = int(time.time())
            if ckpt_id is None:
                ckpt_id = f"v3_ep_{self.total_episodes:05d}_{ts}"
            filename = f"{ckpt_id}.pt"
            filepath = self.checkpoint_dir / filename

            avg_lines, avg_nes, tetris_pct = self._live_greedy_metrics()
            avg_score = (
                float(np.mean(self.recent_scores)) if self.recent_scores else 0.0
            )
            if label is None:
                label = f"v3 Ep {self.total_episodes} · {int(avg_nes):,} pts ({avg_lines:.0f}L)"

            with self._gpu_lock:
                state_cpu = {
                    k: v.detach().cpu()
                    for k, v in self.policy_net.state_dict().items()
                }

            payload = {
                "arch": "v3_next",
                "state_dict": state_cpu,
                "reward_scale": self.reward_scale,
                "episodes": self.total_episodes,
                "steps": self.total_steps,
                "best_lines": self.best_lines,
                "best_nes_score": self.best_nes_score,
                "avg_lines": round(avg_lines, 2),
                "avg_nes_score": round(avg_nes, 1),
                "tetris_pct": round(tetris_pct, 1),
                "avg_score": round(avg_score, 1),
                "reward_config": self.reward_config.to_dict(),
            }
            torch.save(payload, filepath)
            self._eval_cache.pop(ckpt_id, None)

            meta = {
                "id": ckpt_id,
                "filename": filename,
                "label": label,
                "tag": tag,
                "arch": "v3_next",
                "episodes": self.total_episodes,
                "steps": self.total_steps,
                "best_lines": self.best_lines,
                "best_nes_score": self.best_nes_score,
                "avg_lines": round(avg_lines, 2),
                "avg_nes_score": round(avg_nes, 1),
                "tetris_pct": round(tetris_pct, 1),
                "avg_score": round(avg_score, 1),
                "created_at": ts,
            }
            items = [x for x in self._load_index() if x["id"] != ckpt_id]
            items.append(meta)
            self._save_index(items)
            return meta

    def load_checkpoint_into_trainer(self, ckpt_id: str) -> Tuple[bool, str]:
        filepath = self.checkpoint_dir / f"{ckpt_id}.pt"
        if not filepath.exists():
            return False, "Checkpoint no encontrado"
        payload = torch.load(filepath, map_location=self.device, weights_only=True)
        arch = payload.get("arch", "v1")
        if arch != "v3_next":
            return (
                False,
                f"Este checkpoint es arquitectura '{arch}' (sin siguiente pieza): puedes usarlo en Comparar o Jugar, pero para continuar entrenando usa checkpoints v3.",
            )
        with self._lock:
            with self._gpu_lock:
                self.policy_net.load_state_dict(payload["state_dict"])
                self.target_net.load_state_dict(payload["state_dict"])
                self.optimizer = torch.optim.AdamW(
                    self.policy_net.parameters(), lr=self.hp.lr, weight_decay=1e-4
                )
            self.total_episodes = int(payload.get("episodes", self.total_episodes))
            self.total_steps = int(payload.get("steps", self.total_steps))
            self.best_lines = int(payload.get("best_lines", self.best_lines))
            self.best_nes_score = int(payload.get("best_nes_score", self.best_nes_score))
            self.best_avg_nes = float(payload.get("avg_nes_score", 0.0))
            return True, "ok"

    def get_eval_model(self, ckpt_id: str) -> Tuple[nn.Module, float]:
        """Return (eval_model, reward_scale) — supports v1, v2_twin, and v3_next checkpoints."""
        if ckpt_id == "__live__":
            with self._gpu_lock:
                clone = TwinAfterstateNextPieceNet().to(self.device)
                clone.load_state_dict(copy.deepcopy(self.policy_net.state_dict()))
                clone.eval()
                return clone, self.reward_scale

        with self._lock:
            if ckpt_id in self._eval_cache:
                return self._eval_cache[ckpt_id]

            filepath = self.checkpoint_dir / f"{ckpt_id}.pt"
            if not filepath.exists():
                raise FileNotFoundError(f"Checkpoint '{ckpt_id}' not found")
            payload = torch.load(filepath, map_location=self.device, weights_only=True)
            arch = payload.get("arch", "v1")
            if arch == "v3_next":
                model: nn.Module = TwinAfterstateNextPieceNet().to(self.device)
                r_scale = float(payload.get("reward_scale", 100.0))
            elif arch == "v2_twin":
                model = TwinAfterstateNet().to(self.device)
                r_scale = float(payload.get("reward_scale", 10.0))
            else:
                model = TetrisAfterstateCNN().to(self.device)
                r_scale = 1.0
            model.load_state_dict(payload["state_dict"])
            model.eval()
            self._eval_cache[ckpt_id] = (model, r_scale)
            return model, r_scale

    def evaluate_candidates(
        self,
        model_entry: Tuple[nn.Module, float],
        candidates: List[CandidatePlacement],
        next_piece_id: int = 0,
        gamma: Optional[float] = None,
        with_heatmap: bool = False,
        lookahead: bool = False,
    ) -> Tuple[int, List[dict], Optional[List[List[float]]]]:
        """
        Score all legal placements for a single TetrisEnv using v1, v2, or v3 model.
        When lookahead=True, runs 2-ply expectimax over (current_piece -> next_piece)
        on the top-8 1-ply candidates for sharper Tetris planning and survival!
        """
        if not candidates:
            return -1, [], None
        model, r_scale = model_entry
        g = self.hp.gamma if gamma is None else gamma
        rows_arr = np.asarray([c.after_rows for c in candidates], dtype=np.int32)
        tensor_np = board_rows_to_tensor(rows_arr)
        uses_np = bool(getattr(model, "takes_next_piece", False))

        with self._gpu_lock, torch.no_grad():
            x = torch.from_numpy(tensor_np).to(self.device)
            if uses_np:
                np_t = torch.full(
                    (len(candidates),), next_piece_id, dtype=torch.long, device=self.device
                )
                if with_heatmap:
                    vals, heatmaps = model.forward_with_heatmap(x, np_t)
                    vals_np = vals.cpu().numpy()
                    hm_np = heatmaps.cpu().numpy()
                else:
                    vals_np = model(x, np_t).cpu().numpy()
                    hm_np = None
            else:
                if with_heatmap:
                    vals, heatmaps = model.forward_with_heatmap(x)
                    vals_np = vals.cpu().numpy()
                    hm_np = heatmaps.cpu().numpy()
                else:
                    vals_np = model(x).cpu().numpy()
                    hm_np = None

        scored = []
        best_idx = 0
        best_q = -1e18
        for idx, cand in enumerate(candidates):
            v = float(vals_np[idx]) * r_scale
            q = float(cand.reward + g * v)
            if q > best_q:
                best_q = q
                best_idx = idx
            scored.append(
                {
                    "idx": idx,
                    "rot_idx": cand.rot_idx,
                    "x": cand.x,
                    "landing_y": cand.landing_y,
                    "lines_cleared": cand.lines_cleared,
                    "immediate_reward": round(cand.reward, 2),
                    "v_afterstate": round(v, 2),
                    "q_value": round(q, 2),
                }
            )

        if lookahead and len(candidates) > 1:
            # Beam-8 2-ply lookahead using the known next_piece_id!
            top_indices = [
                item["idx"]
                for item in sorted(scored, key=lambda d: d["q_value"], reverse=True)[:8]
            ]
            ply2_rows: List[Tuple[int, ...]] = []
            ply2_meta: List[Tuple[int, List[CandidatePlacement], int, int]] = []
            for idx1 in top_indices:
                c2_list = enumerate_candidates_from_rows(
                    candidates[idx1].after_rows, next_piece_id, self.reward_config
                )
                s0 = len(ply2_rows)
                for c2 in c2_list:
                    ply2_rows.append(c2.after_rows)
                ply2_meta.append((idx1, c2_list, s0, len(ply2_rows)))

            ply2_vals = np.empty(0, dtype=np.float32)
            if ply2_rows:
                p2_arr = np.asarray(ply2_rows, dtype=np.int32)
                p2_tensor = board_rows_to_tensor(p2_arr)
                with self._gpu_lock, torch.no_grad():
                    x2 = torch.from_numpy(p2_tensor).to(self.device)
                    if uses_np:
                        # Exact expectation over all 7 possible p_{t+2} pieces in one batch
                        n2 = x2.shape[0]
                        x2_rep = x2.repeat_interleave(7, dim=0)
                        p_all = torch.arange(7, dtype=torch.long, device=self.device).repeat(n2)
                        v_all = model(x2_rep, p_all).view(n2, 7).mean(dim=1)
                        ply2_vals = v_all.cpu().numpy()
                    else:
                        ply2_vals = model(x2).cpu().numpy()

            best_2ply_idx = top_indices[0]
            best_2ply_q = -1e18
            for idx1, c2_list, s0, s1 in ply2_meta:
                c1 = candidates[idx1]
                if not c2_list:
                    q2 = c1.reward + g * self.reward_config.game_over
                else:
                    sub_v = ply2_vals[s0:s1]
                    max_next = max(
                        c2.reward + g * (float(sub_v[k]) * r_scale)
                        for k, c2 in enumerate(c2_list)
                    )
                    q2 = c1.reward + g * max_next
                scored[idx1]["q_value"] = round(float(q2), 2)
                if q2 > best_2ply_q:
                    best_2ply_q = q2
                    best_2ply_idx = idx1
            best_idx = best_2ply_idx

        best_hm = None
        if hm_np is not None:
            hm = hm_np[best_idx]
            hm_min, hm_max = float(hm.min()), float(hm.max())
            denom = (hm_max - hm_min) if (hm_max - hm_min) > 1e-6 else 1.0
            norm_hm = (hm - hm_min) / denom
            best_hm = [[round(float(v), 3) for v in row] for row in norm_hm]

        return best_idx, scored, best_hm

    def update_config(
        self,
        reward_mode: Optional[str] = None,
        survive: Optional[float] = None,
        nes_scale: Optional[float] = None,
        game_over: Optional[float] = None,
        hole_shaping: Optional[float] = None,
        lr: Optional[float] = None,
        gamma: Optional[float] = None,
        eps_decay_steps: Optional[int] = None,
        speed_mode: Optional[str] = None,
    ) -> dict:
        with self._lock:
            if reward_mode in ("nes", "tetris_only"):
                self.reward_config.reward_mode = reward_mode
            if survive is not None:
                self.reward_config.survive = float(survive)
            if nes_scale is not None:
                self.reward_config.nes_scale = float(nes_scale)
            if game_over is not None:
                self.reward_config.game_over = float(game_over)
            if hole_shaping is not None:
                self.reward_config.hole_shaping = max(0.0, float(hole_shaping))
            if lr is not None:
                self.hp.lr = float(lr)
            if gamma is not None:
                self.hp.gamma = max(0.90, min(0.998, float(gamma)))
            if eps_decay_steps is not None:
                self.hp.eps_decay_steps = max(1000, int(eps_decay_steps))
            if speed_mode in ("watch", "fast", "turbo"):
                self.speed_mode = speed_mode
            return self.get_status()

    def reset_training(self) -> dict:
        was_running = self.running
        self.pause()
        with self._lock:
            with self._gpu_lock:
                self.policy_net = TwinAfterstateNextPieceNet().to(self.device)
                self.target_net = TwinAfterstateNextPieceNet().to(self.device)
                self.target_net.load_state_dict(self.policy_net.state_dict())
                self.target_net.eval()
                self.optimizer = torch.optim.AdamW(
                    self.policy_net.parameters(), lr=self.hp.lr, weight_decay=1e-4
                )
            self.buffer.clear()
            self.total_steps = 0
            self.total_updates = 0
            self.total_episodes = 0
            self.best_lines = 0
            self.best_nes_score = 0
            self.best_score = -9999.0
            self.best_avg_nes = 0.0
            self.last_loss = 0.0
            self.steps_per_sec = 0.0
            self.recent_greedy_lines.clear()
            self.recent_greedy_nes.clear()
            self.recent_greedy_tetris_pct.clear()
            self.recent_lines.clear()
            self.recent_nes.clear()
            self.recent_scores.clear()
            self.recent_pieces.clear()
            self.history.clear()
            self._saved_milestones.clear()
            self._last_best_save_steps = -10_000
            self._last_history_steps = 0
            self._init_envs()
        if was_running:
            self.start()
        return self.get_status()

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self.running = True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._train_loop, name="tetris-dqn-trainer", daemon=True
            )
            self._thread.start()

    def pause(self) -> None:
        with self._lock:
            self.running = False
            self._stop_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def _train_loop(self) -> None:
        sps_window_start = time.perf_counter()
        sps_window_steps = 0

        while not self._stop_event.is_set():
            tick_start = time.perf_counter()
            steps_done = self.train_one_tick()
            sps_window_steps += steps_done

            now = time.perf_counter()
            elapsed = now - sps_window_start
            if elapsed >= 0.5:
                self.steps_per_sec = round(sps_window_steps / elapsed, 1)
                sps_window_start = now
                sps_window_steps = 0

            if self.speed_mode == "watch":
                target_dt = 0.14
                sleep_time = target_dt - (time.perf_counter() - tick_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
            elif self.speed_mode == "fast":
                target_dt = 0.025
                sleep_time = target_dt - (time.perf_counter() - tick_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
            else:
                time.sleep(0.0005)

    def train_one_tick(self) -> int:
        base_eps = self.epsilon
        gamma = self.hp.gamma
        r_scale = self.reward_scale
        hole_w = self.reward_config.hole_shaping
        num_greedy = self.hp.num_greedy_envs
        perm_start = self.hp.num_envs - self.hp.num_perm_explore_envs
        perm_eps_levels = (0.12, 0.22, 0.35, 0.50)

        alive_envs: List[Tuple[int, int, int, List[CandidatePlacement]]] = []
        all_rows: List[Tuple[int, ...]] = []
        all_next_pieces: List[int] = []
        slices: List[Tuple[int, int]] = []
        episodes_finished: List[Tuple[int, int, int, int, float, int]] = []

        with self._lock:
            for i, env in enumerate(self.envs):
                cands = env.get_candidates()
                if not cands:
                    cur_p = env.current_piece
                    h_prev = count_holes(self.prev_afterstates[i])
                    _, _, _, info = env.trigger_game_over()
                    self.buffer.push(
                        self.prev_afterstates[i], cur_p, 0, True, ZERO_ROWS, 0, h_prev, 0
                    )
                    episodes_finished.append(
                        (
                            i,
                            info["total_lines"],
                            info["nes_score"],
                            info["tetrises"],
                            info["score"],
                            info["pieces"],
                        )
                    )
                    env.reset()
                    self.prev_afterstates[i] = ZERO_ROWS
                else:
                    start = len(all_rows)
                    cur_p = env.current_piece
                    nxt_p = env.next_piece
                    for c in cands:
                        all_rows.append(c.after_rows)
                        all_next_pieces.append(nxt_p)
                    slices.append((start, len(all_rows)))
                    alive_envs.append((i, cur_p, nxt_p, cands))

        vals_np = np.empty(0, dtype=np.float32)
        if all_rows:
            rows_arr = np.asarray(all_rows, dtype=np.int32)
            tensor_np = board_rows_to_tensor(rows_arr)
            np_arr = np.asarray(all_next_pieces, dtype=np.int64)
            with self._gpu_lock, torch.no_grad():
                x = torch.from_numpy(tensor_np).to(self.device, non_blocking=True)
                np_t = torch.from_numpy(np_arr).to(self.device, non_blocking=True)
                vals_np = self.policy_net(x, np_t).cpu().numpy()

        steps_this_tick = len(alive_envs) + len(episodes_finished)
        with self._lock:
            for (env_idx, cur_p, nxt_p, cands), (s0, s1) in zip(alive_envs, slices):
                env_vals = vals_np[s0:s1]
                h_prev = count_holes(self.prev_afterstates[env_idx])
                best_k = 0
                best_q = -1e18
                best_h_next = 0
                for k, cand in enumerate(cands):
                    if hole_w > 0.0:
                        h_cand = count_holes(cand.after_rows)
                        shaping = hole_w * (h_prev - gamma * h_cand)
                    else:
                        h_cand = -1
                        shaping = 0.0
                    q = ((cand.reward + shaping) / r_scale) + gamma * float(env_vals[k])
                    if q > best_q:
                        best_q = q
                        best_k = k
                        best_h_next = h_cand

                best_cand = cands[best_k]
                if best_h_next < 0:
                    best_h_next = count_holes(best_cand.after_rows)

                # Exact Bellman transition: (s'_t, p_{t+1}) -> r_{t+1} + F + gamma * V(s'_{t+1}, p_{t+2})
                self.buffer.push(
                    self.prev_afterstates[env_idx],
                    cur_p,
                    best_cand.lines_cleared,
                    False,
                    best_cand.after_rows,
                    nxt_p,
                    h_prev,
                    best_h_next,
                )

                if env_idx < num_greedy:
                    env_eps = 0.0
                elif env_idx >= perm_start:
                    env_eps = max(base_eps, perm_eps_levels[env_idx - perm_start])
                else:
                    slot = (env_idx - num_greedy) / max(1, perm_start - num_greedy - 1)
                    env_eps = min(1.0, base_eps * (0.5 + 1.0 * slot))

                if env_eps > 0.0 and random.random() < env_eps:
                    chosen = random.choice(cands)
                else:
                    chosen = best_cand

                after_rows, _, _, _ = self.envs[env_idx].step_candidate(chosen)
                self.prev_afterstates[env_idx] = after_rows

                # Update live records immediately (even before an immortal game ends!)
                env_obj = self.envs[env_idx]
                if env_obj.lines > self.best_lines:
                    self.best_lines = env_obj.lines
                if env_obj.nes_score > self.best_nes_score:
                    self.best_nes_score = env_obj.nes_score

            self.total_steps += steps_this_tick

            should_log = False
            for env_idx, ep_lines, ep_nes, ep_tetrises, ep_score, ep_pieces in episodes_finished:
                self.total_episodes += 1
                self.recent_lines.append(ep_lines)
                self.recent_nes.append(ep_nes)
                self.recent_scores.append(ep_score)
                self.recent_pieces.append(ep_pieces)
                if env_idx < num_greedy:
                    self.recent_greedy_lines.append(ep_lines)
                    self.recent_greedy_nes.append(ep_nes)
                    tp = (4.0 * ep_tetrises / ep_lines) * 100.0 if ep_lines > 0 else 0.0
                    self.recent_greedy_tetris_pct.append(tp)

                if ep_lines > self.best_lines:
                    self.best_lines = ep_lines
                if ep_nes > self.best_nes_score:
                    self.best_nes_score = ep_nes
                if ep_score > self.best_score:
                    self.best_score = ep_score

                if self.total_episodes % 5 == 0 or self.total_episodes <= 20:
                    should_log = True

            # Also log periodically by steps so immortal greedy boards keep updating the chart!
            if (self.total_steps - self._last_history_steps) >= 1600:
                should_log = True

            if should_log and (self.total_episodes > 0 or self.total_steps >= 1600):
                self._last_history_steps = self.total_steps
                avg_l, avg_n, avg_tp = self._live_greedy_metrics()
                self.history.append(
                    {
                        "ep": self.total_episodes,
                        "steps": self.total_steps,
                        "avg_lines": round(avg_l, 2),
                        "avg_nes": round(avg_n, 1),
                        "tetris_pct": round(avg_tp, 1),
                        "epsilon": round(self.epsilon, 3),
                        "loss": round(self.last_loss, 4),
                    }
                )
                if len(self.history) > 400:
                    self.history = self.history[:-100:2] + self.history[-100:]

            self._maybe_auto_checkpoint()

        if self.buffer.size >= self.hp.min_buffer_size:
            losses = []
            for _ in range(self.hp.updates_per_tick):
                losses.append(self._gradient_step())
            self.last_loss = float(np.mean(losses))

        return steps_this_tick

    def _gradient_step(self) -> float:
        with self._lock:
            s_rows, p_u8, lines_u8, dones_np, ns_rows, np_u8, hs_u8, hns_u8 = (
                self.buffer.sample(self.hp.batch_size)
            )
            gamma = self.hp.gamma
            tau = self.hp.tau
            survive = self.reward_config.survive
            nes_scale = self.reward_config.nes_scale
            game_over = self.reward_config.game_over
            r_mode = self.reward_config.reward_mode
            hole_w = self.reward_config.hole_shaping
            r_scale = self.reward_scale
            cur_lr = self._current_lr()

        pts_table = TETRIS_ONLY_NP if r_mode == "tetris_only" else NES_POINTS_NP
        alive_rewards = survive + nes_scale * pts_table[lines_u8]
        raw_rewards = np.where(dones_np > 0.5, game_over, alive_rewards)

        # Potential-Based Reward Shaping (Ng et al. 1999):
        # F(s, s') = gamma * Phi(s') - Phi(s), with Phi(s) = -hole_w * holes(s), Phi(terminal) = 0
        if hole_w > 0.0:
            phi_s = -hole_w * hs_u8.astype(np.float32)
            phi_ns = np.where(dones_np > 0.5, 0.0, -hole_w * hns_u8.astype(np.float32))
            shaping = gamma * phi_ns - phi_s
            raw_rewards = raw_rewards + shaping

        rewards_np = raw_rewards / r_scale

        s_np = board_rows_to_tensor(s_rows.astype(np.int32))
        ns_np = board_rows_to_tensor(ns_rows.astype(np.int32))
        p_i64 = p_u8.astype(np.int64)
        np_i64 = np_u8.astype(np.int64)

        with self._gpu_lock:
            for pg in self.optimizer.param_groups:
                pg["lr"] = cur_lr

            s_t = torch.from_numpy(s_np).to(self.device, non_blocking=True)
            p_t = torch.from_numpy(p_i64).to(self.device, non_blocking=True)
            ns_t = torch.from_numpy(ns_np).to(self.device, non_blocking=True)
            np_t = torch.from_numpy(np_i64).to(self.device, non_blocking=True)
            r_t = torch.from_numpy(rewards_np).to(self.device, non_blocking=True)
            d_t = torch.from_numpy(dones_np).to(self.device, non_blocking=True)

            pred1 = self.policy_net.net1(s_t, p_t)
            pred2 = self.policy_net.net2(s_t, p_t)

            with torch.no_grad():
                tgt1 = self.target_net.net1(ns_t, np_t)
                tgt2 = self.target_net.net2(ns_t, np_t)
                next_v = torch.minimum(tgt1, tgt2)
                target = r_t + gamma * (1.0 - d_t) * next_v

            loss1 = F.smooth_l1_loss(pred1, target, beta=1.0)
            loss2 = F.smooth_l1_loss(pred2, target, beta=1.0)
            loss = 0.5 * (loss1 + loss2)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=3.0)
            self.optimizer.step()

            with torch.no_grad():
                for p_pol, p_tgt in zip(
                    self.policy_net.parameters(), self.target_net.parameters()
                ):
                    p_tgt.data.mul_(1.0 - tau).add_(p_pol.data, alpha=tau)

            self.total_updates += 1
            return float(loss.item())

    def _maybe_auto_checkpoint(self) -> None:
        ep = self.total_episodes
        avg_l, avg_n, avg_tp = self._live_greedy_metrics()

        if ep in self.MILESTONE_EPISODES and ep not in self._saved_milestones:
            self._saved_milestones.add(ep)
            self.save_checkpoint(
                ckpt_id=f"v3_milestone_ep_{ep:05d}",
                label=f"v3 Hito Ep {ep} · {int(avg_n):,} pts ({avg_l:.0f}L)",
                tag="milestone",
            )

        if self.total_steps >= 15_000 and (self.total_steps - self._last_best_save_steps) >= 8_000:
            if avg_n > self.best_avg_nes * 1.12 + 100.0:
                self.best_avg_nes = avg_n
                self._last_best_save_steps = self.total_steps
                self.save_checkpoint(
                    ckpt_id="best_model_v3",
                    label=f"Mejor v3 (Ep {ep} · {int(avg_n):,} pts · {avg_tp:.0f}% 4L)",
                    tag="best",
                )

    def get_status(self) -> dict:
        with self._lock:
            avg_lines, avg_nes, tetris_pct = self._live_greedy_metrics()
            avg_score = (
                round(float(np.mean(self.recent_scores)), 1)
                if self.recent_scores
                else 0.0
            )
            avg_pieces = (
                round(float(np.mean(self.recent_pieces)), 1)
                if self.recent_pieces
                else 0.0
            )
            return {
                "arch": "v3_next",
                "running": self.running,
                "speed_mode": self.speed_mode,
                "device": str(self.device),
                "gpu_name": self.gpu_name,
                "total_steps": self.total_steps,
                "total_updates": self.total_updates,
                "total_episodes": self.total_episodes,
                "epsilon": round(self.epsilon, 4),
                "loss": round(self.last_loss, 4),
                "buffer_size": self.buffer.size,
                "buffer_capacity": self.buffer.capacity,
                "steps_per_sec": self.steps_per_sec,
                "best_lines": self.best_lines,
                "best_nes_score": self.best_nes_score,
                "best_score": round(self.best_score, 1),
                "avg_lines": round(avg_lines, 1),
                "avg_nes_score": round(avg_nes, 0),
                "tetris_pct": round(tetris_pct, 1),
                "avg_score": avg_score,
                "avg_pieces": avg_pieces,
                "reward_config": self.reward_config.to_dict(),
                "hyperparams": self.hp.to_dict(),
            }

    def get_live_snapshot(self, max_boards: int = 12) -> dict:
        with self._lock:
            boards = [env.get_render_state() for env in self.envs[:max_boards]]
            return {
                "status": self.get_status(),
                "boards": boards,
                "history": self.history[-160:],
            }
