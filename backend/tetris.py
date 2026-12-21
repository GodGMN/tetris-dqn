from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

BOARD_WIDTH = 10
BOARD_HEIGHT = 20
FULL_ROW_MASK = (1 << BOARD_WIDTH) - 1  # 1023 (0b1111111111)

# Fast lookup table: maps any 10-bit row integer [0..1023] to a float32 array of 10 binary cells
BIT_LOOKUP: np.ndarray = np.array(
    [[(m >> c) & 1 for c in range(BOARD_WIDTH)] for m in range(1 << BOARD_WIDTH)],
    dtype=np.float32,
)

PIECE_NAMES = ("I", "O", "T", "S", "Z", "J", "L")

# Raw tetromino definitions (piece_id 1..7 corresponds to index 0..6)
_BASE_SHAPES: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    ((0, 0), (0, 1), (0, 2), (0, 3)),  # I
    ((0, 0), (0, 1), (1, 0), (1, 1)),  # O
    ((0, 1), (1, 0), (1, 1), (1, 2)),  # T
    ((0, 1), (0, 2), (1, 0), (1, 1)),  # S
    ((0, 0), (0, 1), (1, 1), (1, 2)),  # Z
    ((0, 0), (1, 0), (1, 1), (1, 2)),  # J
    ((0, 2), (1, 0), (1, 1), (1, 2)),  # L
)


@dataclass(frozen=True)
class PieceRotation:
    rot_idx: int
    cells: Tuple[Tuple[int, int], ...]
    height: int
    width: int
    # shifted_masks[x] is a tuple of bitmasks (one per piece row) shifted to column x
    shifted_masks: Tuple[Tuple[int, ...], ...]


def _normalize(cells: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int], ...]:
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return tuple(sorted((r - min_r, c - min_c) for r, c in cells))


def _rotate_cw(cells: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int], ...]:
    # (r, c) -> (c, -r)
    return _normalize(tuple((c, -r) for r, c in cells))


def _build_piece_rotations() -> Tuple[Tuple[PieceRotation, ...], ...]:
    all_pieces: List[Tuple[PieceRotation, ...]] = []
    for base in _BASE_SHAPES:
        seen = set()
        rots: List[PieceRotation] = []
        cur = _normalize(base)
        for _ in range(4):
            if cur not in seen:
                seen.add(cur)
                h = max(r for r, _ in cur) + 1
                w = max(c for _, c in cur) + 1
                base_masks = [0] * h
                for r, c in cur:
                    base_masks[r] |= 1 << c
                shifted = tuple(
                    tuple(m << x for m in base_masks)
                    for x in range(BOARD_WIDTH - w + 1)
                )
                rots.append(
                    PieceRotation(
                        rot_idx=len(rots),
                        cells=cur,
                        height=h,
                        width=w,
                        shifted_masks=shifted,
                    )
                )
            cur = _rotate_cw(cur)
        all_pieces.append(tuple(rots))
    return tuple(all_pieces)


PIECE_ROTATIONS: Tuple[Tuple[PieceRotation, ...], ...] = _build_piece_rotations()


NES_LINE_POINTS: Tuple[int, int, int, int, int] = (0, 40, 100, 300, 1200)
TETRIS_ONLY_POINTS: Tuple[int, int, int, int, int] = (0, 0, 0, 0, 1200)


@dataclass
class RewardConfig:
    reward_mode: str = "tetris_only"  # "nes" (40/100/300/1200) or "tetris_only" (0/0/0/1200)
    survive: float = 1.0
    nes_scale: float = 1.0
    game_over: float = -1800.0
    hole_shaping: float = 0.0  # Potential-based shaping weight: F(s,s') = gamma*Phi(s') - Phi(s), Phi(s) = -w*holes(s)

    def line_table(self) -> Tuple[int, int, int, int, int]:
        return TETRIS_ONLY_POINTS if self.reward_mode == "tetris_only" else NES_LINE_POINTS

    def line_reward(self, lines: int) -> float:
        if lines <= 0:
            return 0.0
        idx = min(lines, 4)
        return self.nes_scale * self.line_table()[idx]

    def to_dict(self) -> dict:
        return {
            "reward_mode": self.reward_mode,
            "survive": self.survive,
            "nes_scale": self.nes_scale,
            "game_over": self.game_over,
            "hole_shaping": self.hole_shaping,
        }


def count_holes(rows: List[int] | Tuple[int, ...]) -> int:
    """Count closed holes (empty cells with >= 1 filled block above them) via bitmasks."""
    covered = 0
    holes = 0
    for r in rows:
        holes += (covered & ~r).bit_count()
        covered |= r
    return holes


@dataclass(frozen=True)
class CandidatePlacement:
    rot_idx: int
    x: int
    landing_y: int
    lines_cleared: int
    reward: float
    after_rows: Tuple[int, ...]


def board_rows_to_tensor(rows_batch: np.ndarray) -> np.ndarray:
    """Convert shape (N, 20) int bitboard rows into (N, 1, 20, 10) float32 binary grid."""
    return BIT_LOOKUP[rows_batch][:, None, :, :]


def enumerate_candidates_from_rows(
    rows: List[int] | Tuple[int, ...],
    piece_id: int,
    reward_config: RewardConfig,
) -> List[CandidatePlacement]:
    """Enumerate all legal non-colliding placements for piece_id on an arbitrary bitboard."""
    rots = PIECE_ROTATIONS[piece_id]
    survive = reward_config.survive
    nes_scale = reward_config.nes_scale
    table = reward_config.line_table()
    candidates: List[CandidatePlacement] = []

    for rot in rots:
        h = rot.height
        max_y = BOARD_HEIGHT - h
        for x, masks in enumerate(rot.shifted_masks):
            collides = False
            for dr in range(h):
                if rows[dr] & masks[dr]:
                    collides = True
                    break
            if collides:
                continue

            y = 0
            while y < max_y:
                ny = y + 1
                hit = False
                for dr in range(h):
                    if rows[ny + dr] & masks[dr]:
                        hit = True
                        break
                if hit:
                    break
                y = ny

            new_rows = list(rows)
            for dr in range(h):
                new_rows[y + dr] |= masks[dr]

            kept = [r for r in new_rows if r != FULL_ROW_MASK]
            cleared = BOARD_HEIGHT - len(kept)
            if cleared > 0:
                after_rows = (0,) * cleared + tuple(kept)
            else:
                after_rows = tuple(new_rows)

            rew = survive + (nes_scale * table[min(cleared, 4)] if cleared else 0.0)
            candidates.append(
                CandidatePlacement(
                    rot_idx=rot.rot_idx,
                    x=x,
                    landing_y=y,
                    lines_cleared=cleared,
                    reward=rew,
                    after_rows=after_rows,
                )
            )

    return candidates


class TetrisEnv:
    """Fast 10x20 bitboard Tetris environment with exact afterstate enumeration."""

    def __init__(
        self,
        reward_config: Optional[RewardConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.reward_config = reward_config or RewardConfig()
        self.rng = random.Random(seed)
        self.rows: List[int] = [0] * BOARD_HEIGHT
        self.color_grid: List[List[int]] = [[0] * BOARD_WIDTH for _ in range(BOARD_HEIGHT)]
        self._bag: List[int] = []
        self.current_piece: int = 0
        self.next_piece: int = 0
        self.score: float = 0.0
        self.nes_score: int = 0
        self.lines: int = 0
        self.line_clears: List[int] = [0, 0, 0, 0]  # [1L, 2L, 3L, 4L]
        self.pieces_placed: int = 0
        self.done: bool = False
        self.last_placement: Optional[Tuple[int, int, int, int]] = None  # (piece, rot, x, y)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> Tuple[int, ...]:
        if seed is not None:
            self.rng = random.Random(seed)
        self.rows = [0] * BOARD_HEIGHT
        self.color_grid = [[0] * BOARD_WIDTH for _ in range(BOARD_HEIGHT)]
        self._bag = []
        self.current_piece = self._draw_piece()
        self.next_piece = self._draw_piece()
        self.score = 0.0
        self.nes_score = 0
        self.lines = 0
        self.line_clears = [0, 0, 0, 0]
        self.pieces_placed = 0
        self.done = False
        self.last_placement = None
        return tuple(self.rows)

    def _draw_piece(self) -> int:
        if not self._bag:
            self._bag = [0, 1, 2, 3, 4, 5, 6]
            self.rng.shuffle(self._bag)
        return self._bag.pop()

    def get_board_rows(self) -> Tuple[int, ...]:
        return tuple(self.rows)

    def get_candidates(self, piece_id: Optional[int] = None) -> List[CandidatePlacement]:
        """Return all valid (non-colliding at top) placements for the current piece."""
        if piece_id is None:
            piece_id = self.current_piece
        return enumerate_candidates_from_rows(self.rows, piece_id, self.reward_config)

    def step_candidate(self, cand: CandidatePlacement) -> Tuple[Tuple[int, ...], float, bool, dict]:
        """Apply a chosen legal candidate placement and advance to the next piece."""
        piece_id = self.current_piece
        rot = PIECE_ROTATIONS[piece_id][cand.rot_idx]

        # Update color grid for visualization
        color_val = piece_id + 1
        for dr, dc in rot.cells:
            self.color_grid[cand.landing_y + dr][cand.x + dc] = color_val

        if cand.lines_cleared > 0:
            new_color_grid = [
                row for r_idx, row in enumerate(self.color_grid)
                if (self.rows[r_idx] | (
                    rot.shifted_masks[cand.x][r_idx - cand.landing_y]
                    if cand.landing_y <= r_idx < cand.landing_y + rot.height
                    else 0
                )) != FULL_ROW_MASK
            ]
            # Pad top with empty rows
            missing = BOARD_HEIGHT - len(new_color_grid)
            self.color_grid = [[0] * BOARD_WIDTH for _ in range(missing)] + new_color_grid

        self.rows = list(cand.after_rows)
        self.lines += cand.lines_cleared
        if 1 <= cand.lines_cleared <= 4:
            self.nes_score += NES_LINE_POINTS[cand.lines_cleared]
            self.line_clears[cand.lines_cleared - 1] += 1
        self.pieces_placed += 1
        self.score += cand.reward
        self.last_placement = (piece_id, cand.rot_idx, cand.x, cand.landing_y)

        # Advance piece
        self.current_piece = self.next_piece
        self.next_piece = self._draw_piece()

        # Check if next piece has any legal move; if not, game over happens on next turn
        return cand.after_rows, cand.reward, False, {
            "lines_cleared": cand.lines_cleared,
            "total_lines": self.lines,
            "nes_score": self.nes_score,
            "tetrises": self.line_clears[3],
            "pieces": self.pieces_placed,
            "score": self.score,
        }

    def trigger_game_over(self) -> Tuple[Tuple[int, ...], float, bool, dict]:
        """Called when get_candidates() is empty (no legal placement for current piece)."""
        self.done = True
        pen = self.reward_config.game_over
        self.score += pen
        return tuple(self.rows), pen, True, {
            "lines_cleared": 0,
            "total_lines": self.lines,
            "nes_score": self.nes_score,
            "tetrises": self.line_clears[3],
            "pieces": self.pieces_placed,
            "score": self.score,
        }

    def get_render_state(self) -> dict:
        tetris_pct = (
            round((4.0 * self.line_clears[3] / self.lines) * 100.0, 1)
            if self.lines > 0
            else 0.0
        )
        return {
            "grid": self.color_grid,
            "current_piece": self.current_piece,
            "next_piece": self.next_piece,
            "score": round(self.score, 1),
            "nes_score": self.nes_score,
            "lines": self.lines,
            "line_clears": list(self.line_clears),
            "tetrises": self.line_clears[3],
            "tetris_pct": tetris_pct,
            "pieces": self.pieces_placed,
            "done": self.done,
            "last_placement": self.last_placement,
        }


def get_piece_metadata() -> List[dict]:
    """Export piece rotation geometry for the frontend renderer."""
    out = []
    for pid, rots in enumerate(PIECE_ROTATIONS):
        out.append(
            {
                "id": pid,
                "name": PIECE_NAMES[pid],
                "rotations": [
                    {
                        "rot_idx": r.rot_idx,
                        "cells": [list(c) for c in r.cells],
                        "width": r.width,
                        "height": r.height,
                    }
                    for r in rots
                ],
            }
        )
    return out
