from __future__ import annotations

import torch
import torch.nn as nn


class TetrisAfterstateCNN(nn.Module):
    """
    v1 Raw-grid Convolutional Neural Network (kept for loading legacy checkpoints).
    """

    def __init__(self) -> None:
        super().__init__()

        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        self.conv_row = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 10), padding=0),
            nn.ReLU(inplace=True),
        )

        flat_dim = 64 * 10 * 5 + 16 * 20

        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        final_linear = self.head[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.uniform_(final_linear.weight, -0.01, 0.01)
        nn.init.zeros_(final_linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2d = self.conv_2d(x).flatten(1)
        frow = self.conv_row(x).flatten(1)
        feat = torch.cat([f2d, frow], dim=1)
        return self.head(feat).squeeze(-1)

    def forward_with_heatmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c1 = self.conv_2d[1](self.conv_2d[0](x))
        c2 = self.conv_2d[3](self.conv_2d[2](c1))
        c3 = self.conv_2d[5](self.conv_2d[4](c2))
        f2d = c3.flatten(1)
        frow = self.conv_row(x).flatten(1)
        val = self.head(torch.cat([f2d, frow], dim=1)).squeeze(-1)
        heatmap = c2.mean(dim=1)
        return val, heatmap


class TetrisAfterstateCNNv2(nn.Module):
    """
    v2 Pure raw-grid CNN for Tetris Afterstate Value V(s').
    Still 100% raw (1, 20, 10) binary grid — ZERO hand-crafted features.

    Upgrades over v1:
      - Adds a learned vertical column-span branch (20x1 conv) alongside the horizontal
        row-span branch (1x10 conv) and 2D 3x3 spatial stack so the CNN can naturally
        perceive vertical gaps, column heights, and near-full rows straight from pixels.
      - LayerNorm in the MLP head prevents activation drift / loss explosion when training
        for tens of thousands of gradient updates.
    """

    def __init__(self) -> None:
        super().__init__()

        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # -> (B, 64, 10, 5)
            nn.SiLU(inplace=True),
        )

        # Learned row-span filters (1x10) -> (B, 16, 20, 1)
        self.conv_row = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 10), padding=0),
            nn.SiLU(inplace=True),
        )

        # Learned column-span filters (20x1) -> (B, 16, 1, 10)
        self.conv_col = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(20, 1), padding=0),
            nn.SiLU(inplace=True),
        )

        flat_dim = 64 * 10 * 5 + 16 * 20 + 16 * 10  # 3200 + 320 + 160 = 3680

        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        final_linear = self.head[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.uniform_(final_linear.weight, -0.01, 0.01)
        nn.init.zeros_(final_linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2d = self.conv_2d(x).flatten(1)
        frow = self.conv_row(x).flatten(1)
        fcol = self.conv_col(x).flatten(1)
        feat = torch.cat([f2d, frow, fcol], dim=1)
        return self.head(feat).squeeze(-1)

    def forward_with_heatmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c1 = self.conv_2d[1](self.conv_2d[0](x))
        c2 = self.conv_2d[3](self.conv_2d[2](c1))
        c3 = self.conv_2d[5](self.conv_2d[4](c2))
        f2d = c3.flatten(1)
        frow = self.conv_row(x).flatten(1)
        fcol = self.conv_col(x).flatten(1)
        val = self.head(torch.cat([f2d, frow, fcol], dim=1)).squeeze(-1)
        heatmap = c2.abs().mean(dim=1)
        return val, heatmap


class TwinAfterstateNet(nn.Module):
    """Clipped Double-Q (Twin Critics) v2 wrapper (blind to next piece; kept for v2 checkpoints)."""

    takes_next_piece = False

    def __init__(self) -> None:
        super().__init__()
        self.net1 = TetrisAfterstateCNNv2()
        self.net2 = TetrisAfterstateCNNv2()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.net1(x) + self.net2(x))

    def forward_with_heatmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v1, hm1 = self.net1.forward_with_heatmap(x)
        v2, hm2 = self.net2.forward_with_heatmap(x)
        return 0.5 * (v1 + v2), 0.5 * (hm1 + hm2)


class TetrisAfterstateCNNv3(nn.Module):
    """
    v3 Pure raw-grid CNN + Next-Piece conditioning for Tetris Afterstate Value V(s', p_next).
    Inputs:
      - x: (B, 1, 20, 10) raw binary grid after placing current piece (zero hand-crafted features)
      - next_piece: (B,) long tensor in [0..6] (upcoming tetromino ID)
    """

    def __init__(self) -> None:
        super().__init__()

        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # -> (B, 64, 10, 5)
            nn.SiLU(inplace=True),
        )

        self.conv_row = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 10), padding=0),  # -> (B, 16, 20, 1)
            nn.SiLU(inplace=True),
        )

        self.conv_col = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(20, 1), padding=0),  # -> (B, 16, 1, 10)
            nn.SiLU(inplace=True),
        )

        self.next_piece_emb = nn.Sequential(
            nn.Embedding(7, 32),
            nn.SiLU(inplace=True),
        )

        flat_dim = 64 * 10 * 5 + 16 * 20 + 16 * 10 + 32  # 3712

        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        final_linear = self.head[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.uniform_(final_linear.weight, -0.01, 0.01)
        nn.init.zeros_(final_linear.bias)

    def forward(self, x: torch.Tensor, next_piece: torch.Tensor) -> torch.Tensor:
        f2d = self.conv_2d(x).flatten(1)
        frow = self.conv_row(x).flatten(1)
        fcol = self.conv_col(x).flatten(1)
        fnp = self.next_piece_emb(next_piece)
        feat = torch.cat([f2d, frow, fcol, fnp], dim=1)
        return self.head(feat).squeeze(-1)

    def forward_with_heatmap(
        self, x: torch.Tensor, next_piece: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c1 = self.conv_2d[1](self.conv_2d[0](x))
        c2 = self.conv_2d[3](self.conv_2d[2](c1))
        c3 = self.conv_2d[5](self.conv_2d[4](c2))
        f2d = c3.flatten(1)
        frow = self.conv_row(x).flatten(1)
        fcol = self.conv_col(x).flatten(1)
        fnp = self.next_piece_emb(next_piece)
        val = self.head(torch.cat([f2d, frow, fcol, fnp], dim=1)).squeeze(-1)
        heatmap = c2.abs().mean(dim=1)
        return val, heatmap


class TwinAfterstateNextPieceNet(nn.Module):
    """Clipped Double-Q (Twin Critics) v3 wrapper with next-piece conditioning."""

    takes_next_piece = True

    def __init__(self) -> None:
        super().__init__()
        self.net1 = TetrisAfterstateCNNv3()
        self.net2 = TetrisAfterstateCNNv3()

    def forward(self, x: torch.Tensor, next_piece: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.net1(x, next_piece) + self.net2(x, next_piece))

    def forward_with_heatmap(
        self, x: torch.Tensor, next_piece: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v1, hm1 = self.net1.forward_with_heatmap(x, next_piece)
        v2, hm2 = self.net2.forward_with_heatmap(x, next_piece)
        return 0.5 * (v1 + v2), 0.5 * (hm1 + hm2)
