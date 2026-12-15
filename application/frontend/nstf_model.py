"""NSTF-Net for the synthetic 37-channel replay contract."""

import torch
from torch import nn


class NSTFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv1d(37, 16, 1)
        self.temporal = nn.ModuleList(
            nn.Conv1d(16, 16, kernel, padding=kernel // 2) for kernel in (5, 15, 31)
        )
        self.pool = nn.AvgPool1d(4)
        self.gru = nn.GRU(48, 32, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(
            nn.Linear(32, 16), nn.GELU(), nn.Dropout(0.3), nn.Linear(16, 1)
        )

    def forward(self, windows):
        # Full finite windows are verified by the replay service.
        spatial = self.spatial(windows)
        branches = [nn.functional.gelu(layer(spatial)) for layer in self.temporal]
        sequence = self.pool(torch.cat(branches, dim=1)).transpose(1, 2)
        states, _ = self.gru(sequence)
        weights = self.attention(states).softmax(dim=1)
        return self.head((states * weights).sum(dim=1)).squeeze(-1)
