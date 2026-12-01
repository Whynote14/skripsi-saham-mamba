"""Implementasi Mamba (selective state space model) murni PyTorch, versi ringan untuk CPU."""
import math
import torch
import torch.nn.functional as F
from torch import nn


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x):                                   # x: (B, L, d_model)
        B, L, _ = x.shape
        x_in, z = self.in_proj(x).chunk(2, dim=-1)
        x_in = self.conv1d(x_in.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_in = F.silu(x_in)

        A = -torch.exp(self.A_log)                          # (d_inner, N)
        dt, Bm, Cm = torch.split(self.x_proj(x_in),
                                 [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                   # (B, L, d_inner)

        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device)
        ys = []
        for t in range(L):
            dA = torch.exp(dt[:, t].unsqueeze(-1) * A)                         # (B, d_inner, N)
            dBx = dt[:, t].unsqueeze(-1) * Bm[:, t].unsqueeze(1) * x_in[:, t].unsqueeze(-1)
            h = dA * h + dBx
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))                     # (B, d_inner)

        y = torch.stack(ys, dim=1) + x_in * self.D
        y = y * F.silu(z)
        return self.out_proj(y)


class MambaModel(nn.Module):
    def __init__(self, n_features, d_model=32, n_layers=2, d_state=16, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList([MambaBlock(d_model, d_state) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.inp(x)
        for blk, norm in zip(self.blocks, self.norms):
            x = x + self.drop(blk(norm(x)))                 # residual
        return self.head(self.final_norm(x)[:, -1]).squeeze(-1)