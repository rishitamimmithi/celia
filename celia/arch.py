"""Two alternative sequence cores with the same interface as GRUClassifier (window in, one logit out) and about
the same number of parameters (~13k).

SelectiveSSM: a minimal selective state-space layer in the style of S6 / Mamba: diagonal state matrix A, step size
Delta and the B, C projections computed from the current input, gated output, plain sequential scan. It is a
small stand-in written in pure PyTorch, not the official Mamba-2 and without its fused CUDA kernels.

ODERNN: continuous-time GRU. Between two frames the hidden state follows dh/dt = f(h), integrated with one fixed
RK4 step per frame; at every frame a GRU cell takes in the observation.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SelectiveSSM(nn.Module):
    def __init__(self, input_size: int = 2, d_model: int = 68, d_state: int = 16, dt_min: float = 1e-3,
                 dt_max: float = 0.1):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.in_proj = nn.Linear(input_size, 2 * d_model)          # signal branch and gate branch
        self.dt_proj = nn.Linear(d_model, d_model)
        self.bc_proj = nn.Linear(d_model, 2 * d_state)
        self.a_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.d_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 1)
        # step sizes start log-uniform in [dt_min, dt_max] (bias = inverse softplus of the step)
        dt = torch.exp(torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(x).chunk(2, dim=-1)                  # [B, T, D]
        u = F.silu(u)
        delta = F.softplus(self.dt_proj(u))                         # [B, T, D]
        b, c = self.bc_proj(u).chunk(2, dim=-1)                     # [B, T, N]
        a = -torch.exp(self.a_log)                                  # [D, N], stable by construction
        h = x.new_zeros(x.shape[0], self.d_model, self.d_state)
        for t in range(x.shape[1]):
            d = delta[:, t].unsqueeze(-1)                           # [B, D, 1]
            h = torch.exp(d * a) * h + d * b[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
        y = (h * c[:, -1].unsqueeze(1)).sum(-1) + self.d_skip * u[:, -1]   # only the last output is needed
        y = self.out_proj(y * F.silu(gate[:, -1]))
        return self.head(y).squeeze(-1)


class ODERNN(nn.Module):
    def __init__(self, input_size: int = 2, hidden: int = 48, ode_width: int = 57):
        super().__init__()
        self.hidden = hidden
        self.f = nn.Sequential(nn.Linear(hidden, ode_width), nn.Tanh(), nn.Linear(ode_width, hidden))
        self.cell = nn.GRUCell(input_size, hidden)
        self.head = nn.Linear(hidden, 1)

    def evolve(self, h: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        k1 = self.f(h)
        k2 = self.f(h + 0.5 * dt * k1)
        k3 = self.f(h + 0.5 * dt * k2)
        k4 = self.f(h + dt * k3)
        return h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros(x.shape[0], self.hidden)
        for t in range(x.shape[1]):
            if t:
                h = self.evolve(h)
            h = self.cell(x[:, t], h)
        return self.head(h).squeeze(-1)


ARCHS = {"ssm": SelectiveSSM, "ode": ODERNN}
