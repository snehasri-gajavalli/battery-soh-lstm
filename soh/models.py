"""LSTM baseline and hybrid LSTM-ANFIS (first-order Takagi-Sugeno, Gaussian MFs, grid partition)."""
from __future__ import annotations
import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """LSTM-only baseline: LSTM -> last hidden state -> linear."""

    def __init__(self, hidden: int = 32, layers: int = 1, dropout: float = 0.0, n_features: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (B, L, 1)
        o, _ = self.lstm(x)
        return self.head(o[:, -1]).squeeze(-1)


class ANFIS(nn.Module):
    """Five-layer ANFIS.
    L1 Gaussian memberships  mu_ik(x_i) = exp(-0.5 ((x_i - c_ik)/s_ik)^2)
    L2 rule firing strength  w_r = prod_i mu_{i, k_r(i)}   (grid partition: n_mf ** n_inputs rules)
    L3 normalisation         wbar_r = w_r / sum_r w_r
    L4 TSK consequents       f_r = p_r . x + q_r
    L5 output                y = sum_r wbar_r f_r
    Inputs are expected in [-1, 1].
    """

    def __init__(self, n_inputs: int = 3, n_mf: int = 3, learnable_mf: bool = True):
        super().__init__()
        self.n_inputs, self.n_mf = n_inputs, n_mf
        centers = torch.linspace(-1, 1, n_mf).repeat(n_inputs, 1)           # (n_in, n_mf)
        log_sigma = torch.full((n_inputs, n_mf), float(torch.log(torch.tensor(1.0 / max(n_mf - 1, 1) + 0.25))))
        self.centers = nn.Parameter(centers, requires_grad=learnable_mf)
        self.log_sigma = nn.Parameter(log_sigma, requires_grad=learnable_mf)
        grid = torch.cartesian_prod(*[torch.arange(n_mf)] * n_inputs)
        self.register_buffer("rule_idx", grid.view(-1, 1) if n_inputs == 1 else grid)  # (R, n_in)
        self.n_rules = self.rule_idx.shape[0]
        self.P = nn.Parameter(torch.randn(self.n_rules, n_inputs) * 0.1)
        self.q = nn.Parameter(torch.zeros(self.n_rules))

    def forward(self, x):  # x: (B, n_in)
        sigma = self.log_sigma.exp() + 1e-3
        mu = torch.exp(-0.5 * ((x.unsqueeze(-1) - self.centers) / sigma) ** 2)  # (B, n_in, n_mf)
        w = torch.ones(x.shape[0], self.n_rules, device=x.device, dtype=x.dtype)
        for i in range(self.n_inputs):
            w = w * mu[:, i, :][:, self.rule_idx[:, i]]
        wbar = w / (w.sum(1, keepdim=True) + 1e-9)
        f = x @ self.P.T + self.q                                               # (B, R)
        return (wbar * f).sum(1)


class HybridLSTMANFIS(nn.Module):
    """LSTM encodes the SOH sequence; a linear+tanh bottleneck maps the last hidden state to the
    ANFIS inputs; ANFIS produces the SOH prediction. Trained end-to-end."""

    def __init__(self, hidden: int = 32, layers: int = 1, n_anfis_inputs: int = 3, n_mf: int = 3,
                 learnable_mf: bool = True, dropout: float = 0.0, n_features: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.proj = nn.Linear(hidden, n_anfis_inputs)
        self.anfis = ANFIS(n_anfis_inputs, n_mf, learnable_mf)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.anfis(torch.tanh(self.proj(o[:, -1])))


def build_model(cfg) -> nn.Module:
    n_features = 2 if cfg.rest else 1
    if cfg.model == "lstm":
        return LSTMRegressor(cfg.hidden, cfg.layers, n_features=n_features)
    if cfg.model == "hybrid":
        return HybridLSTMANFIS(cfg.hidden, cfg.layers, cfg.n_anfis_inputs, cfg.n_mf, cfg.learnable_mf,
                                n_features=n_features)
    raise ValueError(cfg.model)
