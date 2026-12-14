"""Training / evaluation with early stopping on a chronological validation block."""
from __future__ import annotations
import copy, random
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
from .data import Split, chrono_split, apply_scaler_windows, delta_windows
from .models import build_model


@dataclass(frozen=True)
class Config:
    model: str = "hybrid"          # "hybrid" | "lstm"
    seq_len: int = 10
    hidden: int = 32
    layers: int = 1
    n_anfis_inputs: int = 3
    n_mf: int = 3
    learnable_mf: bool = True
    lr: float = 5e-3
    epochs: int = 400
    batch_size: int = 16
    patience: int = 40
    weight_decay: float = 0.0
    target: str = "level"          # "level" (next SOH) | "delta" (change from the last value)
    rep: str = "rel"               # input representation when target="delta": "rel" | "diff"
    rest: bool = False             # add the rest gap as a second input (series then has columns SOH, log gap)

    def tag(self):
        return asdict(self)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _t(a):
    return torch.as_tensor(a, dtype=torch.float32)


@torch.no_grad()
def predict(model, X) -> np.ndarray:
    model.eval()
    return model(_t(X)).numpy()


def rmse_soh(model, X, y_scaled, scaler) -> float:
    """RMSE in original SOH units (fraction of rated capacity)."""
    return float(np.sqrt(np.mean((predict(model, X) - y_scaled) ** 2)) * scaler.span)


def fit(cfg: Config, sp: Split, seed: int):
    set_seed(seed)
    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(5, cfg.patience // 3))
    Xtr, ytr, Xva, yva = _t(sp.Xtr), _t(sp.ytr), _t(sp.Xva), _t(sp.yva)
    lossf = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    g = torch.Generator().manual_seed(seed)
    for _ in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            lossf(model(Xtr[idx]), ytr[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = lossf(model(Xva), yva).item()
        sched.step(v)
        if v < best - 1e-9:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model


def split_for(cfg: Config, soh: np.ndarray) -> Split:
    soh, gap = (soh[:, 0], soh[:, 1]) if cfg.rest else (soh, None)
    return chrono_split(soh, cfg.seq_len, target=cfg.target, rep=cfg.rep, gap=gap)


def val_rmse(cfg: Config, soh: np.ndarray, seed: int) -> float:
    """Validation RMSE only, for choosing settings without touching the test region."""
    sp = split_for(cfg, soh)
    return rmse_soh(fit(cfg, sp, seed), sp.Xva, sp.yva, sp.scaler)


def run_trial(cfg: Config, soh: np.ndarray, seed: int, extra: dict[str, np.ndarray] | None = None):
    """Train on `soh`; return test RMSE on its held-out tail, and zero-shot RMSE on each battery in `extra`."""
    sp = split_for(cfg, soh)
    model = fit(cfg, sp, seed)
    res = {"rmse": rmse_soh(model, sp.Xte, sp.yte, sp.scaler), "n_params": sum(p.numel() for p in model.parameters())}
    for name, s in (extra or {}).items():
        if cfg.target == "delta":
            s, gap = (s[:, 0], s[:, 1]) if cfg.rest else (s, None)
            X, y = delta_windows(s, cfg.seq_len, sp.scaler.span, cfg.rep, gap=gap, gap_stats=sp.gap_stats)
        else:
            X, y = apply_scaler_windows(s, cfg.seq_len, sp.scaler)
        res[f"zeroshot_{name}"] = rmse_soh(model, X, y, sp.scaler)
    return res
