"""NASA PCoE battery data loading, SOH computation and sequence windowing.

SOH_k = discharge capacity of cycle k / rated capacity (2.0 Ah for the NASA 18650 cells).
Task: given the previous `seq_len` SOH values, predict the SOH of the next cycle.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
from scipy.io import loadmat

RATED_CAPACITY_AH = 2.0
BATTERIES = ("B0005", "B0006", "B0007")


def load_soh(mat_path: str | Path, name: str | None = None, rated: float = RATED_CAPACITY_AH) -> np.ndarray:
    """Return the per-discharge-cycle SOH series from a NASA .mat file."""
    m = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    name = name or next(k for k in m if not k.startswith("__"))
    caps = []
    for c in np.atleast_1d(m[name].cycle):
        if str(c.type) == "discharge":
            caps.append(float(np.atleast_1d(c.data.Capacity)[0]))
    if not caps:
        raise ValueError(f"no discharge cycles found in {mat_path}")
    return np.asarray(caps, dtype=np.float64) / rated


def load_all(data_dir: str | Path, names=BATTERIES) -> dict[str, np.ndarray]:
    data_dir = Path(data_dir)
    out = {}
    for n in names:
        p = data_dir / f"{n}.mat"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. See README.md ('Getting the data').")
        out[n] = load_soh(p, n)
    return out


def load_log_gap(mat_path: str | Path, name: str) -> np.ndarray:
    """log(hours from the previous discharge's start to this one's), per discharge cycle. [0] is NaN.

    Known before the predicted discharge begins, so it is not leakage.
    """
    m = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    start = []
    for c in np.atleast_1d(m[name].cycle):
        if str(c.type) == "discharge":
            v = np.asarray(c.time, float)
            start.append(datetime(*[int(x) for x in v[:5]]) + timedelta(seconds=float(v[5])))
    hours = np.array([(b - a).total_seconds() / 3600 for a, b in zip(start, start[1:])])
    return np.concatenate([[np.nan], np.log(hours)])


def load_all_rest(data_dir: str | Path, names=BATTERIES) -> dict[str, np.ndarray]:
    """Like load_all, but each series has two columns: SOH and log rest gap."""
    soh = load_all(data_dir, names)
    return {n: np.column_stack([soh[n], load_log_gap(Path(data_dir) / f"{n}.mat", n)]) for n in names}


def synthetic_soh(n: int = 168, seed: int = 0, end: float = 0.70) -> np.ndarray:
    """Synthetic capacity-fade curve. ONLY for smoke-testing the pipeline; never report results on it."""
    r = np.random.default_rng(seed)
    k = np.arange(n)
    s = 1.0 - (1.0 - end) * (k / n) ** 1.15 + 0.01 * np.sin(k / 6.0) * (k / n)
    return s + r.normal(0, 0.002, n)


@dataclass
class MinMax:
    lo: float
    hi: float

    @classmethod
    def fit(cls, x):
        return cls(float(np.min(x)), float(np.max(x)))

    def fwd(self, x):
        return (np.asarray(x) - self.lo) / (self.hi - self.lo)

    def inv(self, x):
        return np.asarray(x) * (self.hi - self.lo) + self.lo

    @property
    def span(self):
        return self.hi - self.lo


def windows(series: np.ndarray, seq_len: int, first_target: int = None):
    """X[i] = series[t-L:t], y[i] = series[t] for t in [first_target, len). Shapes (N,L,1), (N,)."""
    t0 = seq_len if first_target is None else max(first_target, seq_len)
    ts = np.arange(t0, len(series))
    X = np.stack([series[t - seq_len:t] for t in ts])[..., None]
    return X.astype(np.float32), series[ts].astype(np.float32)


@dataclass
class Split:
    scaler: MinMax
    Xtr: np.ndarray
    ytr: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray  # scaled targets of the test region
    gap_stats: tuple = None  # (mean, std) of log rest gap in the training region


def delta_windows(soh: np.ndarray, seq_len: int, scale: float, rep: str, first_target: int = None,
                  gap: np.ndarray = None, gap_stats: tuple = None):
    """Windows for predicting the change from the last value: y = (soh[t] - soh[t-1]) / scale.

    Uses the same seq_len past values and the same targets as `windows`. Inputs are either the values
    relative to the last one ("rel") or the step-to-step differences, zero-padded in front ("diff").
    """
    X, y = windows(np.asarray(soh, np.float64), seq_len, first_target)
    X, y = X[..., 0].astype(np.float64), y.astype(np.float64)
    last = X[:, -1]
    if rep == "rel":
        Xd = X - last[:, None]
    elif rep == "diff":
        Xd = np.diff(X, axis=1, prepend=X[:, :1])
    else:
        raise ValueError(rep)
    Xd = (Xd / scale)[..., None]
    if gap is not None:
        # second channel: at past step j, the gap before cycle j+1; the last step is the gap before the target
        g = (np.asarray(gap, np.float64) - gap_stats[0]) / gap_stats[1]
        G, _ = windows(np.append(g[1:], 0.0), seq_len, first_target)
        Xd = np.concatenate([Xd, G], axis=-1)
    return Xd.astype(np.float32), ((y - last) / scale).astype(np.float32)


def chrono_split(soh: np.ndarray, seq_len: int, train_frac=0.7, val_frac=0.15,
                 target: str = "level", rep: str = "rel", gap: np.ndarray = None) -> Split:
    """Chronological split. Scaler is fitted on the training region only.

    The test region (cycles >= n_train) is identical for every seq_len, so results are comparable
    across the sequence-length ablation. Train windows lie entirely inside the training region.
    """
    n_train = int(round(train_frac * len(soh)))
    gap_stats = None
    if gap is not None:
        if target != "delta":
            raise ValueError("rest gap is only supported with target='delta'")
        gap_stats = (float(np.mean(gap[1:n_train])), float(np.std(gap[1:n_train])))
    if target == "level":
        sc = MinMax.fit(soh[:n_train])
        s = sc.fwd(soh).astype(np.float32)
        Xa, ya = windows(s[:n_train], seq_len)
        Xte, yte = windows(s, seq_len, first_target=n_train)
    elif target == "delta":
        # scale = RMS one-step change in the training region; MinMax(0, scale) so that span == scale
        sc = MinMax(0.0, float(np.sqrt(np.mean(np.diff(soh[:n_train]) ** 2))))
        g_tr = None if gap is None else gap[:n_train]
        Xa, ya = delta_windows(soh[:n_train], seq_len, sc.span, rep, gap=g_tr, gap_stats=gap_stats)
        Xte, yte = delta_windows(soh, seq_len, sc.span, rep, n_train, gap=gap, gap_stats=gap_stats)
    else:
        raise ValueError(target)
    n_val = max(1, int(round(val_frac * len(Xa))))
    return Split(sc, Xa[:-n_val], ya[:-n_val], Xa[-n_val:], ya[-n_val:], Xte, yte, gap_stats)


def apply_scaler_windows(soh: np.ndarray, seq_len: int, scaler: MinMax, from_cycle: int = 0):
    """Windows over another battery using a scaler fitted on the training battery."""
    s = scaler.fwd(soh).astype(np.float32)
    return windows(s, seq_len, first_target=from_cycle)
