"""python -m soh.plots --data-dir data --out results  : degradation curves + prediction overlay (needs torch)."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from .data import load_all, load_all_rest
from .train import Config, fit, predict, split_for


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="data"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    data = load_all(a.data_dir)
    fig, ax = plt.subplots(figsize=(7, 4))
    for b, s in data.items(): ax.plot(s, label=b)
    ax.set(xlabel="discharge cycle", ylabel="SOH (Cap / 2.0 Ah)", title="NASA degradation curves"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "degradation_curves.png", dpi=150)
    bench = out / "benchmark.json"
    cfg = Config(**json.loads(bench.read_text())["config"]) if bench.exists() else Config()
    sp = split_for(cfg, load_all_rest(a.data_dir)["B0005"] if cfg.rest else data["B0005"])
    fig, ax = plt.subplots(figsize=(7, 4)); n_tr = len(data["B0005"]) - len(sp.yte)
    ax.plot(data["B0005"], "k", lw=1, label="measured")
    for m, c in (("lstm", "tab:blue"), ("hybrid", "tab:red")):
        mod = fit(replace(cfg, model=m), sp, 0)
        yhat = sp.scaler.inv(predict(mod, sp.Xte))
        if cfg.target == "delta":
            yhat = data["B0005"][n_tr - 1:-1] + yhat
        ax.plot(range(n_tr, n_tr + len(sp.yte)), yhat, c, label=m)
    ax.axvline(n_tr, ls=":", c="gray"); ax.set(xlabel="discharge cycle", ylabel="SOH", title="B0005 test-region prediction (seed 0)"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "b0005_predictions.png", dpi=150)


if __name__ == "__main__":
    main()
