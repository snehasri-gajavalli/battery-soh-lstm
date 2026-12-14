"""Experiments: benchmark (5 seeds), ablations, cross-battery generalisation.

    python -m soh.run all --data-dir data --out results
"""
from __future__ import annotations
import argparse, json, time
from dataclasses import replace
from pathlib import Path
import numpy as np
from .data import load_all, load_all_rest, synthetic_soh, BATTERIES
from .train import Config, run_trial, val_rmse

SEEDS = [0, 1, 2, 3, 4]


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(m, s):
    return f"{m:.4f} ± {s:.4f}"


def multi_seed(cfg, soh, seeds, extra=None):
    runs = [run_trial(cfg, soh, s, extra) for s in seeds]
    keys = [k for k in runs[0] if k != "n_params"]
    out = {k: ms([r[k] for r in runs]) for k in keys}
    out["raw"] = {k: [r[k] for r in runs] for k in keys}
    out["n_params"] = runs[0]["n_params"]
    return out


def linear_rest_rmse(train, series, first_target):
    """Straight-line baseline: change = a + b * log(rest gap), fitted on `train`'s training region."""
    n = int(round(0.7 * len(train)))
    b, a = np.polyfit(train[1:n, 1], np.diff(train[:, 0])[:n - 1], 1)
    err = np.diff(series[:, 0]) - (a + b * series[1:, 1])
    return float(np.sqrt(np.mean(err[first_target - 1:] ** 2)))


def persistence_rmse(soh, first_target):
    """RMSE of predicting 'same as the last cycle' from `first_target` onwards."""
    soh = soh[:, 0] if soh.ndim == 2 else soh
    return float(np.sqrt(np.mean(np.diff(soh)[first_target - 1:] ** 2)))


def select_delta(base, data, seeds, out):
    """Choose input representation and learning rate on B0005's validation block only.
    One shared setting for both models: lowest validation RMSE averaged over models and seeds."""
    rows = []
    for rep in ("rel", "diff"):
        for lr in (5e-3, 1e-3):
            r = {"rep": rep, "lr": lr}
            for m in ("lstm", "hybrid"):
                cfg = replace(base, model=m, rep=rep, lr=lr)
                r[m] = float(np.mean([val_rmse(cfg, data["B0005"], s) for s in seeds]))
            r["mean"] = (r["lstm"] + r["hybrid"]) / 2
            rows.append(r)
    best = min(rows, key=lambda r: r["mean"])
    (out / "selection.json").write_text(json.dumps({"rows": rows, "chosen": best}, indent=2))
    md = ["## Setting selection (validation RMSE on B0005; test region not used)\n",
          "| Inputs | lr | LSTM | Hybrid | Mean |", "|---|---|---|---|---|"]
    md += [f"| {r['rep']} | {r['lr']} | {r['lstm']:.4f} | {r['hybrid']:.4f} | {r['mean']:.4f} |" for r in rows]
    md.append(f"\nChosen: inputs={best['rep']}, lr={best['lr']}\n")
    return replace(base, rep=best["rep"], lr=best["lr"]), "\n".join(md)


def benchmark(base, data, seeds, out):
    soh = data["B0005"]
    lstm = multi_seed(replace(base, model="lstm"), soh, seeds)
    hyb = multi_seed(replace(base, model="hybrid"), soh, seeds)
    red = 100 * (lstm["rmse"][0] - hyb["rmse"][0]) / lstm["rmse"][0]
    persist = persistence_rmse(soh, int(round(0.7 * len(soh))))
    linear = linear_rest_rmse(soh, soh, int(round(0.7 * len(soh)))) if base.rest else None
    res = {"linear_rest_rmse": linear, "persistence_rmse": persist, "battery": "B0005", "seeds": seeds, "config": base.tag(), "lstm": lstm, "hybrid": hyb,
           "reduction_pct": red}
    md = ["## Benchmark on B0005 (test RMSE in SOH units, mean ± std over %d seeds)\n" % len(seeds),
          "| Model | RMSE | Params |", "|---|---|---|",
          f"| LSTM-only | {fmt(*lstm['rmse'])} | {lstm['n_params']} |",
          f"| Hybrid LSTM-ANFIS | {fmt(*hyb['rmse'])} | {hyb['n_params']} |",
          f"| Persistence (previous value) | {persist:.4f} | 0 |",
          *([f"| Straight line on rest gap | {linear:.4f} | 2 |"] if base.rest else []),
          f"\nRMSE reduction (hybrid vs LSTM, on mean RMSE): **{red:.1f}%**\n"]
    (out / "benchmark.json").write_text(json.dumps(res, indent=2))
    return res, "\n".join(md)


def ablation(base, data, seeds, out, quick=False):
    soh = data["B0005"]
    seq_lens = [5, 10, 20] if quick else [5, 10, 15, 20, 30]
    hiddens = [8, 32, 64] if quick else [8, 16, 32, 64, 128]
    res, md = {"seq_len": {}, "hidden": {}, "config": {}}, []

    def both(tag, **kw):
        return {m: multi_seed(replace(base, model=m, **kw), soh, seeds) for m in ("lstm", "hybrid")}

    md += ["## Ablation: sequence length (hidden=%d)\n" % base.hidden, "| seq_len | LSTM RMSE | Hybrid RMSE | Δ% |", "|---|---|---|---|"]
    for L in seq_lens:
        r = res["seq_len"][L] = both(L, seq_len=L)
        md.append(f"| {L} | {fmt(*r['lstm']['rmse'])} | {fmt(*r['hybrid']['rmse'])} | {100*(r['lstm']['rmse'][0]-r['hybrid']['rmse'][0])/r['lstm']['rmse'][0]:.1f} |")
    md += ["\n## Ablation: hidden dimension (seq_len=%d)\n" % base.seq_len, "| hidden | LSTM RMSE | Hybrid RMSE | Δ% |", "|---|---|---|---|"]
    for H in hiddens:
        r = res["hidden"][H] = both(H, hidden=H)
        md.append(f"| {H} | {fmt(*r['lstm']['rmse'])} | {fmt(*r['hybrid']['rmse'])} | {100*(r['lstm']['rmse'][0]-r['hybrid']['rmse'][0])/r['lstm']['rmse'][0]:.1f} |")

    configs = {
        "LSTM-only (baseline)": dict(model="lstm"),
        "Hybrid (default: 3 inputs, 3 MFs, learnable MFs)": dict(),
        "Hybrid, frozen MFs": dict(learnable_mf=False),
        "Hybrid, 2 MFs/input": dict(n_mf=2),
        "Hybrid, 4 MFs/input": dict(n_mf=4),
        "Hybrid, 2 ANFIS inputs": dict(n_anfis_inputs=2),
        "Hybrid, 4 ANFIS inputs": dict(n_anfis_inputs=4),
        "Hybrid, 2-layer LSTM": dict(layers=2),
        "LSTM-only, 2-layer": dict(model="lstm", layers=2),
    }
    if quick:
        configs = {k: v for k, v in list(configs.items())[:4]}
    md += ["\n## Ablation: model configuration\n", "| Config | RMSE | Params |", "|---|---|---|"]
    for name, kw in configs.items():
        r = res["config"][name] = multi_seed(replace(base, **kw), soh, seeds)
        md.append(f"| {name} | {fmt(*r['rmse'])} | {r['n_params']} |")
    (out / "ablation.json").write_text(json.dumps(res, indent=2))
    return res, "\n".join(md)


def cross_battery(base, data, seeds, out):
    """(a) train+test separately on each battery; (b) train on B0005, zero-shot on B0006/B0007.
    Same preprocessing everywhere: SOH = Cap/2.0Ah, chronological 70/15/15, min-max fitted on the training battery."""
    res = {"per_battery": {}, "zero_shot_from_B0005": {}}
    md = ["## Cross-battery generalisation (RMSE, mean ± std)\n",
          "### (a) Train and test on each battery's own chronological split\n",
          "| Battery | LSTM | Hybrid |", "|---|---|---|"]
    for b in BATTERIES:
        r = res["per_battery"][b] = {m: multi_seed(replace(base, model=m), data[b], seeds) for m in ("lstm", "hybrid")}
        md.append(f"| {b} | {fmt(*r['lstm']['rmse'])} | {fmt(*r['hybrid']['rmse'])} |")
    others = {b: data[b] for b in BATTERIES if b != "B0005"}
    md += ["\n### (b) Train on B0005 (train split), evaluate on the full B0006 / B0007 series (zero-shot)\n",
           "| Target | LSTM | Hybrid |", "|---|---|---|"]
    z = {m: multi_seed(replace(base, model=m), data["B0005"], seeds, extra=others) for m in ("lstm", "hybrid")}
    res["zero_shot_from_B0005"] = z
    for b in others:
        k = f"zeroshot_{b}"
        md.append(f"| {b} | {fmt(*z['lstm'][k])} | {fmt(*z['hybrid'][k])} |")
    if base.rest:
        md += ["\n### Baselines\n", "| Evaluation | Previous value | Straight line on rest gap |", "|---|---|---|"]
        for b in BATTERIES:
            n = int(round(0.7 * len(data[b])))
            md.append(f"| {b} own test split | {persistence_rmse(data[b], n):.4f} | {linear_rest_rmse(data[b], data[b], n):.4f} |")
        for b in others:
            L = base.seq_len
            md.append(f"| B0005 -> {b} | {persistence_rmse(data[b], L):.4f} | {linear_rest_rmse(data['B0005'], data[b], L):.4f} |")
    (out / "cross_battery.json").write_text(json.dumps(res, indent=2))
    return res, "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["benchmark", "ablation", "cross", "all"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    ap.add_argument("--quick", action="store_true", help="few epochs / reduced grid (smoke test)")
    ap.add_argument("--synthetic", action="store_true", help="synthetic curves; pipeline smoke test ONLY")
    ap.add_argument("--target", choices=["level", "delta"], default="level",
                    help="predict the next SOH, or its change from the last value")
    ap.add_argument("--rest", action="store_true", help="add rest time between discharges as an input")
    a = ap.parse_args()
    if a.rest and (a.target != "delta" or a.synthetic):
        ap.error("--rest needs --target delta and real data")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        print("!! SYNTHETIC DATA: numbers are meaningless and must not be reported !!")
        data = {b: synthetic_soh(168, i, 0.70 - 0.05 * i) for i, b in enumerate(BATTERIES)}
    else:
        data = (load_all_rest if a.rest else load_all)(a.data_dir)
    base = Config(epochs=15 if a.quick else a.epochs, patience=5 if a.quick else Config.patience,
                  target=a.target, rest=a.rest)
    seeds = SEEDS[:a.seeds]
    parts, t0 = [], time.time()
    if a.synthetic:
        parts.append("> **SYNTHETIC DATA – pipeline smoke test, not results.**\n")
    if a.target == "delta":
        base, md = select_delta(base, data, seeds, out)
        parts.append(md); print(md, flush=True)
    for task, fn in (("benchmark", lambda: benchmark(base, data, seeds, out)),
                     ("ablation", lambda: ablation(base, data, seeds, out, a.quick)),
                     ("cross", lambda: cross_battery(base, data, seeds, out))):
        if a.task in (task, "all"):
            _, md = fn(); parts.append(md); print(md, flush=True)
    (out / "report.md").write_text("\n\n".join(parts), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s -> {out}/report.md")


if __name__ == "__main__":
    main()
