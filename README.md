# Battery State-of-Health Prediction with LSTM

Python / PyTorch / NumPy / SciPy implementation that forecasts next-cycle battery State-of-Health (SOH) on NASA PCoE cells B0005, B0006 and B0007.

**Summary:** most sudden SOH recoveries follow a long rest. With the rest time as an input, an LSTM that predicts the change in SOH beats both a previous-value and a straight-line baseline on all five evaluations. Adding an ANFIS layer makes it worse.

## Results
Test RMSE in SOH units (fraction of 2.0 Ah rated capacity), mean over 5 seeds. "Previous value" predicts that SOH does not change. "Straight line" predicts the change as `a + b * log(hours since the previous discharge)`.

### With rest time (`--target delta --rest`)
| Evaluation | LSTM | Hybrid | Straight line | Previous value |
|---|---|---|---|---|
| B0005, own test split | **0.0035** | 0.0045 | 0.0039 | 0.0051 |
| B0006, own test split | **0.0048** | 0.0061 | 0.0063 | 0.0065 |
| B0007, own test split | **0.0029** | 0.0036 | 0.0032 | 0.0042 |
| Trained on B0005, all of B0006 | **0.0082** | 0.0100 | 0.0085 | 0.0119 |
| Trained on B0005, all of B0007 | **0.0038** | 0.0051 | 0.0050 | 0.0063 |

- On B0005 the LSTM's RMSE is 31 % below the previous value, 10 % below the straight line and lower than the hybrid's (which is 29 % higher than the LSTM's).
- The hybrid is worse than the LSTM at every sequence length and hidden size tested. The cause was not investigated.

| Battery | SOH jumps (+0.01 or more) that follow a rest over 8 h |
|---|---|
| B0005 | 7 of 7 |
| B0006 | 7 of 11 |
| B0007 | 7 of 7 |

Only 14 of 167 cycle-to-cycle steps follow such a rest (`python -m soh.rest_analysis`).

### Predicting the change (`--target delta`)
| Evaluation | LSTM | Hybrid | Previous value |
|---|---|---|---|
| B0005, own test split | 0.0052 | 0.0050 | 0.0051 |
| B0006, own test split | 0.0066 | 0.0078 | 0.0065 |
| B0007, own test split | 0.0042 | 0.0042 | 0.0042 |
| Trained on B0005, all of B0006 | 0.0113 | 0.0113 | 0.0119 |
| Trained on B0005, all of B0007 | 0.0061 | 0.0061 | 0.0063 |

- On B0005 the hybrid's RMSE is 3.4 % lower than the LSTM's. Across the sequence-length and hidden-size ablations the difference ranges from about -1 % to +4.5 %.
- Input representation and learning rate were chosen on B0005's validation block; the four options scored almost the same. The idea of predicting the change came after seeing the first test results, so this is not a fully blind evaluation.

### Predicting SOH directly (default, `--target level`)
| Evaluation | LSTM | Hybrid | Previous value |
|---|---|---|---|
| B0005, own test split | 0.0333 | 0.0495 | 0.0051 |
| B0006, own test split | 0.0403 | 0.0651 | 0.0065 |
| B0007, own test split | 0.0314 | 0.0419 | 0.0042 |
| Trained on B0005, all of B0006 | 0.0378 | 0.1212 | 0.0119 |
| Trained on B0005, all of B0007 | 0.0117 | 0.1218 | 0.0063 |

The test cycles have lower SOH than anything seen in training, and the models do not extrapolate: on B0005 the hybrid's prediction is almost flat (seed 0 plot). The bounded `tanh` inputs to ANFIS are a likely cause, but this was not tested separately.

Full tables, including standard deviations and ablations, are in `results_rest/report.md`, `results_delta/report.md` and `results/report.md`.

## Code map
| Part | Where |
|---|---|
| Hybrid LSTM-ANFIS on NASA B0005 sequential degradation data | `soh/models.py` (`HybridLSTMANFIS`, `ANFIS`), `soh/data.py` |
| Benchmark vs LSTM-only over 5 random seeds, mean ± std RMSE, % reduction | `python -m soh.run benchmark` → `results/benchmark.json` |
| Ablations: sequence length, hidden dimension, model configuration | `python -m soh.run ablation` → `results/ablation.json` |
| Cross-battery generalisation B0005 / B0006 / B0007, identical preprocessing | `python -m soh.run cross` → `results/cross_battery.json` |
| Rest time vs SOH recovery | `python -m soh.rest_analysis` |

## Getting the data
Download the NASA PCoE "Battery Data Set" (https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
unzip, and place `B0005.mat`, `B0006.mat`, `B0007.mat` in `data/`.

## Run
```bash
pip install -r requirements.txt
pytest -q                                   # loader/windowing/ANFIS unit tests
python -m soh.run all --data-dir data --out results      # predict SOH directly
python -m soh.plots --data-dir data --out results        # figures
python -m soh.run all --target delta --data-dir data --out results_delta   # predict the change
python -m soh.plots --data-dir data --out results_delta
python -m soh.run all --target delta --rest --data-dir data --out results_rest   # add rest time
python -m soh.plots --data-dir data --out results_rest
python -m soh.rest_analysis --data-dir data               # jumps vs rest
python -m soh.run all --synthetic --quick --out /tmp/smoke   # pipeline smoke test only
```
On Windows, set `PYTHONIOENCODING=utf-8` if you redirect or pipe the output of `soh.run`.

## Specification
The settings below describe the default `--target level`; differences for `delta` and `--rest` are listed last.

- **Target**: SOH_k = discharge capacity of cycle k / 2.0 Ah (rated). One value per discharge cycle.
- **Task**: previous `seq_len` SOH values → next-cycle SOH (default `seq_len=10`).
- **Split**: chronological 70 % train (last 15 % of train windows = validation for early stopping) / 30 % test. Min-max scaler fitted on train only. Test region is identical for every `seq_len`.
- **Metric**: RMSE in SOH units (fraction of rated capacity), on the test region.
- **LSTM baseline**: 1-layer LSTM(hidden=32) → Linear.
- **Hybrid**: same LSTM → Linear(hidden→3) → tanh → ANFIS. ANFIS = first-order Takagi-Sugeno, Gaussian MFs (learnable centres/widths), grid partition (3 MFs × 3 inputs = 27 rules), trained end-to-end by backprop.
- **Training**: Adam lr 5e-3, MSE, batch 16, ≤400 epochs, early stopping (patience 40), grad-clip 1.0, ReduceLROnPlateau.
- **Seeds**: 0–4. Std is the sample std (ddof=1). Reduction = (RMSE_lstm − RMSE_hybrid) / RMSE_lstm on mean RMSE.
- **Ablations**: seq_len ∈ {5,10,15,20,30}; hidden ∈ {8,16,32,64,128} (both models); configs: LSTM-only, hybrid default, frozen MFs, 2/4 MFs, 2/4 ANFIS inputs, 2-layer LSTM (hybrid and baseline).
- **Cross-battery**: (a) each battery trained/tested on its own split; (b) trained on B0005, evaluated zero-shot on all of B0006/B0007 with B0005's scaler. B0006 fades deeper than B0005, so (b) includes out-of-range SOH.
- **`--target delta`**: the target is SOH_k − SOH_{k−1}, divided by the RMS one-step change in the training region (in place of min-max scaling). Inputs are the past values relative to the last one, or their step-to-step differences. Representation and learning rate (5e-3 or 1e-3) are selected by validation RMSE on B0005, averaged over both models.
- **`--rest`** (needs `--target delta`): a second input channel holds log hours between discharge starts, standardised with training-region statistics. At each past step it is the gap before the following cycle, so the last step is the gap before the cycle being predicted. The straight-line baseline is fitted on the training region of the training battery.

## Status and limitations
- Run with Python 3.11.9 and PyTorch 2.10.0 (CPU) on Windows. Unit tests pass (13).
- The NASA `.mat` files must be placed in `data/` (see above).
- **Not a blind evaluation:** predicting the change and adding rest time were both chosen after looking at earlier results or whole series, including test cycles. Settings within each run were selected on validation data only.
- **Small test sets:** about 50 cycles and 3 to 4 jumps per battery. The spread across seeds does not reflect this uncertainty. The three batteries appear to share a test schedule, so they are not independent confirmations.
- `--rest` assumes the rest time is known when the prediction is made.
