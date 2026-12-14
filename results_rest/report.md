## Setting selection (validation RMSE on B0005; test region not used)

| Inputs | lr | LSTM | Hybrid | Mean |
|---|---|---|---|---|
| rel | 0.005 | 0.0026 | 0.0030 | 0.0028 |
| rel | 0.001 | 0.0026 | 0.0030 | 0.0028 |
| diff | 0.005 | 0.0030 | 0.0030 | 0.0030 |
| diff | 0.001 | 0.0030 | 0.0030 | 0.0030 |

Chosen: inputs=rel, lr=0.001


## Benchmark on B0005 (test RMSE in SOH units, mean ± std over 5 seeds)

| Model | RMSE | Params |
|---|---|---|
| LSTM-only | 0.0035 ± 0.0001 | 4641 |
| Hybrid LSTM-ANFIS | 0.0045 ± 0.0001 | 4833 |
| Persistence (previous value) | 0.0051 | 0 |
| Straight line on rest gap | 0.0039 | 2 |

RMSE reduction (hybrid vs LSTM, on mean RMSE): **-28.6%**


## Ablation: sequence length (hidden=32)

| seq_len | LSTM RMSE | Hybrid RMSE | Δ% |
|---|---|---|---|
| 5 | 0.0036 ± 0.0001 | 0.0045 ± 0.0001 | -26.5 |
| 10 | 0.0035 ± 0.0001 | 0.0045 ± 0.0001 | -28.6 |
| 15 | 0.0034 ± 0.0001 | 0.0044 ± 0.0001 | -28.9 |
| 20 | 0.0041 ± 0.0003 | 0.0047 ± 0.0002 | -14.7 |
| 30 | 0.0044 ± 0.0005 | 0.0047 ± 0.0001 | -5.6 |

## Ablation: hidden dimension (seq_len=10)

| hidden | LSTM RMSE | Hybrid RMSE | Δ% |
|---|---|---|---|
| 8 | 0.0041 ± 0.0002 | 0.0043 ± 0.0001 | -5.4 |
| 16 | 0.0039 ± 0.0003 | 0.0044 ± 0.0002 | -12.5 |
| 32 | 0.0035 ± 0.0001 | 0.0045 ± 0.0001 | -28.6 |
| 64 | 0.0035 ± 0.0001 | 0.0045 ± 0.0002 | -27.7 |
| 128 | 0.0036 ± 0.0001 | 0.0046 ± 0.0001 | -29.1 |

## Ablation: model configuration

| Config | RMSE | Params |
|---|---|---|
| LSTM-only (baseline) | 0.0035 ± 0.0001 | 4641 |
| Hybrid (default: 3 inputs, 3 MFs, learnable MFs) | 0.0045 ± 0.0001 | 4833 |
| Hybrid, frozen MFs | 0.0045 ± 0.0001 | 4833 |
| Hybrid, 2 MFs/input | 0.0044 ± 0.0001 | 4751 |
| Hybrid, 4 MFs/input | 0.0045 ± 0.0002 | 4987 |
| Hybrid, 2 ANFIS inputs | 0.0045 ± 0.0002 | 4713 |
| Hybrid, 4 ANFIS inputs | 0.0044 ± 0.0001 | 5169 |
| Hybrid, 2-layer LSTM | 0.0045 ± 0.0001 | 13281 |
| LSTM-only, 2-layer | 0.0034 ± 0.0001 | 13089 |

## Cross-battery generalisation (RMSE, mean ± std)

### (a) Train and test on each battery's own chronological split

| Battery | LSTM | Hybrid |
|---|---|---|
| B0005 | 0.0035 ± 0.0001 | 0.0045 ± 0.0001 |
| B0006 | 0.0048 ± 0.0002 | 0.0061 ± 0.0005 |
| B0007 | 0.0029 ± 0.0001 | 0.0036 ± 0.0002 |

### (b) Train on B0005 (train split), evaluate on the full B0006 / B0007 series (zero-shot)

| Target | LSTM | Hybrid |
|---|---|---|
| B0006 | 0.0082 ± 0.0001 | 0.0100 ± 0.0002 |
| B0007 | 0.0038 ± 0.0000 | 0.0051 ± 0.0001 |

### Baselines

| Evaluation | Previous value | Straight line on rest gap |
|---|---|---|
| B0005 own test split | 0.0051 | 0.0039 |
| B0006 own test split | 0.0065 | 0.0063 |
| B0007 own test split | 0.0042 | 0.0032 |
| B0005 -> B0006 | 0.0119 | 0.0085 |
| B0005 -> B0007 | 0.0063 | 0.0050 |