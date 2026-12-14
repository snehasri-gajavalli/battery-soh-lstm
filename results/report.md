## Benchmark on B0005 (test RMSE in SOH units, mean ± std over 5 seeds)

| Model | RMSE | Params |
|---|---|---|
| LSTM-only | 0.0333 ± 0.0096 | 4513 |
| Hybrid LSTM-ANFIS | 0.0495 ± 0.0037 | 4705 |

RMSE reduction (hybrid vs LSTM, on mean RMSE): **-48.4%**


## Ablation: sequence length (hidden=32)

| seq_len | LSTM RMSE | Hybrid RMSE | Δ% |
|---|---|---|---|
| 5 | 0.0316 ± 0.0089 | 0.0520 ± 0.0052 | -64.8 |
| 10 | 0.0333 ± 0.0096 | 0.0495 ± 0.0037 | -48.4 |
| 15 | 0.0363 ± 0.0075 | 0.0495 ± 0.0038 | -36.3 |
| 20 | 0.0337 ± 0.0053 | 0.0495 ± 0.0038 | -46.8 |
| 30 | 0.0341 ± 0.0064 | 0.0472 ± 0.0032 | -38.4 |

## Ablation: hidden dimension (seq_len=10)

| hidden | LSTM RMSE | Hybrid RMSE | Δ% |
|---|---|---|---|
| 8 | 0.0342 ± 0.0087 | 0.0510 ± 0.0042 | -49.3 |
| 16 | 0.0400 ± 0.0095 | 0.0498 ± 0.0033 | -24.3 |
| 32 | 0.0333 ± 0.0096 | 0.0495 ± 0.0037 | -48.4 |
| 64 | 0.0252 ± 0.0079 | 0.0556 ± 0.0044 | -120.4 |
| 128 | 0.0134 ± 0.0027 | 0.0724 ± 0.0149 | -439.4 |

## Ablation: model configuration

| Config | RMSE | Params |
|---|---|---|
| LSTM-only (baseline) | 0.0333 ± 0.0096 | 4513 |
| Hybrid (default: 3 inputs, 3 MFs, learnable MFs) | 0.0495 ± 0.0037 | 4705 |
| Hybrid, frozen MFs | 0.0492 ± 0.0036 | 4705 |
| Hybrid, 2 MFs/input | 0.0490 ± 0.0049 | 4623 |
| Hybrid, 4 MFs/input | 0.0508 ± 0.0041 | 4859 |
| Hybrid, 2 ANFIS inputs | 0.0519 ± 0.0039 | 4585 |
| Hybrid, 4 ANFIS inputs | 0.0503 ± 0.0022 | 5041 |
| Hybrid, 2-layer LSTM | 0.0531 ± 0.0040 | 13153 |
| LSTM-only, 2-layer | 0.0383 ± 0.0060 | 12961 |

## Cross-battery generalisation (RMSE, mean ± std)

### (a) Train and test on each battery's own chronological split

| Battery | LSTM | Hybrid |
|---|---|---|
| B0005 | 0.0333 ± 0.0096 | 0.0495 ± 0.0037 |
| B0006 | 0.0403 ± 0.0078 | 0.0651 ± 0.0075 |
| B0007 | 0.0314 ± 0.0063 | 0.0419 ± 0.0031 |

### (b) Train on B0005 (train split), evaluate on the full B0006 / B0007 series (zero-shot)

| Target | LSTM | Hybrid |
|---|---|---|
| B0006 | 0.0378 ± 0.0055 | 0.1212 ± 0.0015 |
| B0007 | 0.0117 ± 0.0034 | 0.1218 ± 0.0033 |