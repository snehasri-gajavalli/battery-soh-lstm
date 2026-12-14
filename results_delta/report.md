## Setting selection (validation RMSE on B0005; test region not used)

| Inputs | lr | LSTM | Hybrid | Mean |
|---|---|---|---|---|
| rel | 0.005 | 0.0035 | 0.0035 | 0.0035 |
| rel | 0.001 | 0.0035 | 0.0036 | 0.0036 |
| diff | 0.005 | 0.0035 | 0.0036 | 0.0035 |
| diff | 0.001 | 0.0035 | 0.0036 | 0.0035 |

Chosen: inputs=rel, lr=0.005


## Benchmark on B0005 (test RMSE in SOH units, mean ± std over 5 seeds)

| Model | RMSE | Params |
|---|---|---|
| LSTM-only | 0.0052 ± 0.0001 | 4513 |
| Hybrid LSTM-ANFIS | 0.0050 ± 0.0000 | 4705 |
| Persistence (previous value) | 0.0051 | 0 |

RMSE reduction (hybrid vs LSTM, on mean RMSE): **3.4%**


## Ablation: sequence length (hidden=32)

| seq_len | LSTM RMSE | Hybrid RMSE | Δ% |
|---|---|---|---|
| 5 | 0.0051 ± 0.0001 | 0.0052 ± 0.0001 | -0.8 |
| 10 | 0.0052 ± 0.0001 | 0.0050 ± 0.0000 | 3.4 |
| 15 | 0.0051 ± 0.0001 | 0.0050 ± 0.0001 | 2.1 |
| 20 | 0.0054 ± 0.0001 | 0.0052 ± 0.0001 | 3.2 |
| 30 | 0.0055 ± 0.0002 | 0.0052 ± 0.0002 | 4.5 |

## Ablation: hidden dimension (seq_len=10)

| hidden | LSTM RMSE | Hybrid RMSE | Δ% |
|---|---|---|---|
| 8 | 0.0051 ± 0.0001 | 0.0051 ± 0.0000 | -0.3 |
| 16 | 0.0051 ± 0.0001 | 0.0051 ± 0.0000 | 0.5 |
| 32 | 0.0052 ± 0.0001 | 0.0050 ± 0.0000 | 3.4 |
| 64 | 0.0051 ± 0.0001 | 0.0049 ± 0.0001 | 4.3 |
| 128 | 0.0051 ± 0.0002 | 0.0051 ± 0.0001 | -0.9 |

## Ablation: model configuration

| Config | RMSE | Params |
|---|---|---|
| LSTM-only (baseline) | 0.0052 ± 0.0001 | 4513 |
| Hybrid (default: 3 inputs, 3 MFs, learnable MFs) | 0.0050 ± 0.0000 | 4705 |
| Hybrid, frozen MFs | 0.0050 ± 0.0000 | 4705 |
| Hybrid, 2 MFs/input | 0.0050 ± 0.0000 | 4623 |
| Hybrid, 4 MFs/input | 0.0050 ± 0.0000 | 4859 |
| Hybrid, 2 ANFIS inputs | 0.0050 ± 0.0000 | 4585 |
| Hybrid, 4 ANFIS inputs | 0.0050 ± 0.0001 | 5041 |
| Hybrid, 2-layer LSTM | 0.0050 ± 0.0000 | 13153 |
| LSTM-only, 2-layer | 0.0051 ± 0.0001 | 12961 |

## Cross-battery generalisation (RMSE, mean ± std)

### (a) Train and test on each battery's own chronological split

| Battery | LSTM | Hybrid |
|---|---|---|
| B0005 | 0.0052 ± 0.0001 | 0.0050 ± 0.0000 |
| B0006 | 0.0066 ± 0.0004 | 0.0078 ± 0.0007 |
| B0007 | 0.0042 ± 0.0000 | 0.0042 ± 0.0000 |

### (b) Train on B0005 (train split), evaluate on the full B0006 / B0007 series (zero-shot)

| Target | LSTM | Hybrid |
|---|---|---|
| B0006 | 0.0113 ± 0.0000 | 0.0113 ± 0.0000 |
| B0007 | 0.0061 ± 0.0001 | 0.0061 ± 0.0000 |