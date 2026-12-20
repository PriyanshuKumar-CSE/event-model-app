# Dataset sim_v2

Simulated by event-model 0.4.0, seed 2, in 0 s. Settings: config.yaml in this folder.
Period: 2025-01-01 for 540 days. Times are stored in UTC.

## Size

| | count |
|---|---|
| sites | 6,000 (train 4800, val 600, test 600) |
| contractors | 754 |
| tasks | 1,203 |
| events (stored, without TICK / DUE_PASSED) | 8,044 |
| events per task, p10 / p50 / p90 | 5.0 / 6.0 / 10.0 |

## Mix

| task type | tasks |
|---|---|
| ravelling_treatment | 588 |
| pothole_patching | 473 |
| crack_sealing | 127 |
| edge_repair | 15 |

| priority | tasks |
|---|---|
| medium | 725 |
| high | 390 |
| low | 88 |

| state at the end of the period | tasks |
|---|---|
| VERIFIED | 1,168 |
| CANCELLED | 24 |
| open at horizon | 11 |

## Injected anomalies (labels.parquet, for evaluation only)

| anomaly | tasks |
|---|---|
| none | 1,164 |
| A1_stalled | 15 |
| A2_done_no_evidence | 10 |
| A3_too_fast | 10 |
| A5_odd_sequence | 4 |

## Checks against real phyOS figures

| figure | simulated | real |
|---|---|---|
| minutes per work visit, p10 / p50 / p90 | 7.3 / 59.8 / 379.5 | 4.85 / 57.8 / 437.6 (UPRRDA traversals) |

## Normal tasks: hours from raised to first done report

| priority | p10 / p50 / p90 | done by due date |
|---|---|---|
| high | 29.1 / 66.6 / 184.4 | 64% |
| medium | 63.6 / 137.5 / 286.8 | 72% |
| low | 114.2 / 221.4 / 498.1 | 77% |

Columns starting with `hidden_` drive the simulator; the model never reads them.
