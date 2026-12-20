# Report: v2_5m

Data `sim_v2`, split `test`: sites the model never saw in training. 6.7M parameters; best checkpoint at step 14000 (validation loss 4.8178). Trained with code 0.4.0, evaluated with code 0.4.0.

## Next event (lower NLL is better)

| | model | Markov baseline |
|---|---|---|
| accuracy | 0.762 | 0.633 |
| top-3 accuracy | 0.996 | 0.981 |
| NLL | 0.521 | 0.802 |
| time to next event, NLL | 0.888 | 1.354 |

## Time to done, predicted at the task's first event

Typical error factor: 2.0 means the median prediction is typically within 2x of the real time. Coverage: share of real times inside the predicted 10-90% range (target 0.80). C-index: how well tasks are ranked by duration (0.5 chance, 1.0 perfect).

| | model | median by type | gradient boosting |
|---|---|---|---|
| typical error factor | 1.45 | 1.53 | 1.48 |
| coverage 10-90% | 0.86 | 0.87 | 0.88 |
| C-index | 0.70 | 0.65 | 0.69 |

## Anomalies: PR-AUC (higher is better; the base rate is what random scoring gets)

Verify would run rules and model together, so the columns that matter most are the last two: does adding the model to the rules catch more than adding Markov does?

| anomaly | tasks | base rate | model | Markov | rules | rules + Markov | rules + model |
|---|---|---|---|---|---|---|---|
| overall | 1980 | 0.040 | 0.646 | 0.379 | 0.523 | 0.770 | 0.841 |
| A1_stalled | 706 | 0.015 | 0.598 | 0.789 | 0.094 | 0.789 | 0.598 |
| A2_done_no_evidence | 501 | 0.010 | 0.581 | 0.053 | 1.000 | 1.000 | 1.000 |
| A3_too_fast | 395 | 0.008 | 0.132 | 0.007 | 0.008 | 0.007 | 0.132 |
| A5_odd_sequence | 194 | 0.004 | 0.004 | 0.004 | 1.000 | 1.000 | 1.000 |
| A6_reject_loop | 184 | 0.004 | 0.327 | 0.038 | 0.995 | 0.995 | 0.995 |

The model's score is the strongest of its 4 signals (by percentile rank). Each one alone:

| anomaly | surprise (odd event) | stalled (not done after this long) | too fast (done this soon) | little work (at done) | model (strongest) |
|---|---|---|---|---|---|
| overall | 0.327 | 0.353 | 0.400 | 0.472 | 0.646 |
| A1_stalled | 0.408 | 0.912 | 0.015 | 0.015 | 0.598 |
| A2_done_no_evidence | 0.088 | 0.005 | 0.826 | 0.998 | 0.581 |
| A3_too_fast | 0.035 | 0.005 | 0.266 | 0.425 | 0.132 |
| A5_odd_sequence | 0.005 | 0.006 | 0.004 | 0.005 | 0.004 |
| A6_reject_loop | 0.037 | 0.002 | 0.592 | 0.988 | 0.327 |

## Verdict

- beats: next event NLL vs Markov
- beats: time-to-done C-index vs best baseline
- beats: anomaly PR-AUC: rules + model vs rules alone and rules + Markov

Beats the baselines on 3 of 3.

Line for VERSIONS.md:

| v2_5m | sim_v2 | small_5m | 6.7M | 0.762 | 0.70 | 0.598 | 0.132 | 0.841 | 3/3 | evaluated with code 0.4.0 |
