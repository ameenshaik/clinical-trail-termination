| Model | Brier score (lower = better) | Mean predicted probability | Observed termination rate |
|---|---|---|---|
| Logistic regression | 0.0959 | 0.0853 | 0.1136 |
| Random forest | 0.0943 | 0.1040 | 0.1136 |
| Gradient boosting | 0.0945 | 0.0932 | 0.1136 |
| DNN (MLP) | 0.1751 | 0.3656 | 0.1136 |
| Constant base rate (reference) | 0.1007 | 0.1136 | 0.1136 |

SVMs are left out: their scores are distances to the boundary, not probabilities.
