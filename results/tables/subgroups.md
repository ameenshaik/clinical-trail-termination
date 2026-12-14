### Test PR-AUC by phase

| Phase | Trials | Terminated (random PR-AUC) | Logistic regression | Linear SVM | RBF SVM | Random forest | Gradient boosting | DNN (MLP) |
|---|---|---|---|---|---|---|---|---|
| PHASE1/PHASE2 | 1,910 | 0.246 | 0.348 | 0.348 | 0.354 | 0.422 | 0.393 | 0.357 |
| PHASE2 | 7,003 | 0.206 | 0.286 | 0.284 | 0.276 | 0.299 | 0.301 | 0.286 |
| EARLY_PHASE1 | 888 | 0.144 | 0.265 | 0.263 | 0.254 | 0.282 | 0.250 | 0.269 |
| PHASE3 | 4,391 | 0.140 | 0.170 | 0.174 | 0.184 | 0.209 | 0.212 | 0.203 |
| PHASE4 | 4,222 | 0.137 | 0.201 | 0.203 | 0.207 | 0.233 | 0.249 | 0.230 |
| PHASE2/PHASE3 | 801 | 0.136 | 0.216 | 0.220 | 0.206 | 0.260 | 0.214 | 0.227 |
| PHASE1 | 6,882 | 0.131 | 0.275 | 0.272 | 0.271 | 0.280 | 0.279 | 0.279 |
| MISSING | 36,964 | 0.079 | 0.148 | 0.151 | 0.142 | 0.149 | 0.153 | 0.158 |

### Test PR-AUC by lead sponsor

| Lead sponsor | Trials | Terminated (random PR-AUC) | Logistic regression | Linear SVM | RBF SVM | Random forest | Gradient boosting | DNN (MLP) |
|---|---|---|---|---|---|---|---|---|
| NIH | 475 | 0.200 | 0.338 | 0.324 | 0.319 | 0.311 | 0.334 | 0.325 |
| NETWORK | 258 | 0.163 | 0.235 | 0.236 | 0.339 | 0.278 | 0.335 | 0.345 |
| INDUSTRY | 16,009 | 0.142 | 0.238 | 0.244 | 0.232 | 0.286 | 0.274 | 0.269 |
| FED | 626 | 0.115 | 0.210 | 0.207 | 0.193 | 0.223 | 0.199 | 0.201 |
| OTHER | 44,371 | 0.104 | 0.220 | 0.220 | 0.210 | 0.226 | 0.227 | 0.226 |
| OTHER_GOV | 1,271 | 0.052 | 0.085 | 0.083 | 0.088 | 0.074 | 0.083 | 0.081 |

Groups with fewer than 200 trials or 20 terminations are left out. Compare each PR-AUC with that group's own random baseline.
