**Benchmark on feature set site_compact_sf (out-of-fold)**

| protocol | model | n | MAE (eV/atom) | RMSE (eV/atom) | R² |
|---|---|---|---|---|---|
| P1 random rows | LightGBM | 2694 | 0.106 ± 0.008 | 0.162 ± 0.017 | 0.965 ± 0.008 |
| P1 random rows | Random forest | 2694 | 0.141 ± 0.008 | 0.201 ± 0.015 | 0.946 ± 0.010 |
| P1 random rows | XGBoost | 2694 | 0.112 ± 0.006 | 0.169 ± 0.014 | 0.962 ± 0.008 |
| P2 min of both orders (headline) | LightGBM | 2694 | 0.100 ± 0.006 | 0.154 ± 0.018 | 0.968 ± 0.009 |
| P2 min of both orders (headline) | Random forest | 2694 | 0.130 ± 0.004 | 0.183 ± 0.014 | 0.956 ± 0.008 |
| P2 min of both orders (headline) | XGBoost | 2694 | 0.101 ± 0.006 | 0.154 ± 0.019 | 0.968 ± 0.009 |
| P3 group k-fold by composition | LightGBM | 2694 | 0.123 ± 0.005 | 0.193 ± 0.011 | 0.951 ± 0.007 |
| P3 group k-fold by composition | Random forest | 2694 | 0.150 ± 0.009 | 0.218 ± 0.016 | 0.937 ± 0.012 |
| P3 group k-fold by composition | XGBoost | 2694 | 0.126 ± 0.003 | 0.195 ± 0.011 | 0.950 ± 0.008 |
| P4 order classification + regression | LightGBM | 5276 | 0.169 ± 0.012 | 0.306 ± 0.028 | 0.902 ± 0.018 |
| P4 order classification + regression | Random forest | 5276 | 0.199 ± 0.010 | 0.323 ± 0.021 | 0.891 ± 0.015 |
| P4 order classification + regression | XGBoost | 5276 | 0.169 ± 0.011 | 0.303 ± 0.028 | 0.904 ± 0.018 |

Five-fold cross-validation, mean ± std over folds. The deployed K=10 ensemble of LightGBM on `site_compact_sf` reaches P2 MAE 0.105 eV/atom, R² 0.968.
