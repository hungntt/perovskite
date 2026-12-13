**Paired comparisons (bootstrap CI over compositions, Wilcoxon signed-rank)**

| comparison | MAE a | MAE b | Δ MAE [95% CI] | a better on | p (Wilcoxon) | n |
|---|---|---|---|---|---|---|
| P2 vs P6, primary subset: site_compact_sf vs composition-only (contribution (i)) | 0.100 | 0.120 | -0.020 [-0.024, -0.016] | 58% | 1.4e-24 | 2694 |
| P2 vs P6, primary subset: site_compact_magpie vs composition-only | 0.097 | 0.120 | -0.023 [-0.026, -0.019] | 59% | 6.2e-37 | 2694 |
| P4, full set per row: site_compact_sf vs composition-only | 0.169 | 0.352 | -0.182 [-0.192, -0.173] | 81% | 7.3e-262 | 2694 |
| P2: site_compact_sf vs site_compact (Emery geometry; does dropping it cost anything?) | 0.100 | 0.102 | -0.002 [-0.005, +0.001] | 51% | 7.6e-02 | 2694 |
| P2: site_compact_sf vs site_compact_magpie (does rule-based geometry add anything?) | 0.100 | 0.097 | +0.003 [+0.000, +0.005] | 49% | 1.2e-01 | 2694 |
