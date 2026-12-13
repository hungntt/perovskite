# ML benchmark: ΔHf of ABO3 perovskites

Dataset v1.1, parquet sha256 `0c2e5a30255a39284e93a6f4a50b7d066c40cb9e414de494369cad82b809e0e1`. 5-fold CV, folds grouped by composition and stored in the dataset. Mean ± std over the 5 folds, eV/atom. Per-fold numbers: `benchmark.csv`.

## Phase 2b: structure-free geometry (dataset v1.1)

Every input of `site_compact_sf` and `site_compact_magpie` is computed from the two element symbols and their site (`features_from_symbols`). `site_compact` carries Emery's radii and valences, which most likely derive from relaxed structures, so it is a diagnostic and is never deployed. LightGBM, composition-grouped 5-fold CV.

| feature set | protocol | MAE (primary subset) | R² | P4 MAE (full set) | P4 R² |
|---|---|---|---|---|---|
| site_compact_sf (rule-based geometry) | P2 | 0.100 ± 0.006 | 0.968 | 0.169 ± 0.012 | 0.902 |
| site_compact_magpie (Magpie only) | P2 | 0.097 ± 0.007 | 0.969 | 0.164 ± 0.013 | 0.909 |
| site_compact (Emery geometry, diagnostic) | P2 | 0.102 ± 0.006 | 0.969 | 0.170 ± 0.013 | 0.906 |
| composition-only Magpie (baseline) | P6 | 0.120 ± 0.006 | 0.960 | 0.352 ± 0.012 | 0.768 |

Paired differences in MAE (A - B; negative = A better), per-composition absolute errors, bootstrap over compositions (2,000 resamples, seed 0) for the 95% CI, Wilcoxon signed-rank p-value:

| comparison | MAE A | MAE B | A - B [95% CI] | relative | A better on | p (Wilcoxon) | n comp. |
|---|---|---|---|---|---|---|---|
| P2 vs P6, primary subset: site_compact_sf vs composition-only (contribution (i)) | 0.1001 | 0.1200 | -0.0199 [-0.0238, -0.0160] | -16.6% | 58% | 1.4e-24 | 2694 |
| P2 vs P6, primary subset: site_compact_magpie vs composition-only | 0.0975 | 0.1200 | -0.0225 [-0.0264, -0.0188] | -18.8% | 59% | 6.2e-37 | 2694 |
| P4, full set per row: site_compact_sf vs composition-only | 0.1694 | 0.3516 | -0.1822 [-0.1916, -0.1730] | -51.8% | 81% | 7.3e-262 | 2694 |
| P2: site_compact_sf vs site_compact (Emery geometry; does dropping it cost anything?) | 0.1001 | 0.1019 | -0.0018 [-0.0046, +0.0011] | -1.7% | 51% | 0.076 | 2694 |
| P2: site_compact_sf vs site_compact_magpie (does rule-based geometry add anything?) | 0.1001 | 0.0975 | +0.0026 [+0.0000, +0.0053] | +2.7% | 49% | 0.12 | 2694 |

### Deployment decision

**Deployed feature set: `site_compact_sf`.** LightGBM P2 MAE: site_compact_sf 0.1001 vs site_compact_magpie 0.0975 (difference +0.0026; rule: deploy site_compact_sf if within 0.01 eV/atom of site_compact_magpie, otherwise site_compact_magpie) -> site_compact_sf. Emery-geometry sets are never deployed.

`rA_sf` etc. are the Shannon radii of the rule-assigned oxidation states; where no charge-balanced assignment exists (33% of grid pairs, see `data/DATA_CARD.md` §11b) they are NaN and the trees handle it.

### Uncertainty method

Candidates compared on the P2 chosen order (the order the system reports). Tertile levels use each method's own out-of-fold std over all rows. Uncertainty is a relative measure, not a confidence interval, whichever method wins.

| method | Spearman ρ (P2 chosen order) | Spearman ρ (per row) | P2 MAE of the mean | MAE low / medium / high | tertiles | p95 |
|---|---|---|---|---|---|---|
| seed ensemble (current) | 0.330 | 0.484 | 0.0984 | 0.072 / 0.114 / 0.146 | 0.0178, 0.0277 | 0.0517 |
| composition-bootstrap ensemble **(chosen)** | 0.438 | 0.592 | 0.1051 | 0.068 / 0.124 / 0.175 | 0.0520, 0.0905 | 0.2385 |
| RF tree std on the seed-ensemble mean | 0.364 | 0.522 | 0.0984 | 0.067 / 0.111 / 0.154 | 0.2341, 0.3449 | 0.6333 |

Decision: composition-bootstrap ensemble beats the seed ensemble by +0.108 Spearman on the P2 chosen order (margin 0.02).

## Target check (proposal §12.2(2))

Target: MAE ≤ 0.15 eV/atom and R² ≥ 0.9 on 5-fold, composition-grouped CV of the primary subset. P2 is the leak-free headline; P1 is the literal reading of the proposal (the A/B order is chosen by the label).

| protocol | feature set | model | MAE | R² | target |
|---|---|---|---|---|---|
| P2 | site_compact_sf | RF | 0.130 | 0.956 | PASS |
| P2 | site_compact_sf | LightGBM | 0.100 | 0.968 | PASS |
| P2 | site_compact_sf | XGBoost | 0.101 | 0.968 | PASS |
| P2 | site_compact_magpie | RF | 0.125 | 0.958 | PASS |
| P2 | site_compact_magpie | LightGBM | 0.097 | 0.969 | PASS |
| P2 | site_compact_magpie | XGBoost | 0.097 | 0.969 | PASS |
| P2 | site_full_sf | RF | 0.129 | 0.956 | PASS |
| P2 | site_full_sf | LightGBM | 0.099 | 0.969 | PASS |
| P2 | site_full_sf | XGBoost | 0.101 | 0.968 | PASS |
| P2 | site_full | RF | 0.132 | 0.954 | PASS |
| P2 | site_full | LightGBM | 0.098 | 0.970 | PASS |
| P2 | site_full | XGBoost | 0.100 | 0.969 | PASS |
| P2 | site_compact | RF | 0.134 | 0.954 | PASS |
| P2 | site_compact | LightGBM | 0.102 | 0.969 | PASS |
| P2 | site_compact | XGBoost | 0.102 | 0.969 | PASS |
| P2 | site_magpie_only | LightGBM | 0.094 | 0.971 | PASS |
| P1 | site_compact_sf | RF | 0.141 | 0.946 | PASS |
| P1 | site_compact_sf | LightGBM | 0.106 | 0.965 | PASS |
| P1 | site_compact_sf | XGBoost | 0.112 | 0.962 | PASS |
| P1 | site_compact_magpie | RF | 0.136 | 0.949 | PASS |
| P1 | site_compact_magpie | LightGBM | 0.102 | 0.966 | PASS |
| P1 | site_compact_magpie | XGBoost | 0.105 | 0.965 | PASS |
| P1 | site_full_sf | RF | 0.147 | 0.942 | PASS |
| P1 | site_full_sf | LightGBM | 0.106 | 0.965 | PASS |
| P1 | site_full_sf | XGBoost | 0.111 | 0.962 | PASS |
| P1 | site_full | RF | 0.151 | 0.941 | FAIL |
| P1 | site_full | LightGBM | 0.109 | 0.966 | PASS |
| P1 | site_full | XGBoost | 0.114 | 0.964 | PASS |
| P1 | site_compact | RF | 0.145 | 0.945 | PASS |
| P1 | site_compact | LightGBM | 0.108 | 0.966 | PASS |
| P1 | site_compact | XGBoost | 0.112 | 0.964 | PASS |
| P1 | site_magpie_only | LightGBM | 0.099 | 0.967 | PASS |

## Benchmark: protocol × feature set × model

### P2: **primary subset, min over both orders (headline, leak-free)**

| feature set | model | n | MAE | RMSE | R² |
|---|---|---|---|---|---|
| site_compact_sf | RF | 2694 | 0.130 ± 0.004 | 0.183 ± 0.014 | 0.956 ± 0.008 |
| site_compact_sf | LightGBM | 2694 | 0.100 ± 0.006 | 0.154 ± 0.018 | 0.968 ± 0.009 |
| site_compact_sf | XGBoost | 2694 | 0.101 ± 0.006 | 0.154 ± 0.019 | 0.968 ± 0.009 |
| site_compact_magpie | RF | 2694 | 0.125 ± 0.004 | 0.178 ± 0.014 | 0.958 ± 0.008 |
| site_compact_magpie | LightGBM | 2694 | 0.097 ± 0.007 | 0.151 ± 0.019 | 0.969 ± 0.009 |
| site_compact_magpie | XGBoost | 2694 | 0.097 ± 0.006 | 0.151 ± 0.018 | 0.969 ± 0.009 |
| site_full_sf | RF | 2694 | 0.129 ± 0.002 | 0.183 ± 0.011 | 0.956 ± 0.007 |
| site_full_sf | LightGBM | 2694 | 0.099 ± 0.007 | 0.152 ± 0.018 | 0.969 ± 0.009 |
| site_full_sf | XGBoost | 2694 | 0.101 ± 0.004 | 0.154 ± 0.016 | 0.968 ± 0.008 |
| site_full | RF | 2694 | 0.132 ± 0.005 | 0.187 ± 0.013 | 0.954 ± 0.008 |
| site_full | LightGBM | 2694 | 0.098 ± 0.008 | 0.149 ± 0.019 | 0.970 ± 0.009 |
| site_full | XGBoost | 2694 | 0.100 ± 0.005 | 0.152 ± 0.019 | 0.969 ± 0.009 |
| site_compact | RF | 2694 | 0.134 ± 0.004 | 0.188 ± 0.013 | 0.954 ± 0.008 |
| site_compact | LightGBM | 2694 | 0.102 ± 0.006 | 0.153 ± 0.018 | 0.969 ± 0.009 |
| site_compact | XGBoost | 2694 | 0.102 ± 0.005 | 0.152 ± 0.017 | 0.969 ± 0.008 |
| site_magpie_only | LightGBM | 2694 | 0.094 ± 0.008 | 0.148 ± 0.019 | 0.971 ± 0.009 |
| site_full | lightgbm_tuned | 2694 | 0.098 ± 0.007 | 0.148 ± 0.019 | 0.971 ± 0.009 |

### P1: primary subset, A/B order as given (order chosen by the label)

| feature set | model | n | MAE | RMSE | R² |
|---|---|---|---|---|---|
| site_compact_sf | RF | 2694 | 0.141 ± 0.008 | 0.201 ± 0.015 | 0.946 ± 0.010 |
| site_compact_sf | LightGBM | 2694 | 0.106 ± 0.008 | 0.162 ± 0.017 | 0.965 ± 0.008 |
| site_compact_sf | XGBoost | 2694 | 0.112 ± 0.006 | 0.169 ± 0.014 | 0.962 ± 0.008 |
| site_compact_magpie | RF | 2694 | 0.136 ± 0.008 | 0.196 ± 0.014 | 0.949 ± 0.010 |
| site_compact_magpie | LightGBM | 2694 | 0.102 ± 0.008 | 0.160 ± 0.019 | 0.966 ± 0.009 |
| site_compact_magpie | XGBoost | 2694 | 0.105 ± 0.007 | 0.163 ± 0.017 | 0.965 ± 0.008 |
| site_full_sf | RF | 2694 | 0.147 ± 0.006 | 0.210 ± 0.014 | 0.942 ± 0.010 |
| site_full_sf | LightGBM | 2694 | 0.106 ± 0.006 | 0.162 ± 0.016 | 0.965 ± 0.008 |
| site_full_sf | XGBoost | 2694 | 0.111 ± 0.006 | 0.168 ± 0.014 | 0.962 ± 0.007 |
| site_full | RF | 2694 | 0.151 ± 0.008 | 0.211 ± 0.017 | 0.941 ± 0.011 |
| site_full | LightGBM | 2694 | 0.109 ± 0.007 | 0.160 ± 0.015 | 0.966 ± 0.008 |
| site_full | XGBoost | 2694 | 0.114 ± 0.006 | 0.166 ± 0.013 | 0.964 ± 0.007 |
| site_compact | RF | 2694 | 0.145 ± 0.009 | 0.203 ± 0.014 | 0.945 ± 0.009 |
| site_compact | LightGBM | 2694 | 0.108 ± 0.007 | 0.160 ± 0.015 | 0.966 ± 0.008 |
| site_compact | XGBoost | 2694 | 0.112 ± 0.005 | 0.165 ± 0.014 | 0.964 ± 0.007 |
| site_magpie_only | LightGBM | 2694 | 0.099 ± 0.007 | 0.156 ± 0.018 | 0.967 ± 0.009 |

### P3: primary subset, P1 model, order by size rule (larger rA on A)

| feature set | model | n | MAE | RMSE | R² |
|---|---|---|---|---|---|
| site_compact_sf | RF | 2694 | 0.150 ± 0.009 | 0.218 ± 0.016 | 0.937 ± 0.012 |
| site_compact_sf | LightGBM | 2694 | 0.123 ± 0.005 | 0.193 ± 0.011 | 0.951 ± 0.007 |
| site_compact_sf | XGBoost | 2694 | 0.126 ± 0.003 | 0.195 ± 0.011 | 0.950 ± 0.008 |
| site_compact_magpie | RF | 2694 | 0.146 ± 0.008 | 0.215 ± 0.014 | 0.939 ± 0.011 |
| site_compact_magpie | LightGBM | 2694 | 0.120 ± 0.004 | 0.191 ± 0.007 | 0.952 ± 0.006 |
| site_compact_magpie | XGBoost | 2694 | 0.120 ± 0.003 | 0.191 ± 0.011 | 0.951 ± 0.008 |
| site_full_sf | RF | 2694 | 0.156 ± 0.007 | 0.225 ± 0.015 | 0.933 ± 0.012 |
| site_full_sf | LightGBM | 2694 | 0.124 ± 0.005 | 0.193 ± 0.012 | 0.951 ± 0.008 |
| site_full_sf | XGBoost | 2694 | 0.127 ± 0.005 | 0.196 ± 0.010 | 0.949 ± 0.007 |
| site_full | RF | 2694 | 0.161 ± 0.009 | 0.227 ± 0.016 | 0.931 ± 0.013 |
| site_full | LightGBM | 2694 | 0.127 ± 0.008 | 0.195 ± 0.015 | 0.949 ± 0.009 |
| site_full | XGBoost | 2694 | 0.129 ± 0.007 | 0.196 ± 0.013 | 0.949 ± 0.009 |
| site_compact | RF | 2694 | 0.153 ± 0.009 | 0.220 ± 0.015 | 0.936 ± 0.011 |
| site_compact | LightGBM | 2694 | 0.127 ± 0.005 | 0.195 ± 0.012 | 0.950 ± 0.008 |
| site_compact | XGBoost | 2694 | 0.127 ± 0.004 | 0.195 ± 0.011 | 0.950 ± 0.008 |
| site_magpie_only | LightGBM | 2694 | 0.119 ± 0.002 | 0.193 ± 0.009 | 0.951 ± 0.007 |

### P4: full set, scored per row

| feature set | model | n | MAE | RMSE | R² |
|---|---|---|---|---|---|
| site_compact_sf | RF | 5276 | 0.199 ± 0.010 | 0.323 ± 0.021 | 0.891 ± 0.015 |
| site_compact_sf | LightGBM | 5276 | 0.169 ± 0.012 | 0.306 ± 0.028 | 0.902 ± 0.018 |
| site_compact_sf | XGBoost | 5276 | 0.169 ± 0.011 | 0.303 ± 0.028 | 0.904 ± 0.018 |
| site_compact_magpie | RF | 5276 | 0.192 ± 0.014 | 0.318 ± 0.026 | 0.894 ± 0.018 |
| site_compact_magpie | LightGBM | 5276 | 0.164 ± 0.013 | 0.295 ± 0.029 | 0.909 ± 0.018 |
| site_compact_magpie | XGBoost | 5276 | 0.164 ± 0.014 | 0.298 ± 0.030 | 0.907 ± 0.019 |
| site_full_sf | RF | 5276 | 0.196 ± 0.011 | 0.317 ± 0.025 | 0.895 ± 0.017 |
| site_full_sf | LightGBM | 5276 | 0.165 ± 0.011 | 0.301 ± 0.026 | 0.905 ± 0.017 |
| site_full_sf | XGBoost | 5276 | 0.167 ± 0.011 | 0.302 ± 0.029 | 0.904 ± 0.019 |
| site_full | RF | 5276 | 0.198 ± 0.012 | 0.316 ± 0.028 | 0.896 ± 0.018 |
| site_full | LightGBM | 5276 | 0.165 ± 0.012 | 0.293 ± 0.028 | 0.910 ± 0.017 |
| site_full | XGBoost | 5276 | 0.167 ± 0.013 | 0.295 ± 0.031 | 0.909 ± 0.019 |
| site_compact | RF | 5276 | 0.202 ± 0.013 | 0.325 ± 0.027 | 0.890 ± 0.018 |
| site_compact | LightGBM | 5276 | 0.170 ± 0.013 | 0.299 ± 0.029 | 0.906 ± 0.018 |
| site_compact | XGBoost | 5276 | 0.169 ± 0.012 | 0.296 ± 0.029 | 0.908 ± 0.017 |
| site_magpie_only | LightGBM | 5276 | 0.159 ± 0.014 | 0.292 ± 0.030 | 0.911 ± 0.018 |
| composition | RF | 5276 | 0.358 ± 0.011 | 0.478 ± 0.018 | 0.762 ± 0.019 |
| composition | LightGBM | 5276 | 0.352 ± 0.012 | 0.472 ± 0.020 | 0.768 ± 0.020 |
| composition | XGBoost | 5276 | 0.353 ± 0.011 | 0.474 ± 0.020 | 0.766 ± 0.021 |

### P6: composition-only Magpie, primary subset (P1 setup)

| feature set | model | n | MAE | RMSE | R² |
|---|---|---|---|---|---|
| composition | RF | 2694 | 0.156 ± 0.008 | 0.215 ± 0.012 | 0.939 ± 0.010 |
| composition | LightGBM | 2694 | 0.120 ± 0.006 | 0.174 ± 0.016 | 0.960 ± 0.009 |
| composition | XGBoost | 2694 | 0.127 ± 0.006 | 0.183 ± 0.014 | 0.956 ± 0.009 |

n = test rows (P4) or test compositions (others), summed over the 5 folds.

### P4 by A/B assignment (MAE, mean over folds)

| feature set | model | lower | higher | single |
|---|---|---|---|---|
| site_compact_sf | RF | 0.148 | 0.251 | 0.164 |
| site_compact_sf | LightGBM | 0.116 | 0.225 | 0.139 |
| site_compact_sf | XGBoost | 0.117 | 0.222 | 0.133 |
| site_compact_magpie | RF | 0.141 | 0.244 | 0.156 |
| site_compact_magpie | LightGBM | 0.112 | 0.217 | 0.130 |
| site_compact_magpie | XGBoost | 0.112 | 0.218 | 0.130 |
| site_full_sf | RF | 0.145 | 0.247 | 0.162 |
| site_full_sf | LightGBM | 0.115 | 0.217 | 0.137 |
| site_full_sf | XGBoost | 0.117 | 0.219 | 0.132 |
| site_full | RF | 0.148 | 0.250 | 0.170 |
| site_full | LightGBM | 0.112 | 0.218 | 0.138 |
| site_full | XGBoost | 0.115 | 0.220 | 0.142 |
| site_compact | RF | 0.149 | 0.256 | 0.174 |
| site_compact | LightGBM | 0.116 | 0.224 | 0.138 |
| site_compact | XGBoost | 0.117 | 0.223 | 0.140 |
| site_magpie_only | LightGBM | 0.109 | 0.211 | 0.127 |
| composition | RF | 0.324 | 0.398 | 0.223 |
| composition | LightGBM | 0.319 | 0.390 | 0.219 |
| composition | XGBoost | 0.321 | 0.390 | 0.212 |

### P2 order choice

Share of compositions with two labelled orders where the lowest-predicted order is the DFT lower-energy one:

| feature set | model | order accuracy |
|---|---|---|
| site_compact | LightGBM | 0.908 |
| site_compact | RF | 0.897 |
| site_compact | XGBoost | 0.914 |
| site_compact_magpie | LightGBM | 0.912 |
| site_compact_magpie | RF | 0.902 |
| site_compact_magpie | XGBoost | 0.909 |
| site_compact_sf | LightGBM | 0.905 |
| site_compact_sf | RF | 0.894 |
| site_compact_sf | XGBoost | 0.906 |
| site_full | LightGBM | 0.913 |
| site_full | RF | 0.900 |
| site_full | XGBoost | 0.916 |
| site_full_sf | LightGBM | 0.910 |
| site_full_sf | RF | 0.900 |
| site_full_sf | XGBoost | 0.905 |
| site_magpie_only | LightGBM | 0.918 |

## P5: element-group leave-out (no threshold; reported separately)

Train on rows with no element of the group, test on rows containing at least one. `row` = per row, both orders; `min` = lower of both predicted orders vs the primary label.

**site_compact_sf / RF**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.411 | 0.48 | 0.354 | 0.34 |
| actinides | 821 | 0.457 | 0.00 | 0.392 | 0.10 |
| tm3d | 1331 | 0.412 | 0.69 | 0.323 | 0.80 |
| alkali_alkaline_earth | 1334 | 0.833 | -0.18 | 0.768 | -0.36 |
| noble_4d5d | 1100 | 0.459 | 0.46 | 0.376 | 0.55 |

**site_compact_sf / LightGBM**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.331 | 0.65 | 0.284 | 0.62 |
| actinides | 821 | 0.372 | 0.44 | 0.333 | 0.47 |
| tm3d | 1331 | 0.334 | 0.78 | 0.246 | 0.87 |
| alkali_alkaline_earth | 1334 | 0.745 | 0.03 | 0.658 | -0.05 |
| noble_4d5d | 1100 | 0.423 | 0.51 | 0.318 | 0.68 |

**site_compact_sf / XGBoost**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.338 | 0.63 | 0.288 | 0.61 |
| actinides | 821 | 0.401 | 0.36 | 0.367 | 0.35 |
| tm3d | 1331 | 0.330 | 0.78 | 0.253 | 0.86 |
| alkali_alkaline_earth | 1334 | 0.694 | 0.12 | 0.575 | 0.13 |
| noble_4d5d | 1100 | 0.446 | 0.47 | 0.334 | 0.65 |

**site_compact_magpie / RF**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.405 | 0.49 | 0.352 | 0.35 |
| actinides | 821 | 0.533 | -0.27 | 0.469 | -0.25 |
| tm3d | 1331 | 0.419 | 0.68 | 0.337 | 0.78 |
| alkali_alkaline_earth | 1334 | 0.868 | -0.24 | 0.820 | -0.47 |
| noble_4d5d | 1100 | 0.432 | 0.50 | 0.353 | 0.60 |

**site_compact_magpie / LightGBM**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.354 | 0.61 | 0.324 | 0.50 |
| actinides | 821 | 0.455 | 0.18 | 0.417 | 0.14 |
| tm3d | 1331 | 0.369 | 0.74 | 0.279 | 0.84 |
| alkali_alkaline_earth | 1334 | 0.788 | -0.06 | 0.692 | -0.16 |
| noble_4d5d | 1100 | 0.376 | 0.59 | 0.260 | 0.78 |

**site_compact_magpie / XGBoost**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.373 | 0.56 | 0.344 | 0.44 |
| actinides | 821 | 0.465 | 0.17 | 0.421 | 0.14 |
| tm3d | 1331 | 0.364 | 0.74 | 0.288 | 0.82 |
| alkali_alkaline_earth | 1334 | 0.732 | 0.05 | 0.613 | 0.06 |
| noble_4d5d | 1100 | 0.399 | 0.55 | 0.295 | 0.73 |

**site_full_sf / RF**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.371 | 0.57 | 0.273 | 0.62 |
| actinides | 821 | 0.417 | 0.22 | 0.323 | 0.50 |
| tm3d | 1331 | 0.403 | 0.70 | 0.299 | 0.82 |
| alkali_alkaline_earth | 1334 | 0.773 | -0.04 | 0.701 | -0.22 |
| noble_4d5d | 1100 | 0.456 | 0.46 | 0.352 | 0.62 |

**site_full_sf / LightGBM**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.323 | 0.69 | 0.256 | 0.69 |
| actinides | 821 | 0.382 | 0.44 | 0.366 | 0.39 |
| tm3d | 1331 | 0.324 | 0.79 | 0.236 | 0.88 |
| alkali_alkaline_earth | 1334 | 0.761 | -0.04 | 0.686 | -0.21 |
| noble_4d5d | 1100 | 0.428 | 0.50 | 0.321 | 0.69 |

**site_full_sf / XGBoost**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.314 | 0.70 | 0.241 | 0.72 |
| actinides | 821 | 0.363 | 0.50 | 0.337 | 0.48 |
| tm3d | 1331 | 0.314 | 0.80 | 0.240 | 0.88 |
| alkali_alkaline_earth | 1334 | 0.740 | 0.02 | 0.656 | -0.10 |
| noble_4d5d | 1100 | 0.446 | 0.48 | 0.331 | 0.66 |

**site_full / RF**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.370 | 0.55 | 0.276 | 0.58 |
| actinides | 821 | 0.422 | 0.23 | 0.345 | 0.41 |
| tm3d | 1331 | 0.386 | 0.71 | 0.297 | 0.82 |
| alkali_alkaline_earth | 1334 | 0.802 | -0.13 | 0.731 | -0.31 |
| noble_4d5d | 1100 | 0.439 | 0.52 | 0.349 | 0.63 |

**site_full / LightGBM**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.323 | 0.68 | 0.264 | 0.66 |
| actinides | 821 | 0.406 | 0.35 | 0.399 | 0.25 |
| tm3d | 1331 | 0.337 | 0.77 | 0.256 | 0.86 |
| alkali_alkaline_earth | 1334 | 0.814 | -0.15 | 0.739 | -0.32 |
| noble_4d5d | 1100 | 0.392 | 0.59 | 0.290 | 0.75 |

**site_full / XGBoost**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.318 | 0.68 | 0.248 | 0.69 |
| actinides | 821 | 0.386 | 0.43 | 0.379 | 0.33 |
| tm3d | 1331 | 0.324 | 0.79 | 0.249 | 0.87 |
| alkali_alkaline_earth | 1334 | 0.771 | -0.06 | 0.689 | -0.19 |
| noble_4d5d | 1100 | 0.391 | 0.59 | 0.276 | 0.77 |

**site_compact / RF**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.429 | 0.42 | 0.381 | 0.21 |
| actinides | 821 | 0.491 | -0.11 | 0.428 | -0.05 |
| tm3d | 1331 | 0.411 | 0.69 | 0.333 | 0.79 |
| alkali_alkaline_earth | 1334 | 0.858 | -0.25 | 0.785 | -0.43 |
| noble_4d5d | 1100 | 0.423 | 0.55 | 0.334 | 0.67 |

**site_compact / LightGBM**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.352 | 0.62 | 0.297 | 0.57 |
| actinides | 821 | 0.414 | 0.30 | 0.379 | 0.29 |
| tm3d | 1331 | 0.336 | 0.76 | 0.259 | 0.86 |
| alkali_alkaline_earth | 1334 | 0.804 | -0.09 | 0.733 | -0.25 |
| noble_4d5d | 1100 | 0.390 | 0.59 | 0.292 | 0.74 |

**site_compact / XGBoost**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.354 | 0.59 | 0.298 | 0.55 |
| actinides | 821 | 0.428 | 0.26 | 0.393 | 0.25 |
| tm3d | 1331 | 0.338 | 0.76 | 0.270 | 0.85 |
| alkali_alkaline_earth | 1334 | 0.731 | 0.06 | 0.613 | 0.08 |
| noble_4d5d | 1100 | 0.405 | 0.56 | 0.308 | 0.71 |

**site_magpie_only / LightGBM**

| group | n rows | MAE row | R² row | MAE min | R² min |
|---|---|---|---|---|---|
| lanthanides | 1953 | 0.353 | 0.64 | 0.282 | 0.63 |
| actinides | 821 | 0.408 | 0.34 | 0.371 | 0.34 |
| tm3d | 1331 | 0.337 | 0.77 | 0.252 | 0.87 |
| alkali_alkaline_earth | 1334 | 0.811 | -0.16 | 0.730 | -0.35 |
| noble_4d5d | 1100 | 0.376 | 0.60 | 0.252 | 0.79 |

## Reproduction check against the plan's Section 1 (LightGBM, site-resolved)

Acceptance: |difference in MAE| ≤ 0.02 eV/atom. The folds differ from the baseline's (composition keys use `|` as separator, so the seeded permutation orders them differently) and `site_full` has 22 Magpie properties per site instead of 18 plus tau, oxidation states and dchi.

| quantity | plan MAE | measured MAE | diff | plan R² | measured R² | within ±0.02 |
|---|---|---|---|---|---|---|
| P1 primary subset, A/B order as given (order chosen by the label) | 0.102 | 0.109 | +0.007 | 0.969 | 0.966 | yes |
| P2 primary subset, min over both orders (headline, leak-free) | 0.096 | 0.098 | +0.002 | 0.971 | 0.970 | yes |
| P3 primary subset, P1 model, order by size rule (larger rA on A) | 0.133 | 0.127 | -0.006 | 0.937 | 0.949 | yes |
| P4 full set, scored per row | 0.175 | 0.165 | -0.010 | 0.911 | 0.910 | yes |
| composition-only Magpie, full set, **random 80/20 split** (the plan's protocol; 76% of test rows have their swapped partner in training) | 0.47 | 0.479 | +0.009 | 0.57 | 0.539 | yes |
| composition-only Magpie, full set, composition-grouped CV (P4) | - | 0.352 | - | - | 0.768 | n/a: different protocol (the plan's figure used a random split, which lets the label-different swapped partner leak into training) |
| P5 per row, leave out lanthanides | 0.33 | 0.323 | -0.007 |  | 0.68 | yes |
| P5 per row, leave out actinides | 0.4 | 0.406 | +0.006 |  | 0.35 | yes |
| P5 per row, leave out tm3d | 0.33 | 0.337 | +0.007 |  | 0.77 | yes |
| P5 per row, leave out alkali_alkaline_earth | 0.79 | 0.814 | +0.024 |  | -0.15 | outside ±0.02 (informational: P5 has no acceptance band) |
| P5 per row, leave out noble_4d5d | 0.39 | 0.392 | +0.002 |  | 0.59 | yes |

## Uncertainty (ensemble std)

K = 10 LightGBM members (seeds 0-9), feature set `site_compact_sf`. Uncertainty is the ensemble standard deviation, reported only as a relative level (low / medium / high from tertiles of out-of-fold std). It is not a calibrated confidence interval.

| quantity | value |
|---|---|
| Spearman ρ, ensemble std vs |error|, per row | 0.59 |
| Spearman ρ, ensemble std vs |error|, P2 chosen order | 0.44 |
| Spearman ρ, RF tree std vs |error|, per row (same feature set) | 0.57 |
| std tertiles (low / medium / high boundaries) | 0.0520, 0.0905 |
| 95th percentile of out-of-fold std (`uncertainty_very_high`) | 0.2385 |
| P2 with the ensemble mean: MAE / R² | 0.105 ± 0.006 / 0.968 |

P2 MAE by the std level of the chosen order:

| level | n compositions | MAE |
|---|---|---|
| low | 1268 | 0.068 |
| medium | 1042 | 0.124 |
| high | 384 | 0.175 |

## Applicability domain

kNN (k=5) mean distance in standardised `site_compact_sf` space; threshold = 95th percentile of out-of-fold distances = **2.205**. In-domain flag rates (out-of-fold): `knn_far` 5.0%, `uncertainty_very_high` 5.0%.

Do the flags fire on held-out element groups? (train without the group, test on rows containing it)

| group | n rows | MAE | knn_far | uncertainty_very_high | either flag | MAE flagged | MAE unflagged |
|---|---|---|---|---|---|---|---|
| lanthanides | 1953 | 0.337 | 53% | 2% | 54% | 0.380 | 0.286 |
| actinides | 821 | 0.380 | 42% | 1% | 43% | 0.423 | 0.349 |
| tm3d | 1331 | 0.332 | 16% | 3% | 19% | 0.415 | 0.313 |
| alkali_alkaline_earth | 1334 | 0.745 | 100% | 3% | 100% | 0.745 | n/a (no such rows) |
| noble_4d5d | 1100 | 0.435 | 32% | 3% | 34% | 0.536 | 0.383 |

## Deployed feature set

**site_compact_sf**. LightGBM P2 MAE: site_compact_sf 0.1001 vs site_compact_magpie 0.0975 (difference +0.0026; rule: deploy site_compact_sf if within 0.01 eV/atom of site_compact_magpie, otherwise site_compact_magpie) -> site_compact_sf. Emery-geometry sets are never deployed..

`site_compact` is a draft pending chemist approval; `site_full` needs no approval.

## Nested Optuna tuning (LightGBM, P2-style inner objective)

TPE, 40 trials per outer fold, inner 3-fold GroupKFold by composition_key on the outer training rows. The deployed ensemble keeps the default parameters; the tuned numbers are reported for comparison.

| outer fold | best inner MAE | outer test MAE | best parameters |
|---|---|---|---|
| 0 | 0.1113 | 0.0973 | n_estimators=2500, learning_rate=0.02156, num_leaves=97, min_child_samples=2, subsample=0.603, colsample_bytree=0.315, reg_lambda=0.7417, reg_alpha=0.002234 |
| 1 | 0.1125 | 0.0877 | n_estimators=2250, learning_rate=0.0178, num_leaves=61, min_child_samples=2, subsample=0.6242, colsample_bytree=0.5019, reg_lambda=0.02165, reg_alpha=0.02047 |
| 2 | 0.1071 | 0.1079 | n_estimators=2250, learning_rate=0.01311, num_leaves=90, min_child_samples=2, subsample=0.7031, colsample_bytree=0.4142, reg_lambda=0.1528, reg_alpha=0.05261 |
| 3 | 0.1036 | 0.0983 | n_estimators=3000, learning_rate=0.01513, num_leaves=78, min_child_samples=2, subsample=0.6384, colsample_bytree=0.3918, reg_lambda=0.01104, reg_alpha=0.09037 |
| 4 | 0.1093 | 0.0989 | n_estimators=2000, learning_rate=0.02828, num_leaves=59, min_child_samples=2, subsample=0.7175, colsample_bytree=0.3443, reg_lambda=0.06568, reg_alpha=0.0147 |

## Figures

`parity_p2.png`, `error_vs_std.png`, `p5_group_leaveout.png` (PNG files are git-ignored; regenerate with `perovx ml benchmark`).
