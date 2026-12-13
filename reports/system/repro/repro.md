# Cross-machine reproduction of the trained bundles

Models trained independently on two machines from the same code and frozen dataset: `preds_vulcan.csv` (x86_64) vs `preds_local.csv` (aarch64). 4144 predictions of 300 compositions, both A/B orders.

| model | predictions | max abs. diff of ΔHf (eV/atom) | median abs. diff | max abs. diff of ensemble std |
|---|---|---|---|---|
| routed_oof | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| deployed | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| leaveout_lanthanides | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| leaveout_actinides | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| leaveout_tm3d | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| leaveout_alkali_alkaline_earth | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| leaveout_noble_4d5d | 592 | 0.00e+00 | 0.00e+00 | 0.00e+00 |

## Dataset rebuild (Vulcan job 2981960, x86_64, 2026-12-12)

The raw Emery & Wolverton file verified (md5 `ade48882…`; the live figshare file was checked from the Vulcan login node,
because compute nodes cannot reach figshare). `perovx data build` on x86_64 reproduced `pair_grid_v1.1.parquet` and
`feature_sets.json` byte for byte. `perovskites_v1.1.{parquet,csv}` differ only in the diagnostic column `tau` (Bartel τ from
Emery's own radii, not a deployed feature): 7 of 5,276 rows, max abs. difference 5.7e-14, i.e. the last bits of a logarithm in
the two platforms' math libraries. Every deployed (`_sf`) feature is bit-identical. The models above were trained from the
frozen dataset bytes, as `perovx ml train` requires (each bundle records the dataset sha256); retraining all 11 bundles took
3 min 42 s on 16 CPU cores.
