# XAI summary (site_compact_sf)

Dataset v1.1 (`0c2e5a30255a…`). **Out-of-fold SHAP**: each fold model explains only the compositions it did not train on, over the 5,276 labelled rows. SHAP describes which features contribute most to the model's prediction; it is not evidence about what causes the formation energy, and ΔHf is not a measure of stability.

## Main factors (mean |SHAP|, out-of-fold)

| rank | feature | label | mean |SHAP| (eV/atom) | share | trend (Spearman value vs SHAP) | permutation ΔMAE |
|---|---|---|---|---|---|---|
| 1 | `A_Electronegativity` | Electronegativity of the A-site cation | 0.2754 | 18.6% | larger value, higher predicted ΔHf (ρ = +0.88) | 0.2180 |
| 2 | `B_NdValence` | Number of d valence electrons of the B-site element | 0.1762 | 11.9% | larger value, higher predicted ΔHf (ρ = +0.74) | 0.1304 |
| 3 | `A_Column` | Periodic-table column of the A-site element | 0.1271 | 8.6% | larger value, higher predicted ΔHf (ρ = +0.71) | 0.0850 |
| 4 | `B_NUnfilled` | Number of unfilled valence states of the B-site element | 0.1151 | 7.8% | larger value, lower predicted ΔHf (ρ = -0.91) | 0.0919 |
| 5 | `B_Electronegativity` | Electronegativity of the B-site cation | 0.0972 | 6.6% | larger value, higher predicted ΔHf (ρ = +0.68) | 0.0814 |
| 6 | `A_MeltingT` | Melting temperature of the A-site element | 0.0676 | 4.6% | larger value, higher predicted ΔHf (ρ = +0.62) | 0.0756 |
| 7 | `A_GSvolume_pa` | Ground-state volume per atom of the A-site element | 0.0659 | 4.5% | larger value, lower predicted ΔHf (ρ = -0.86) | 0.0616 |
| 8 | `rA_sf` | Shannon ionic radius of the A-site cation | 0.0631 | 4.3% | larger value, lower predicted ΔHf (ρ = -0.88) | 0.0332 |
| 9 | `B_Column` | Periodic-table column of the B-site element | 0.0585 | 4.0% | larger value, higher predicted ΔHf (ρ = +0.37) | 0.0345 |
| 10 | `A_NUnfilled` | Number of unfilled valence states of the A-site element | 0.0556 | 3.8% | larger value, lower predicted ΔHf (ρ = -0.90) | 0.0348 |
| 11 | `A_NValence` | Number of valence electrons of the A-site element | 0.0554 | 3.7% | larger value, higher predicted ΔHf (ρ = +0.13) | 0.0392 |
| 12 | `B_NValence` | Number of valence electrons of the B-site element | 0.0501 | 3.4% | larger value, higher predicted ΔHf (ρ = +0.18) | 0.0312 |

Features with an undefined value for part of the data (`tau_sf`, `oxA_sf`, the radii when no charge-balanced assignment exists) are NaN there; their trend is computed on the defined rows (`share_defined` in `importance_oof.csv`).

## Grouped SHAP (factor analysis)

| factor group | n features | sum of mean |SHAP| | share | mean |net group SHAP| |
|---|---|---|---|---|
| b_site_electronic | 7 | 0.4656 | 31.5% | 0.3730 |
| electronegativity | 2 | 0.3726 | 25.2% | 0.2844 |
| a_site_electronic | 7 | 0.3688 | 25.0% | 0.2654 |
| size_geometry | 7 | 0.2699 | 18.3% | 0.1735 |

Group membership is defined in `configs/xai.yaml` (draft; the assignment of Row, Column, MeltingT and the oxidation state needs chemist confirmation).

## How concentrated is the explanation?

| features | median share of per-compound |SHAP| | mean share |
|---|---|---|
| top 1 | 20.6% | 20.7% |
| top 3 | 44.5% | 44.5% |
| top 5 | 60.4% | 60.4% |

The proposal's faithfulness criterion asks an explanation to name 2 of the top 3 features with the right direction; the top 3 carry only 44% of the per-compound |SHAP| (median), so an explanation can be faithful while leaving most of the attribution unmentioned.

## Out-of-fold vs deployed-model SHAP

Spearman correlation of the two mean |SHAP| vectors: 0.997; top-10 overlap: 9 of 10. The rankings broadly agree.

| rank | out-of-fold | deployed (all data) |
|---|---|---|
| 1 | `A_Electronegativity` | `A_Electronegativity` |
| 2 | `B_NdValence` | `B_NdValence` |
| 3 | `A_Column` | `A_Column` |
| 4 | `B_NUnfilled` | `B_NUnfilled` |
| 5 | `B_Electronegativity` | `B_Electronegativity` |
| 6 | `A_MeltingT` | `A_GSvolume_pa` |
| 7 | `A_GSvolume_pa` | `A_MeltingT` |
| 8 | `rA_sf` | `rA_sf` |
| 9 | `B_Column` | `B_Column` |
| 10 | `A_NUnfilled` | `A_NValence` |

## Chemists' comparison with domain knowledge (to be completed by people)

| factor | what the model's attribution says | consistent with known chemistry? | comment / reference |
|---|---|---|---|
| Electronegativity of the A-site cation | larger value, higher predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Number of d valence electrons of the B-site element | larger value, higher predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Periodic-table column of the A-site element | larger value, higher predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Number of unfilled valence states of the B-site element | larger value, lower predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Electronegativity of the B-site cation | larger value, higher predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Melting temperature of the A-site element | larger value, higher predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Ground-state volume per atom of the A-site element | larger value, lower predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |
| Shannon ionic radius of the A-site cation | larger value, lower predicted ΔHf | [ ] yes  [ ] partly  [ ] no | [TO BE COMPLETED BY THE CHEMISTS] |

## Model trend vs the chemists' expected trend (feeds the contradicting-trends analysis)

0 of 23 features have a chemist-written expected trend.

| feature | label | model global trend | chemists' expected trend | status |
|---|---|---|---|---|
| `A_Electronegativity` | Electronegativity of the A-site cation | raises | - | not filled |
| `B_Electronegativity` | Electronegativity of the B-site cation | raises | - | not filled |
| `A_NValence` | Number of valence electrons of the A-site element | raises | - | not filled |
| `B_NValence` | Number of valence electrons of the B-site element | raises | - | not filled |
| `A_NdValence` | Number of d valence electrons of the A-site element | raises | - | not filled |
| `B_NdValence` | Number of d valence electrons of the B-site element | raises | - | not filled |
| `A_NfValence` | Number of f valence electrons of the A-site element | raises | - | not filled |
| `B_NfValence` | Number of f valence electrons of the B-site element | none | - | not filled |
| `A_NUnfilled` | Number of unfilled valence states of the A-site element | lowers | - | not filled |
| `B_NUnfilled` | Number of unfilled valence states of the B-site element | lowers | - | not filled |
| `A_Row` | Periodic-table row of the A-site element | lowers | - | not filled |
| `B_Row` | Periodic-table row of the B-site element | none | - | not filled |
| `A_Column` | Periodic-table column of the A-site element | raises | - | not filled |
| `B_Column` | Periodic-table column of the B-site element | raises | - | not filled |
| `A_MeltingT` | Melting temperature of the A-site element | raises | - | not filled |
| `B_MeltingT` | Melting temperature of the B-site element | lowers | - | not filled |
| `A_GSvolume_pa` | Ground-state volume per atom of the A-site element | lowers | - | not filled |
| `B_GSvolume_pa` | Ground-state volume per atom of the B-site element | lowers | - | not filled |
| `rA_sf` | Shannon ionic radius of the A-site cation | lowers | - | not filled |
| `rB_sf` | Shannon ionic radius of the B-site cation | lowers | - | not filled |
| `t_sf` | Goldschmidt tolerance factor t | lowers | - | not filled |
| `tau_sf` | Bartel tolerance factor τ | raises | - | not filled |
| `oxA_sf` | Oxidation state of the A-site cation | none | - | not filled |

`chem_expected_trend` is filled by the chemists in `src/perovx/xai/feature_glossary.yaml` (raises / lowers / none when the feature increases). Rows marked DIFFERENT are the trends that contradict chemistry; they are analysed separately and are never "corrected" in an explanation (faithfulness is to the model).

## Files

`shap_oof.parquet`, `importance_oof.csv`, `grouped_shap.csv`, `permutation_importance.csv`, `agreement_oof_vs_deployed.json`, and (git-ignored) `shap_bar_oof.png`, `shap_beeswarm_oof.png`, `shap_dependence.png`, `permutation_importance.png`, `partial_dependence.png`, `grouped_shap.png`. Trends are stored in `src/perovx/xai/global_trends.json` for the glossary and the Critic.
