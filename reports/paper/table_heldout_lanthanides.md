**Held-out-element demo: lanthanides**

| compound | DFT ΔHf | held-out ΔHf | abs. error | out-of-fold ΔHf | abs. error (oof) | warnings |
|---|---|---|---|---|---|---|
| CeAlO3 | -3.479 | -3.323 | 0.156 | -3.439 | 0.040 | element_not_in_training, knn_far |
| BaPrO3 | -2.815 | -3.393 | 0.578 | -2.891 | 0.076 | element_not_in_training |
| DyCoO3 | -2.532 | -1.870 | 0.662 | -2.544 | 0.012 | element_not_in_training, knn_far |
| ErCrO3 | -3.217 | -2.745 | 0.472 | -3.193 | 0.024 | element_not_in_training, knn_far |
| LaCuO3 | -2.237 | -2.201 | 0.036 | -2.229 | 0.008 | element_not_in_training |
| EuFeO3 | -2.417 | -2.383 | 0.034 | -2.547 | 0.130 | element_not_in_training |
| GdGaO3 | -2.954 | -2.802 | 0.152 | -2.845 | 0.109 | element_not_in_training |
| HoMnO3 | -2.965 | -2.396 | 0.569 | -3.007 | 0.042 | element_not_in_training, knn_far |
| NdInO3 | -2.720 | -2.640 | 0.080 | -2.599 | 0.121 | element_not_in_training |
| LuTiO3 | -3.482 | -3.176 | 0.306 | -3.270 | 0.212 | element_not_in_training |

MAE 0.305 eV/atom with every lanthanide held out vs 0.078 out-of-fold; an out-of-domain warning fired on 10 of 10.
