# Case study: SrTiO3

**Query.** Explain the predicted formation enthalpy of SrTiO3.

**System answer** (mode `multi`, exactly as returned to the user):

```text
SrTiO3  (composition Sr|Ti)
Predicted formation enthalpy (ΔHf): -3.390 eV/atom [order A=Sr, B=Ti; the lower of the two predicted orders; model prediction made without this compound in training (out-of-fold model)]. Uncertainty: low (a relative level from the ensemble spread, not a confidence interval).
Other order (A=Ti, B=Sr): -3.042 eV/atom (uncertainty: medium)
DFT ΔHf (Emery & Wolverton 2017): SrTiO3 (A=Sr, B=Ti): -3.354 eV/atom; TiSrO3 (A=Ti, B=Sr): -3.182 eV/atom.
This is an out-of-fold model prediction for the formation enthalpy of SrTiO3, meaning the compound was not included in the training data, and a DFT reference is available for comparison. The uncertainty level is low, and no warnings were raised.

Explanation:
The electronegativity of the A-site cation (value 0.95) lowers the predicted ΔHf by 0.363 eV/atom. The number of unfilled valence states of the B-site element (value 8) lowers the predicted ΔHf by 0.227 eV/atom. The number of d valence electrons of the B-site element (value 2) lowers the predicted ΔHf by 0.190 eV/atom. The periodic-table column of the A-site element (value 2) lowers the predicted ΔHf by 0.121 eV/atom. The electronegativity of the B-site cation (value 1.54) lowers the predicted ΔHf by 0.108 eV/atom. The DFT reference value for SrTiO3 (A=Sr, B=Ti) is -3.354 eV/atom. The Goldschmidt tolerance factor t for this composition is 1.002. The Shannon ionic radius of the A-site cation is 1.440 Å.
```

**Prediction against DFT.**

| model | trained on this compound | predicted ΔHf (eV/atom) | DFT ΔHf (eV/atom) | abs. error |
|---|---|---|---|---|
| fold2 (out_of_fold, shown to the user) | no | -3.390 | -3.354 | 0.036 |
| deployed (all labelled data, contrast only) | yes | -3.375 | -3.354 | 0.021 |

**Explanation, sentence by sentence** (kind, evidence cited, direction tags):

| # | kind | sentence | evidence | tags |
|---|---|---|---|---|
| 1 | shap | The electronegativity of the A-site cation (value 0.95) lowers the predicted ΔHf by 0.363 eV/atom. | shap:A_Electronegativity | A_Electronegativity lowers |
| 2 | shap | The number of unfilled valence states of the B-site element (value 8) lowers the predicted ΔHf by 0.227 eV/atom. | shap:B_NUnfilled | B_NUnfilled lowers |
| 3 | shap | The number of d valence electrons of the B-site element (value 2) lowers the predicted ΔHf by 0.190 eV/atom. | shap:B_NdValence | B_NdValence lowers |
| 4 | shap | The periodic-table column of the A-site element (value 2) lowers the predicted ΔHf by 0.121 eV/atom. | shap:A_Column | A_Column lowers |
| 5 | shap | The electronegativity of the B-site cation (value 1.54) lowers the predicted ΔHf by 0.108 eV/atom. | shap:B_Electronegativity | B_Electronegativity lowers |
| 6 | dft | The DFT reference value for SrTiO3 (A=Sr, B=Ti) is -3.354 eV/atom. | dft:Sr\|Ti |  |
| 7 | descriptor | The Goldschmidt tolerance factor t for this composition is 1.002. | descriptor:t_sf |  |
| 8 | descriptor | The Shannon ionic radius of the A-site cation is 1.440 Å. | descriptor:rA_sf |  |

Faithful (automatic score): **yes** (3 of the top-3 SHAP features named with the correct direction). Critic rounds: [[]]; revisions 0; fallback no.

Trace `db922ca36dbf`: 3 LLM calls, 10.1 s LLM time, 5931 tokens; `vllm-0.1.dev26393+gf247de72b-tp2-8d57014d` on L40S.
