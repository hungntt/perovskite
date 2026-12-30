# Case study: BaTiO3

**Query.** Explain the predicted formation enthalpy of BaTiO3.

**System answer** (mode `multi`, exactly as returned to the user):

```text
BaTiO3  (composition Ba|Ti)
Predicted formation enthalpy (ΔHf): -3.292 eV/atom [order A=Ba, B=Ti; the lower of the two predicted orders; model prediction made without this compound in training (out-of-fold model)]. Uncertainty: low (a relative level from the ensemble spread, not a confidence interval).
Other order (A=Ti, B=Ba): -3.001 eV/atom (uncertainty: medium)
DFT ΔHf (Emery & Wolverton 2017): BaTiO3 (A=Ba, B=Ti): -3.288 eV/atom; TiBaO3 (A=Ti, B=Ba): -3.152 eV/atom.
This is an out-of-fold model prediction for the formation enthalpy of BaTiO3, meaning the compound was not included in the training data. A DFT reference is available for comparison, and the prediction carries a low uncertainty level.

Explanation:
The electronegativity of the A-site cation (value 0.89) lowers the predicted ΔHf by 0.336 eV/atom. The number of unfilled valence states of the B-site element (value 8) lowers the predicted ΔHf by 0.226 eV/atom. The number of d valence electrons of the B-site element (value 2) lowers the predicted ΔHf by 0.188 eV/atom. The periodic-table column of the A-site element (value 2) lowers the predicted ΔHf by 0.119 eV/atom. The electronegativity of the B-site cation (value 1.54) lowers the predicted ΔHf by 0.107 eV/atom. The Goldschmidt tolerance factor t for this composition is 1.062. The Shannon ionic radius of the A-site cation is 1.610 Å. DFT ΔHf (Emery & Wolverton 2017): BaTiO3 (A=Ba, B=Ti): -3.288 eV/atom; TiBaO3 (A=Ti, B=Ba): -3.152 eV/atom.
```

**Prediction against DFT.**

| model | trained on this compound | predicted ΔHf (eV/atom) | DFT ΔHf (eV/atom) | abs. error |
|---|---|---|---|---|
| fold2 (out_of_fold, shown to the user) | no | -3.292 | -3.288 | 0.004 |
| deployed (all labelled data, contrast only) | yes | -3.288 | -3.288 | 0.000 |

**Explanation, sentence by sentence** (kind, evidence cited, direction tags):

| # | kind | sentence | evidence | tags |
|---|---|---|---|---|
| 1 | shap | The electronegativity of the A-site cation (value 0.89) lowers the predicted ΔHf by 0.336 eV/atom. | shap:A_Electronegativity | A_Electronegativity lowers |
| 2 | shap | The number of unfilled valence states of the B-site element (value 8) lowers the predicted ΔHf by 0.226 eV/atom. | shap:B_NUnfilled | B_NUnfilled lowers |
| 3 | shap | The number of d valence electrons of the B-site element (value 2) lowers the predicted ΔHf by 0.188 eV/atom. | shap:B_NdValence | B_NdValence lowers |
| 4 | shap | The periodic-table column of the A-site element (value 2) lowers the predicted ΔHf by 0.119 eV/atom. | shap:A_Column | A_Column lowers |
| 5 | shap | The electronegativity of the B-site cation (value 1.54) lowers the predicted ΔHf by 0.107 eV/atom. | shap:B_Electronegativity | B_Electronegativity lowers |
| 6 | descriptor | The Goldschmidt tolerance factor t for this composition is 1.062. | descriptor:t_sf |  |
| 7 | descriptor | The Shannon ionic radius of the A-site cation is 1.610 Å. | descriptor:rA_sf |  |
| 8 | dft | DFT ΔHf (Emery & Wolverton 2017): BaTiO3 (A=Ba, B=Ti): -3.288 eV/atom; TiBaO3 (A=Ti, B=Ba): -3.152 eV/atom. | dft:Ba\|Ti |  |

Faithful (automatic score): **yes** (3 of the top-3 SHAP features named with the correct direction). Critic rounds: [[]]; revisions 0; fallback no.

Trace `f818c60c6cee`: 4 LLM calls, 41.5 s LLM time, 9355 tokens; `vllm-0.1.dev26393+gf247de72b-tp2-8d57014d` on L40S.
