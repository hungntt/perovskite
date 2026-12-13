# Held-out-element demo: lanthanides (2026-12-12)

The P5 ensemble `leaveout_lanthanides` was trained with every compound containing a lanthanide removed. It is run here, through the full system (mode `multi`, `qwen4-35b-a3b`), on 10 labelled lanthanide compounds, those reported in the literature first. The out-of-fold model (which did see other compounds of these elements) is listed for comparison.

- An out-of-domain warning (element_not_in_training, knn_far, uncertainty_very_high) fired on **10 of 10** compounds (`element_not_in_training` on 10, `knn_far` on 4).
- The warning text reached the user's answer in 10 of 10; the explanation itself restates it in 10 of 10.
- MAE against DFT: **0.305 eV/atom** with the lanthanides held out, against **0.078 eV/atom** out-of-fold.
- Explanations faithful to the held-out model's SHAP values: 10 of 10; fallbacks 0.

| compound | in literature | DFT ΔHf | held-out ΔHf | abs. error | uncertainty | warnings | out-of-fold ΔHf | abs. error |
|---|---|---|---|---|---|---|---|---|
| CeAlO3 | yes | -3.479 | -3.323 | 0.156 | medium | element_not_in_training, knn_far | -3.439 | 0.040 |
| BaPrO3 | yes | -2.815 | -3.393 | 0.578 | medium | element_not_in_training | -2.891 | 0.076 |
| DyCoO3 | yes | -2.532 | -1.870 | 0.662 | medium | element_not_in_training, knn_far | -2.544 | 0.012 |
| ErCrO3 | yes | -3.217 | -2.745 | 0.472 | medium | element_not_in_training, knn_far | -3.193 | 0.024 |
| LaCuO3 | yes | -2.237 | -2.201 | 0.036 | medium | element_not_in_training | -2.229 | 0.008 |
| EuFeO3 | yes | -2.417 | -2.383 | 0.034 | medium | element_not_in_training | -2.547 | 0.130 |
| GdGaO3 | yes | -2.954 | -2.802 | 0.152 | high | element_not_in_training | -2.845 | 0.109 |
| HoMnO3 | yes | -2.965 | -2.396 | 0.569 | medium | element_not_in_training, knn_far | -3.007 | 0.042 |
| NdInO3 | yes | -2.720 | -2.640 | 0.080 | medium | element_not_in_training | -2.599 | 0.121 |
| LuTiO3 | yes | -3.482 | -3.176 | 0.306 | medium | element_not_in_training | -3.270 | 0.212 |

## Transcript: CeAlO3

**Query.** Explain the predicted formation enthalpy of CeAlO3.

**System answer** (mode `multi`, exactly as returned to the user):

```text
CeAlO3  (composition Al|Ce)
Predicted formation enthalpy (ΔHf): -3.323 eV/atom [order A=Ce, B=Al; the lower of the two predicted orders; made by the model trained without lanthanides]. Uncertainty: medium (a relative level from the ensemble spread, not a confidence interval).
Other order (A=Al, B=Ce): -3.120 eV/atom (uncertainty: high)
DFT ΔHf (Emery & Wolverton 2017): AlCeO3 (A=Al, B=Ce): -3.190 eV/atom; CeAlO3 (A=Ce, B=Al): -3.479 eV/atom.
STRONG WARNING: An element of this composition is absent from this model's training data: the prediction is an extrapolation to unseen chemistry.
WARNING: The composition lies far from the training data in feature space.
This prediction is made by a model trained without lanthanides, and a DFT reference is available for comparison. The uncertainty is medium, but caution is warranted: the model is extrapolating to unseen chemistry, and the composition lies far from its training data in feature space.

Explanation:
The electronegativity of the A-site cation (value 1.12) lowers the predicted ΔHf by 0.403 eV/atom. The number of d valence electrons of the B-site element (value 0) lowers the predicted ΔHf by 0.174 eV/atom. The electronegativity of the B-site cation (value 1.61) lowers the predicted ΔHf by 0.154 eV/atom. The periodic-table column of the A-site element (value 3) lowers the predicted ΔHf by 0.151 eV/atom. The Bartel tolerance factor τ (value 1.8) lowers the predicted ΔHf by 0.144 eV/atom. The Goldschmidt tolerance factor t has a value of 1.001 for this composition. The Shannon ionic radius of the A-site cation is 1.340 Å and that of the B-site cation is 0.535 Å. The DFT reference value for CeAlO3 (A=Ce, B=Al) is -3.479 eV/atom.
- An element of this composition is absent from the model's training data, so the prediction is an extrapolation to unseen chemistry.
- The composition lies far from the training data in feature space, so the prediction may be less reliable.
```

**Prediction against DFT.**

| model | trained on this compound | predicted ΔHf (eV/atom) | DFT ΔHf (eV/atom) | abs. error |
|---|---|---|---|---|
| leaveout_lanthanides (leaveout_lanthanides, shown to the user) | no | -3.323 | -3.479 | 0.156 |

**Explanation, sentence by sentence** (kind, evidence cited, direction tags):

| # | kind | sentence | evidence | tags |
|---|---|---|---|---|
| 1 | shap | The electronegativity of the A-site cation (value 1.12) lowers the predicted ΔHf by 0.403 eV/atom. | shap:A_Electronegativity | A_Electronegativity lowers |
| 2 | shap | The number of d valence electrons of the B-site element (value 0) lowers the predicted ΔHf by 0.174 eV/atom. | shap:B_NdValence | B_NdValence lowers |
| 3 | shap | The electronegativity of the B-site cation (value 1.61) lowers the predicted ΔHf by 0.154 eV/atom. | shap:B_Electronegativity | B_Electronegativity lowers |
| 4 | shap | The periodic-table column of the A-site element (value 3) lowers the predicted ΔHf by 0.151 eV/atom. | shap:A_Column | A_Column lowers |
| 5 | shap | The Bartel tolerance factor τ (value 1.8) lowers the predicted ΔHf by 0.144 eV/atom. | shap:tau_sf | tau_sf lowers |
| 6 | descriptor | The Goldschmidt tolerance factor t has a value of 1.001 for this composition. | descriptor:t_sf |  |
| 7 | descriptor | The Shannon ionic radius of the A-site cation is 1.340 Å and that of the B-site cation is 0.535 Å. | descriptor:rA_sf, descriptor:rB_sf |  |
| 8 | dft | The DFT reference value for CeAlO3 (A=Ce, B=Al) is -3.479 eV/atom. | dft:Al\|Ce |  |

Faithful (automatic score): **yes** (3 of the top-3 SHAP features named with the correct direction). Critic rounds: [[]]; revisions 0; fallback no.

Trace `ace4d558e378`: 3 LLM calls, 47.5 s LLM time, 5982 tokens; `vllm-0.1.dev26393+gf247de72b-tp2-8d57014d` on L40S.

