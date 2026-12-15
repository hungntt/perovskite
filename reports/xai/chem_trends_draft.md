# Draft expected chemical trends (2026-12-15)

**Status: draft, written 2026-12-15 by an AI assistant from the references below and not yet confirmed by a chemist.** The system does not use these trends until a chemist confirms them in `ratings/chem_trends_review.xlsx` and `perovx xai chem-adopt` copies them into the glossary. Whoever wrote the draft had seen the model's global trends, so agreement with them is not independent evidence.

13 of 23 features get a direction; 13 of 13 of those that can be compared agree with the model's SHAP-derived global trend. Trend = the usual direction of influence on ΔHf (from the elements) when the feature increases.

| feature | proposed | confidence | model's global trend | basis | references |
|---|---|---|---|---|---|
| Electronegativity of the A-site cation (`A_Electronegativity`) | raises | high | raises | A more electronegative cation has a smaller electronegativity difference with oxygen, so its bonds to oxygen release less energy (Pauling's relation between bond energy and electronegativity difference) and ΔHf is less negative. | pauling1932 |
| Electronegativity of the B-site cation (`B_Electronegativity`) | raises | high | raises | Same argument as for the A site. | pauling1932 |
| Number of valence electrons of the A-site element (`A_NValence`) | none | low | raises | Mixes s-, p-, d- and f-block elements. Across the d block more valence electrons go with less stable oxides, but across the s and p blocks the relation is not monotone. | ellingham1944 |
| Number of valence electrons of the B-site element (`B_NValence`) | none | low | raises | Same as for the A site. | ellingham1944 |
| Number of d valence electrons of the A-site element (`A_NdValence`) | raises | medium | raises | Across a transition-metal series, oxide formation becomes less exothermic as the d shell fills (early transition metals form the most stable oxides, late ones such as Ni, Cu and the noble metals the least stable). Main-group elements have 0 or 10 d electrons, which weakens the trend for them. | ellingham1944 |
| Number of d valence electrons of the B-site element (`B_NdValence`) | raises | medium | raises | Same as for the A site. | ellingham1944 |
| Number of f valence electrons of the A-site element (`A_NfValence`) | none | low | raises | 4f electrons are core-like and take little part in bonding; the lanthanide oxides have similar formation enthalpies across the series. Standard lanthanide chemistry; no reference attached. | - |
| Number of f valence electrons of the B-site element (`B_NfValence`) | none | low | none | Same as for the A site. | - |
| Number of unfilled valence states of the A-site element (`A_NUnfilled`) | lowers | low | lowers | For transition metals, more unfilled valence states mean fewer d electrons, that is an earlier transition metal with a more stable oxide (the mirror of NdValence). For main-group and f elements the count mixes s, p, d and f states, so the expectation is weak. | ellingham1944 |
| Number of unfilled valence states of the B-site element (`B_NUnfilled`) | lowers | low | lowers | Same as for the A site. | ellingham1944 |
| Periodic-table row of the A-site element (`A_Row`) | none | low | lowers | Down a group, oxide stability rises for the early transition metals (Ti, Zr, Hf), falls for late ones (Ni, Pd, Pt) and is not monotone for the alkaline earths (Mg to Ba). No single expectation. | ellingham1944 |
| Periodic-table row of the B-site element (`B_Row`) | none | low | none | Same as for the A site. | ellingham1944 |
| Periodic-table column of the A-site element (`A_Column`) | raises | low | raises | Across a period the group number tracks electronegativity; from the alkaline earths through the transition metals to the p block, cations become more electronegative and their oxides less stable. The step from group 1 to group 2 goes the other way, so the expectation is weak. | pauling1932, ellingham1944 |
| Periodic-table column of the B-site element (`B_Column`) | raises | low | raises | Same as for the A site. | pauling1932, ellingham1944 |
| Melting temperature of the A-site element (`A_MeltingT`) | none | low | raises | Two effects compete. A high melting temperature signals a large cohesive energy of the element, which has to be paid to form the oxide (less negative ΔHf), but refractory early transition metals (Zr, Hf, Nb, Ta) also form very stable oxides. | ellingham1944 |
| Melting temperature of the B-site element (`B_MeltingT`) | none | low | lowers | Same as for the A site. | ellingham1944 |
| Ground-state volume per atom of the A-site element (`A_GSvolume_pa`) | lowers | medium | lowers | The largest atomic volumes belong to the alkali, alkaline-earth and rare-earth metals, the most electropositive elements, which form the most stable oxides. A larger volume per atom therefore goes with a more negative ΔHf. | pauling1932 |
| Ground-state volume per atom of the B-site element (`B_GSvolume_pa`) | lowers | medium | lowers | Same as for the A site. | pauling1932 |
| Shannon ionic radius of the A-site cation (`rA_sf`) | lowers | medium | lowers | Large A cations are the most electropositive ones (alkaline earths, rare earths), and a larger A cation raises the tolerance factor toward 1, where perovskites are most stable relative to their binary oxides. Above t = 1 (5% of the labelled rows where t is defined) the size effect on t reverses. | goldschmidt1926, takayama1988, shannon1976 |
| Shannon ionic radius of the B-site cation (`rB_sf`) | none | low | lowers | Two effects compete. A larger B cation lowers the tolerance factor (less exothermic formation from the binary oxides), but among the transition metals the larger B cations are often the more electropositive ones (for example Zr4+ against Ti4+), with more stable oxides. | goldschmidt1926, takayama1988, shannon1976 |
| Goldschmidt tolerance factor t (`t_sf`) | lowers | medium | lowers | Perovskites are most stable relative to their binary oxides when t is close to 1, and the enthalpy of formation from the oxides becomes more exothermic as t rises toward 1. 95% of the labelled rows where t is defined (3,483 of 5,276) have t < 1, so over the dataset the expectation is close to monotone; above 1 it reverses. The binary-oxide energies dominate ΔHf from the elements, so t is a secondary effect. | goldschmidt1926, takayama1988 |
| Bartel tolerance factor τ (`tau_sf`) | raises | low | raises | The probability that a composition forms a perovskite decreases as τ increases (perovskite expected for τ < 4.18). τ was built to classify perovskite stability, not to predict ΔHf, so the expectation is indirect. | bartel2019 |
| Oxidation state of the A-site cation (`oxA_sf`) | none | low | none | The A oxidation state fixes the B oxidation state (they add up to +6). There is no general expectation for ΔHf from the elements. | - |

## What adopting the draft would change

Of the 50 explain50 compositions, **4** would have at least one top-3 SHAP feature whose instance direction contradicts the expected trend (value above or below the dataset median). The evidence pack would then carry a chemistry-conflict note, and the Critic would require the explanation to say that the model's attribution differs from the usual chemical trend.

| feature | top-3 items checked | conflicts |
|---|---|---|
| `B_NdValence` | 35 | 3 |
| `B_Electronegativity` | 18 | 1 |
| `A_Electronegativity` | 44 | 0 |
| `B_NUnfilled` | 18 | 0 |
| `A_Column` | 21 | 0 |
| `A_GSvolume_pa` | 1 | 0 |
| `B_GSvolume_pa` | 3 | 0 |

## References

- **pauling1932**: L. Pauling, The nature of the chemical bond. IV. The energy of single bonds and the relative electronegativity of atoms. J. Am. Chem. Soc. 54, 3570-3582 (1932). doi:10.1021/ja01348a011
- **ellingham1944**: H. J. T. Ellingham, Reducibility of oxides and sulphides in metallurgical processes. J. Soc. Chem. Ind. 63, 125-133 (1944). doi:10.1002/jctb.5000630501
- **goldschmidt1926**: V. M. Goldschmidt, Die Gesetze der Krystallochemie. Naturwissenschaften 14, 477-485 (1926). doi:10.1007/BF01507527
- **shannon1976**: R. D. Shannon, Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides. Acta Crystallogr. A 32, 751-767 (1976). doi:10.1107/S0567739476001551
- **takayama1988**: E. Takayama-Muromachi and A. Navrotsky, Energetics of compounds (A2+B4+O3) with the perovskite structure. J. Solid State Chem. 72, 244-256 (1988). doi:10.1016/0022-4596(88)90028-X
- **bartel2019**: C. J. Bartel, C. Sutton, B. R. Goldsmith, R. Ouyang, C. B. Musgrave, L. M. Ghiringhelli and M. Scheffler, New tolerance factor to predict the stability of perovskite oxides and halides. Sci. Adv. 5, eaav0693 (2019). doi:10.1126/sciadv.aav0693

The bibliographic details of takayama1988 and ellingham1944 were checked online on 2026-12-15; the others are standard references given from memory. The findings attributed to each reference were not re-read in the original papers.
