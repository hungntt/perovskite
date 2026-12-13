# Case studies (2026-12-12)

Each compound goes through the full multi-agent system (`perovx ask`, mode `multi`) with `qwen4-35b-a3b` through `https://inference.vulcan.alliancecan.ca/v1`, temperature 0.0. The prediction shown is out-of-fold: the fold model that never saw the compound. The DFT value (Emery & Wolverton 2017, lower of the two A/B orders) is shown beside it. The deployed model was trained on all four compounds, so its row is a contrast, not a test.

| compound | out-of-fold ΔHf | DFT ΔHf | abs. error | uncertainty | faithful | revisions | file |
|---|---|---|---|---|---|---|---|
| SrTiO3 | -3.390 | -3.354 | 0.036 | low | yes | 0 | [SrTiO3.md](SrTiO3.md) |
| BaTiO3 | -3.292 | -3.288 | 0.004 | low | yes | 0 | [BaTiO3.md](BaTiO3.md) |
| LaMnO3 | -2.971 | -2.932 | 0.039 | low | yes | 0 | [LaMnO3.md](LaMnO3.md) |
| LaCoO3 | -2.490 | -2.505 | 0.015 | low | yes | 0 | [LaCoO3.md](LaCoO3.md) |
