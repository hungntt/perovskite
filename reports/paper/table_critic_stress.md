**Critic sensitivity: controlled corruptions of the multi explanations**

| corruption | expected Critic code | explanations | detected |
|---|---|---|---|
| direction text | DIRECTION_MISMATCH | 50 | 100% |
| direction tag | DIRECTION_MISMATCH | 50 | 100% |
| number | NUMBER_MISMATCH | 50 | 100% |
| causal | CAUSAL_LANGUAGE | 50 | 100% |
| stability | STABILITY_OVERCLAIM | 50 | 100% |
| fake evidence | EVIDENCE_ID_UNKNOWN | 50 | 100% |
| foreign feature | FEATURE_NOT_IN_EVIDENCE | 50 | 100% |
| drop top | TOP3_COVERAGE | 50 | 100% |

False positives on the 50 clean explanations: 0%.
