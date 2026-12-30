# Critic sensitivity test (2026-12-30)

The repeat-0 `multi` explanations of explain50 (50) were corrupted one way at a time and checked by the deterministic Critic (`critic.deterministic_checks`, no LLM). Detected = the expected code fires. False positives on the clean originals: **0%**.

| corruption | expected code | applicable | detected |
|---|---|---|---|
| direction text | `DIRECTION_MISMATCH` | 50 | 100% |
| direction tag | `DIRECTION_MISMATCH` | 50 | 100% |
| number | `NUMBER_MISMATCH` | 50 | 100% |
| swapped values | `NUMBER_MISBOUND` | 50 | 100% |
| causal | `CAUSAL_LANGUAGE` | 50 | 100% |
| stability | `STABILITY_OVERCLAIM` | 50 | 100% |
| fake evidence | `EVIDENCE_ID_UNKNOWN` | 50 | 100% |
| foreign feature | `FEATURE_NOT_IN_EVIDENCE` | 50 | 100% |
| drop top | `TOP3_COVERAGE` | 50 | 100% |
