# Phase 6a: Explainer spike on dev20 (2026-12-12)

Model `qwen4-35b-a3b` at `https://inference.vulcan.alliancecan.ca/v1` (vLLM `vllm-0.1.dev26393+gf247de72b-tp2-8d57014d`, L40S), temperature 0.0. 20 fold-0 compositions, each explained with the out-of-fold model `fold0`. Faithfulness counts a fallback as NOT faithful. Exit criteria: JSON valid >= 98%, faithfulness >= 90% (explainer + critic), 0 NUMBER_MISMATCH in final outputs.

| setting | JSON valid | faithful (final) | faithful (first draft) | fallback | mean revisions | NUMBER_MISMATCH final | latency median / p90 (s) | tokens / expl. | reasoning tokens | exit |
|---|---|---|---|---|---|---|---|---|---|---|
| explainer|effort=none | 100% | 100% | 100% | 0% | 0.00 | 0 | 5.6 / 6.2 | 4911 | 0 | PASS |
| explainer+critic|effort=none | 100% | 100% | 100% | 0% | 0.00 | 0 | 5.6 / 6.2 | 4911 | 0 | PASS |
| explainer|effort=low | 100% | 100% | 100% | 0% | 0.00 | 0 | 8.9 / 11.8 | 5346 | 255 | PASS |
| explainer+critic|effort=low | 100% | 100% | 100% | 0% | 0.00 | 0 | 8.9 / 10.5 | 5519 | 185 | PASS |

## Critic codes (share of explanations with the code)

- **explainer|effort=none**: first drafts: none; final outputs: none
- **explainer+critic|effort=none**: first drafts: none; final outputs: none
- **explainer|effort=low**: first drafts: none; final outputs: none
- **explainer+critic|effort=low**: first drafts: none; final outputs: none

LLM calls: 89 (38 from cache), prompt tokens 346096, completion tokens 67656, format retries 0, errors 0.
