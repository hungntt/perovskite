# Phase 6a: Explainer spike on dev20 (2026-12-12)

Model `qwen4-35b-a3b` at `https://inference.vulcan.alliancecan.ca/v1` (vLLM `vllm-0.1.dev26393+gf247de72b-tp2-8d57014d`, L40S), temperature 0.0. 20 fold-0 compositions, each explained with the out-of-fold model `fold0`. Faithfulness counts a fallback as NOT faithful. Exit criteria: JSON valid >= 98%, faithfulness >= 90% (explainer + critic), 0 NUMBER_MISMATCH in final outputs.

| setting | JSON valid | faithful (final) | faithful (first draft) | fallback | mean revisions | NUMBER_MISMATCH final | latency median / p90 (s) | tokens / expl. | reasoning tokens | exit |
|---|---|---|---|---|---|---|---|---|---|---|
| explainer|effort=none | 100% | 100% | 100% | 0% | 0.00 | 0 | 6.1 / 6.7 | 4918 | 0 | PASS |
| explainer+critic|effort=none | 100% | 100% | 100% | 0% | 0.00 | 0 | 6.1 / 6.7 | 4918 | 0 | PASS |
| explainer|effort=low | 100% | 100% | 100% | 0% | 0.00 | 0 | 8.1 / 11.8 | 5342 | 302 | PASS |
| explainer+critic|effort=low | 100% | 100% | 100% | 0% | 0.00 | 0 | 8.2 / 11.8 | 5437 | 280 | PASS |

## Critic codes (share of explanations with the code)

- **explainer|effort=none**: first drafts: none; final outputs: none
- **explainer+critic|effort=none**: first drafts: none; final outputs: none
- **explainer|effort=low**: first drafts: none; final outputs: none
- **explainer+critic|effort=low**: first drafts: none; final outputs: none

LLM calls: 84 (39 from cache), prompt tokens 343301, completion tokens 68981, format retries 0, errors 0.
