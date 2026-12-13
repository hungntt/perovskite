# Phase 7: model comparison (2026-12-12)

The same evaluation (`perovx eval run --models all`) with each open-weight model on the Aleph gateway. The tools, evidence, prompts, schemas, Critic and scoring are identical; only the LLM changes. Reasoning is set as low as each model allows. The evaluation judge for the unsupported-sentence metric is `gpt-oss-120b` (reasoning effort medium) for every model, so no model judges its own explanations. Faithful = at least 2 of the top-3 SHAP features named with the correct direction; a fallback counts as not faithful. Rates are mean ± std over 3 repeats; latency is per query, without the judge. Full per-model reports: `reports/system/models/<model>.md`.

## Explanations (explain50, 50 compositions x 3 repeats)

| model | mode | faithful | fallback | Critic flagged first draft | mean revisions | explanations with ≥1 unsupported | NUMBER_MISMATCH sentences | format retries / query | latency median (s) |
|---|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | multi | 100.0% ± 0.0% | 0.0% ± 0.0% | 0% | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 9.3 |
| qwen4-35b-a3b | multi_nocritic | 100.0% ± 0.0% | 0.0% ± 0.0% | n/a | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 9.2 |
| qwen4-35b-a3b | single | 98.0% ± 2.0% | 0.0% ± 0.0% | n/a | 0.00 | 92.0% ± 2.0% | 84 | 0.00 | 12.9 |
| qwen4-35b-a3b | llm_only | 0.0% ± 0.0% | 0.0% ± 0.0% | n/a | 0.00 | 100.0% ± 0.0% | 561 | 0.01 | 13.7 |
| gpt-oss-20b | multi | 100.0% ± 0.0% | 0.0% ± 0.0% | 0% | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 7.0 |
| gpt-oss-20b | multi_nocritic | 100.0% ± 0.0% | 0.0% ± 0.0% | n/a | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 7.0 |
| gpt-oss-20b | single | 42.7% ± 7.0% | 0.0% ± 0.0% | n/a | 0.00 | 37.3% ± 6.1% | 4 | 0.00 | 6.0 |
| gpt-oss-20b | llm_only | 0.0% ± 0.0% | 0.0% ± 0.0% | n/a | 0.00 | 100.0% ± 0.0% | 188 | 0.00 | 5.3 |
| gemma-4-26b-a4b | multi | 100.0% ± 0.0% | 0.0% ± 0.0% | 0% | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 29.6 |
| gemma-4-26b-a4b | multi_nocritic | 100.0% ± 0.0% | 0.0% ± 0.0% | n/a | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 27.8 |
| gemma-4-26b-a4b | single | 98.0% ± 3.5% | 0.0% ± 0.0% | n/a | 0.00 | 0.0% ± 0.0% | 0 | 0.00 | 15.7 |
| gemma-4-26b-a4b | llm_only | 0.0% ± 0.0% | 0.0% ± 0.0% | n/a | 0.00 | 100.0% ± 0.0% | 0 | 0.23 | 8.9 |

## Paired tests within each model (exact McNemar, repeat 0, n = 50)

Faithful: faithful yes/no. Clean: no unsupported sentence. The cells give the p value and, in brackets, the number of compositions where only multi / only the other mode succeeded.

| model | multi vs multi_nocritic: faithful | clean | multi vs single: faithful | clean | multi vs llm_only: faithful | clean |
|---|---|---|---|---|---|---|
| qwen4-35b-a3b | 1 (0/0) | 1 (0/0) | 0.5 (2/0) | 5.7e-14 (45/0) | 1.8e-15 (50/0) | 1.8e-15 (50/0) |
| gpt-oss-20b | 1 (0/0) | 1 (0/0) | 4.7e-10 (32/0) | 4.8e-07 (22/0) | 1.8e-15 (50/0) | 1.8e-15 (50/0) |
| gemma-4-26b-a4b | 1 (0/0) | 1 (0/0) | 1 (0/0) | 1 (0/0) | 1.8e-15 (50/0) | 1.8e-15 (50/0) |

## Queries and inputs (multi mode)

| model | intent, raw LLM | intent, after code validation | invalid_ood handled correctly | LLM-only ΔHf MAE vs DFT (eV/atom) |
|---|---|---|---|---|
| qwen4-35b-a3b | 95.8% ± 1.4% | 97.5% ± 0.0% | 100.0% ± 0.0% | 0.933 |
| gpt-oss-20b | 86.7% ± 3.8% | 95.8% ± 1.4% | 100.0% ± 0.0% | 1.335 |
| gemma-4-26b-a4b | 94.2% ± 1.4% | 97.5% ± 0.0% | 100.0% ± 0.0% | 0.763 |

The system's own out-of-fold ensemble has MAE 0.097 eV/atom on the same 50 compositions, whichever LLM writes the text: the numbers come from the tools.

## Judge agreement (qwen4-35b-a3b explanations: `qwen4-35b-a3b` vs `gpt-oss-120b`)

The qwen4-35b-a3b runs were first judged by qwen4-35b-a3b itself and then re-judged by gpt-oss-120b (`perovx eval rescore --online`). Only non-SHAP sentences go to the judge; the verdict here is the judge's alone, without the deterministic Critic codes.

| mode | sentences | agreement | Cohen's κ | unsupported (qwen4-35b-a3b) | unsupported (gpt-oss-120b) | only qwen4-35b-a3b says unsupported | only gpt-oss-120b says unsupported | explanations with ≥1 unsupported, before → after |
|---|---|---|---|---|---|---|---|---|
| multi | 405 | 100% | n/a | 0% | 0% | 0 | 0 | 0% → 0% |
| multi_nocritic | 405 | 100% | n/a | 0% | 0% | 0 | 0 | 0% → 0% |
| single | 720 | 85% | 0.55 | 14% | 27% | 9 | 99 | 83% → 92% |
| llm_only | 611 | 92% | 0.40 | 90% | 97% | 2 | 44 | 100% → 100% |

