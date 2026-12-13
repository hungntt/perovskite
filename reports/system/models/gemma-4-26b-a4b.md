# Phase 7: system evaluation, gemma-4-26b-a4b (2026-12-12)

LLM `gemma-4-26b-a4b` (open weights, reasoning effort none) through `https://inference.vulcan.alliancecan.ca/v1`; repeats use temperature 0.2 with seeds 0, 1, 2. Unsupported sentence = a deterministic Critic code, or the evaluation judge `gpt-oss-120b` finds it not supported by the evidence. Explanations of the 50 frozen fold-0 compositions (`data/eval/explain50.csv`) are scored against the out-of-fold model `fold0` that never saw them. Latency is wall time per query, with cached LLM calls counted at the latency of the original request, and excludes the evaluation judge. Faithful = at least 2 of the top-3 SHAP features named (tag + glossary alias) with the correct direction; a deterministic fallback counts as NOT faithful unless stated. Rates are mean ± std over repeats.

## Ablation on explain50

| mode | faithful | faithful, repeat 0 [95% CI] | faithful incl. fallback | fallback | mean revisions | unsupported sentences | explanations with ≥1 unsupported | NUMBER_MISMATCH sentences | latency median / p90 (s) | LLM calls / query | tokens / query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 100.0% ± 0.0% | 100% [100%, 100%] | 100.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 29.6 / 42.5 | 3.0 | 6349 |
| multi_nocritic | 100.0% ± 0.0% | 100% [100%, 100%] | 100.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 27.8 / 41.8 | 3.0 | 6324 |
| single | 98.0% ± 3.5% | 100% [100%, 100%] | 98.0% ± 3.5% | 0.0% ± 0.0% | 0.00 | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 15.7 / 18.0 | 1.0 | 4531 |
| llm_only | 0.0% ± 0.0% | 0% [0%, 0%] | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 76.2% ± 1.3% | 100.0% ± 0.0% | 0 | 8.9 / 36.0 | 1.0 | 1563 |

LLM-only ΔHf estimates (no tools): MAE vs DFT **0.763 eV/atom** on 150 estimates, against **0.097 eV/atom** for the system's out-of-fold ensemble on the same 50 compositions.

Out-of-fold share of the scored predictions: 100% (must be 100%).

## Paired comparison (McNemar, exact, repeat 0, faithful yes/no)

| comparison | n | faithful only in multi | faithful only in the other | p |
|---|---|---|---|---|
| multi vs multi nocritic | 50 | 0 | 0 | 1 |
| multi vs single | 50 | 0 | 0 | 1 |
| multi vs llm only | 50 | 50 | 0 | 1.78e-15 |

## Critic codes in mode multi (share of 150 runs)

First round: none.  
Last round: none.

## Orchestrator intent accuracy (queries_nl, 40 queries)

| | task | formulas | stability flag | all |
|---|---|---|---|---|
| LLM intent (raw) | 97.5% ± 0.0% | 97.5% ± 0.0% | 99.2% ± 1.4% | 94.2% ± 1.4% |
| after code validation | 97.5% ± 0.0% | 100.0% ± 0.0% | | 97.5% ± 0.0% |

Raw-intent errors at repeat 0: "Is SrTiO3 thermodynamically stable?" (gold {'task': 'predict', 'formulas': ['SrTiO3']}, got {'task': 'explain', 'formulas': ['SrTiO3']}); "What is the band gap of TiO2?" (gold {'task': 'out_of_scope', 'formulas': []}, got {'task': 'out_of_scope', 'formulas': ['[]']})

## Refusal / warning behaviour (invalid_ood, 30 inputs)

| expected | correct |
|---|---|
| refuse | 100.0% ± 0.0% |
| warn | 100.0% ± 0.0% |
| answer_with_caveat | 100.0% ± 0.0% |
| overall | 100.0% ± 0.0% |

Explanations of warned compositions that restate the warning: 100%.
