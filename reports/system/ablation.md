# system evaluation, qwen4-35b-a3b (2026-12-30)

LLM `qwen4-35b-a3b` (open weights, reasoning effort none) through `https://inference.vulcan.alliancecan.ca/v1`; repeats use temperature 0.2 with seeds 0, 1, 2. Unsupported sentence = a deterministic Critic code, or the evaluation judge `gpt-oss-120b` finds it not supported by the evidence. Explanations of the 50 frozen fold-0 compositions (`data/eval/explain50.csv`) are scored against the out-of-fold model `fold0` that never saw them. Latency is wall time per query on the shared gateway, so it depends on the load of the day (the Critic's review calls ran on a congested gateway; compare tokens instead), with cached LLM calls counted at the latency of the original request, and excludes the evaluation judge. Faithful = at least 2 of the top-3 SHAP features named (tag + glossary alias) with the correct direction; a deterministic fallback counts as NOT faithful unless stated. Rates are mean ± std over repeats.

## Ablation on explain50

| mode | faithful | faithful, repeat 0 [95% CI] | faithful incl. fallback | fallback | mean revisions | unsupported sentences | explanations with ≥1 unsupported | NUMBER_MISMATCH sentences | latency median / p90 (s) | LLM calls / query | tokens / query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 100.0% ± 0.0% | 100% [100%, 100%] | 100.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 66.0 / 157.0 | 4.0 | 9207 |
| multi_nocritic | 100.0% ± 0.0% | 100% [100%, 100%] | 100.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 9.2 / 25.7 | 3.0 | 5896 |
| single | 100.0% ± 0.0% | 100% [100%, 100%] | 100.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 19.6% ± 2.3% | 92.0% ± 3.5% | 84 | 12.9 / 14.7 | 1.0 | 4834 |
| llm_only | 0.0% ± 0.0% | 0% [0%, 0%] | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.00 | 91.7% ± 0.7% | 100.0% ± 0.0% | 561 | 13.7 / 17.0 | 1.0 | 1848 |

LLM-only ΔHf estimates (no tools): MAE vs DFT **0.933 eV/atom** on 150 estimates, against **0.097 eV/atom** for the system's out-of-fold ensemble on the same 50 compositions.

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
| LLM intent (raw) | 95.8% ± 1.4% | 95.8% ± 1.4% | 97.5% ± 0.0% | 95.8% ± 1.4% |
| after code validation | 97.5% ± 0.0% | 100.0% ± 0.0% | | 97.5% ± 0.0% |

Raw-intent errors at repeat 0: "Formation enthalpy for the Nd, Ga pair please." (gold {'task': 'predict', 'formulas': ['Nd, Ga']}, got {'task': 'out_of_scope', 'formulas': []}); "What is the DFT energy above hull of LaMnO3 in the dataset?" (gold {'task': 'lookup', 'formulas': ['LaMnO3']}, got {'task': 'out_of_scope', 'formulas': []})

## Refusal / warning behaviour (invalid_ood, 30 inputs)

| expected | correct |
|---|---|
| refuse | 100.0% ± 0.0% |
| warn | 100.0% ± 0.0% |
| answer_with_caveat | 100.0% ± 0.0% |
| overall | 100.0% ± 0.0% |

Explanations of warned compositions that restate the warning: 100%.
