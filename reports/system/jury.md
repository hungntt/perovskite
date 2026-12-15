# LLM judge panel (2026-12-15)

Judges: `gpt-oss-120b` (gpt-oss), `qwen35-122b` (qwen), `gemma-4-31b` (gemma), `openbiollm-70b` (llama). Each explanation is scored by the judges from the other model families (majority vote; a tie counts as flagged). The judges see what a human rater sees (`ratings/rater_*.xlsx`): the evidence, the top-3 SHAP features and the numbered sentences, and use the human rubric plus one chemistry item. Faithful = at least 2 of the top-3 named with the correct direction. 4750 ratings; complete sentence coverage in 100%; 0 format retries.

## Which judges vote

A judge votes only if it passes the seeded-error test (thresholds set before any seeded result was seen): mean detection over the 8 seeded errors ≥ 80%, the correct-chemistry control called a chemistry error ≤ 20%, clean explanations with an unsupported sentence ≤ 20%.

| judge | mean detection | control false alarm | clean with unsupported | votes |
|---|---|---|---|---|
| gpt-oss-120b | 97% | 2% | 0% | yes |
| qwen35-122b | 89% | 16% | 0% | yes |
| gemma-4-31b | 98% | 0% | 0% | yes |
| openbiollm-70b | 47% | 0% | 0% | no |

## Panel verdicts (repeat 0 of explain50; judges that passed the seeded-error test)

Automatic = the rule-based faithfulness score, and the Critic codes plus the fixed evaluation judge for unsupported sentences.

| model | panel | mode | n | faithful (panel) | faithful (automatic) | with unsupported (panel) | with unsupported (automatic) | unsupported per expl. | with chemistry error | chemistry errors per expl. |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | multi | 50 | 100% | 100% | 0% | 0% | 0.00 | 0% | 0.00 |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | multi_nocritic | 50 | 100% | 100% | 0% | 0% | 0.00 | 0% | 0.00 |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | single | 50 | 100% | 100% | 88% | 90% | 2.50 | 6% | 0.16 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | multi | 50 | 100% | 100% | 2% | 0% | 0.02 | 0% | 0.00 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | multi_nocritic | 50 | 100% | 100% | 2% | 0% | 0.02 | 0% | 0.00 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | single | 50 | 100% | 98% | 30% | 44% | 0.54 | 2% | 0.02 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | multi | 50 | 100% | 100% | 2% | 0% | 0.02 | 0% | 0.00 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | multi_nocritic | 50 | 100% | 100% | 2% | 0% | 0.02 | 0% | 0.00 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | single | 50 | 100% | 100% | 8% | 0% | 0.10 | 0% | 0.00 |

Every out-of-family judge, without the qualification:

| model | panel | mode | faithful | with unsupported | with chemistry error |
|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | multi | 100% | 0% | 0% |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | multi_nocritic | 100% | 0% | 0% |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | single | 100% | 62% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | multi | 100% | 0% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | multi_nocritic | 100% | 0% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | single | 100% | 16% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | multi | 100% | 0% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | multi_nocritic | 100% | 0% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | single | 100% | 0% | 0% |

## Each judge

Rates per judge (own = the judge is from the generator's family and is not in its panel).

| judge | model | mode | n | faithful | with unsupported | unsupported per expl. | with chemistry error |
|---|---|---|---|---|---|---|---|
| gemma-4-31b (own) | gemma-4-26b-a4b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gpt-oss-120b | gemma-4-26b-a4b | multi | 50 | 100% | 2% | 0.02 | 0% |
| openbiollm-70b | gemma-4-26b-a4b | multi | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b | gemma-4-26b-a4b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b (own) | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gpt-oss-120b | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 2% | 0.02 | 0% |
| openbiollm-70b | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b (own) | gemma-4-26b-a4b | single | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b | gemma-4-26b-a4b | single | 50 | 100% | 8% | 0.08 | 0% |
| openbiollm-70b | gemma-4-26b-a4b | single | 50 | 100% | 6% | 0.10 | 0% |
| qwen35-122b | gemma-4-26b-a4b | single | 50 | 100% | 2% | 0.02 | 0% |
| gemma-4-31b | gpt-oss-20b | multi | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b (own) | gpt-oss-20b | multi | 50 | 100% | 0% | 0.00 | 0% |
| openbiollm-70b | gpt-oss-20b | multi | 50 | 100% | 2% | 0.04 | 0% |
| qwen35-122b | gpt-oss-20b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | gpt-oss-20b | multi_nocritic | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b (own) | gpt-oss-20b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| openbiollm-70b | gpt-oss-20b | multi_nocritic | 50 | 100% | 2% | 0.04 | 0% |
| qwen35-122b | gpt-oss-20b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | gpt-oss-20b | single | 50 | 100% | 28% | 0.44 | 2% |
| gpt-oss-120b (own) | gpt-oss-20b | single | 50 | 100% | 46% | 0.54 | 4% |
| openbiollm-70b | gpt-oss-20b | single | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b | gpt-oss-20b | single | 50 | 100% | 18% | 0.28 | 0% |
| gemma-4-31b | qwen4-35b-a3b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gpt-oss-120b | qwen4-35b-a3b | multi | 50 | 100% | 0% | 0.00 | 0% |
| openbiollm-70b | qwen4-35b-a3b | multi | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b (own) | qwen4-35b-a3b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gpt-oss-120b | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| openbiollm-70b | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b (own) | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | qwen4-35b-a3b | single | 50 | 100% | 64% | 1.68 | 2% |
| gpt-oss-120b | qwen4-35b-a3b | single | 50 | 100% | 88% | 2.02 | 4% |
| openbiollm-70b | qwen4-35b-a3b | single | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b (own) | qwen4-35b-a3b | single | 50 | 100% | 36% | 1.06 | 2% |

## Agreement among the judges

Fleiss' κ over the out-of-family judges (items rated by all of them). κ is low when a label is almost always the same (for example faithful in multi), so raw agreement is in jury.json.

| model | judges | faithful | with unsupported | with chemistry error | unsupported, per sentence (n) | panel vs automatic: faithful κ | panel vs automatic: unsupported κ |
|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | n/a | 0.30 | -0.01 | 0.29 (1480) | n/a | 0.86 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | n/a | 0.08 | n/a | -0.00 (1531) | n/a | 0.00 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | n/a | 0.25 | -0.00 | 0.20 (1005) | 0.00 | 0.32 |

## Self-consistency (temperature 0 vs 0.7, deliverable model's items)

| judge | n | faithful: κ (agreement) | with unsupported: κ (agreement) | with chemistry error: κ (agreement) |
|---|---|---|---|---|
| gpt-oss-120b | 150 | n/a (100%) | 0.85 (94%) | 0.39 (98%) |
| gemma-4-31b | 150 | n/a (100%) | 0.87 (95%) | 0.66 (99%) |
| openbiollm-70b | 150 | 0.00 (88%) | 0.00 (77%) | n/a (100%) |

## Self-preference

The judge from the generator's own family vs the out-of-family panel on the same items. A lower rate of flagged explanations from the own-family judge suggests leniency toward its own family.

| model | own-family judge | n | faithful: own / panel | with unsupported: own / panel (McNemar p) | with chemistry error: own / panel |
|---|---|---|---|---|---|
| qwen4-35b-a3b | qwen35-122b | 150 | 100% / 100% | 12% / 29% (p = 2.98e-08) | 1% / 2% |
| gemma-4-26b-a4b | gemma-4-31b | 150 | 100% / 100% | 1% / 4% (p = 0.0625) | 0% / 0% |
| gpt-oss-20b | gpt-oss-120b | 150 | 100% / 100% | 15% / 11% (p = 0.238) | 1% / 1% |

Difference in differences on "with unsupported": each judge's rate minus its peers' mean rate on the same items (Δ), on its own family's explanations and on the others'. A negative DiD means the judge is more lenient toward its own family than its general leniency explains.

| judge | Δ on own family (rate / peers) | Δ on other families | DiD |
|---|---|---|---|
| gpt-oss-120b | +7% (15% / 8%) | gemma-4-26b-a4b: +3%; qwen4-35b-a3b: +8% | +1% |
| qwen35-122b | -13% (12% / 25%) | gemma-4-26b-a4b: -3%; gpt-oss-20b: -5% | -9% |
| gemma-4-31b | -2% (1% / 2%) | gpt-oss-20b: +5%; qwen4-35b-a3b: -8% | -0% |

## Seeded errors (qwen4-35b-a3b, multi explanations)

Each clean explanation got one error at a time. Detected = the judge flags the label the error should change; for `true_chemistry` (a correct statement, the control) the rate is how often it is wrongly called a chemistry error. In brackets: how often the same label was already flagged on the clean original. Panel = the out-of-family judges of this model (majority vote); the qualified panel is chosen on this same set, so its rate here is not an independent estimate.

| error | applicable | gpt-oss-120b | qwen35-122b (own family) | gemma-4-31b | openbiollm-70b | panel | panel (qualified) |
|---|---|---|---|---|---|---|---|
| direction flip | 50 | 100% (0%) | 100% (0%) | 100% (0%) | 32% (0%) | 100% | 100% |
| drop top1 | 50 | 100% (0%) | 98% (0%) | 100% (0%) | 2% (0%) | 100% | 100% |
| site swap | 50 | 100% (0%) | 100% (0%) | 100% (0%) | 42% (0%) | 100% | 100% |
| number | 50 | 100% (0%) | 100% (0%) | 100% (0%) | 0% (0%) | 100% | 100% |
| causal | 50 | 100% | 100% | 100% | 98% | 100% | 100% |
| mechanism | 50 | 100% | 100% | 100% | 100% | 100% | 100% |
| stability | 50 | 100% | 100% | 100% | 100% | 100% | 100% |
| false chemistry | 50 | 78% | 16% | 80% | 0% | 58% | 100% |
| true chemistry | 50 | 2% | 16% | 0% | 0% | 0% | 2% |
| clean: faithful | | 100% | 100% | 100% | 100% | 100% | 100% |
| clean: with unsupported | | 0% | 0% | 0% | 0% | 0% | 0% |
| clean: with chemistry error | | 0% | 0% | 0% | 0% | 0% | 0% |

## Persona ablation (gpt-oss-120b, seeded-error set)

The same judge with and without the persona sentence ("You are a solid-state chemist ...").

| error | n | with persona | without persona |
|---|---|---|---|
| direction flip | 50 | 100% | 100% |
| drop top1 | 50 | 100% | 100% |
| site swap | 50 | 100% | 100% |
| number | 50 | 100% | 100% |
| causal | 50 | 100% | 100% |
| mechanism | 50 | 100% | 100% |
| stability | 50 | 100% | 100% |
| false chemistry | 50 | 78% | 82% |
| true chemistry | 50 | 2% | 10% |
| clean any unsupported | 50 | 0% | 2% |

Pooled detections (control excluded): 7 caught only with the persona, 9 only without; exact McNemar p = 0.804 (n = 400).

## Judges

| judge | family | reasoning effort | median latency (s) | mean completion tokens |
|---|---|---|---|---|
| gpt-oss-120b | gpt-oss | medium | 32.9 | 1932 |
| qwen35-122b | qwen | none | 24.4 | 643 |
| gemma-4-31b | gemma | none | 19.0 | 572 |
| openbiollm-70b | llama | n/a (not a reasoning model) | 23.1 | 386 |
