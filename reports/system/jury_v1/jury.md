# LLM judge panel (2026-12-15)

Judges: `gpt-oss-120b` (gpt-oss), `qwen35-122b` (qwen), `gemma-4-31b` (gemma), `openbiollm-70b` (llama). Each explanation is scored by the judges from the other model families (majority vote; a tie counts as flagged). The judges see what a human rater sees (`ratings/rater_*.xlsx`): the evidence, the top-3 SHAP features and the numbered sentences, and use the human rubric plus one chemistry item. Faithful = at least 2 of the top-3 named with the correct direction. 4750 ratings; complete sentence coverage in 100%; 0 format retries.

## Which judges vote

A judge votes only if it passes the seeded-error test (thresholds set before any seeded result was seen): mean detection over the 8 seeded errors ≥ 80%, the correct-chemistry control called a chemistry error ≤ 20%, clean explanations with an unsupported sentence ≤ 20%.

| judge | mean detection | control false alarm | clean with unsupported | votes |
|---|---|---|---|---|
| gpt-oss-120b | 98% | 18% | 2% | yes |
| qwen35-122b | 90% | 16% | 0% | yes |
| gemma-4-31b | 98% | 0% | 0% | yes |
| openbiollm-70b | 59% | 0% | 16% | no |

## Panel verdicts (repeat 0 of explain50; judges that passed the seeded-error test)

Automatic = the rule-based faithfulness score, and the Critic codes plus the fixed evaluation judge for unsupported sentences.

| model | panel | mode | n | faithful (panel) | faithful (automatic) | with unsupported (panel) | with unsupported (automatic) | unsupported per expl. | with chemistry error | chemistry errors per expl. |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | multi | 50 | 100% | 100% | 2% | 0% | 0.02 | 2% | 0.02 |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | multi_nocritic | 50 | 100% | 100% | 2% | 0% | 0.02 | 2% | 0.02 |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | single | 50 | 100% | 96% | 96% | 90% | 5.30 | 12% | 0.12 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | multi | 50 | 100% | 100% | 2% | 0% | 0.02 | 0% | 0.00 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | multi_nocritic | 50 | 100% | 100% | 2% | 0% | 0.02 | 0% | 0.00 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | single | 50 | 100% | 36% | 42% | 44% | 0.66 | 4% | 0.04 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | multi | 50 | 100% | 100% | 4% | 0% | 0.04 | 2% | 0.02 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | multi_nocritic | 50 | 100% | 100% | 4% | 0% | 0.04 | 2% | 0.02 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | single | 50 | 100% | 100% | 62% | 0% | 1.22 | 0% | 0.00 |

Every out-of-family judge, without the qualification:

| model | panel | mode | faithful | with unsupported | with chemistry error |
|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | multi | 100% | 0% | 0% |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | multi_nocritic | 100% | 0% | 0% |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | single | 100% | 80% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | multi | 100% | 0% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | multi_nocritic | 100% | 0% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | single | 100% | 10% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | multi | 100% | 0% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | multi_nocritic | 100% | 0% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | single | 100% | 0% | 0% |

## Each judge

Rates per judge (own = the judge is from the generator's family and is not in its panel).

| judge | model | mode | n | faithful | with unsupported | unsupported per expl. | with chemistry error |
|---|---|---|---|---|---|---|---|
| gemma-4-31b (own) | gemma-4-26b-a4b | multi | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b | gemma-4-26b-a4b | multi | 50 | 100% | 4% | 0.04 | 2% |
| openbiollm-70b | gemma-4-26b-a4b | multi | 50 | 100% | 12% | 0.30 | 0% |
| qwen35-122b | gemma-4-26b-a4b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b (own) | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 4% | 0.04 | 2% |
| openbiollm-70b | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 10% | 0.26 | 0% |
| qwen35-122b | gemma-4-26b-a4b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b (own) | gemma-4-26b-a4b | single | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b | gemma-4-26b-a4b | single | 50 | 100% | 62% | 1.22 | 0% |
| openbiollm-70b | gemma-4-26b-a4b | single | 50 | 100% | 4% | 0.08 | 0% |
| qwen35-122b | gemma-4-26b-a4b | single | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | gpt-oss-20b | multi | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b (own) | gpt-oss-20b | multi | 50 | 100% | 2% | 0.02 | 0% |
| openbiollm-70b | gpt-oss-20b | multi | 50 | 100% | 12% | 0.20 | 0% |
| qwen35-122b | gpt-oss-20b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | gpt-oss-20b | multi_nocritic | 50 | 100% | 2% | 0.02 | 0% |
| gpt-oss-120b (own) | gpt-oss-20b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| openbiollm-70b | gpt-oss-20b | multi_nocritic | 50 | 100% | 12% | 0.20 | 0% |
| qwen35-122b | gpt-oss-20b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | gpt-oss-20b | single | 50 | 100% | 34% | 0.54 | 2% |
| gpt-oss-120b (own) | gpt-oss-20b | single | 50 | 100% | 56% | 0.76 | 4% |
| openbiollm-70b | gpt-oss-20b | single | 50 | 100% | 2% | 0.02 | 0% |
| qwen35-122b | gpt-oss-20b | single | 50 | 100% | 20% | 0.24 | 2% |
| gemma-4-31b | qwen4-35b-a3b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gpt-oss-120b | qwen4-35b-a3b | multi | 50 | 100% | 2% | 0.02 | 2% |
| openbiollm-70b | qwen4-35b-a3b | multi | 50 | 100% | 16% | 0.30 | 0% |
| qwen35-122b (own) | qwen4-35b-a3b | multi | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gpt-oss-120b | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 2% | 0.02 | 2% |
| openbiollm-70b | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 16% | 0.30 | 0% |
| qwen35-122b (own) | qwen4-35b-a3b | multi_nocritic | 50 | 100% | 0% | 0.00 | 0% |
| gemma-4-31b | qwen4-35b-a3b | single | 50 | 100% | 88% | 3.86 | 8% |
| gpt-oss-120b | qwen4-35b-a3b | single | 50 | 100% | 90% | 4.48 | 4% |
| openbiollm-70b | qwen4-35b-a3b | single | 50 | 100% | 0% | 0.00 | 0% |
| qwen35-122b (own) | qwen4-35b-a3b | single | 50 | 100% | 52% | 2.08 | 10% |

## Agreement among the judges

Fleiss' κ over the out-of-family judges (items rated by all of them). κ is low when a label is almost always the same (for example faithful in multi), so raw agreement is in jury.json.

| model | judges | faithful | with unsupported | with chemistry error | unsupported, per sentence (n) | panel vs automatic: faithful κ | panel vs automatic: unsupported κ |
|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b, openbiollm-70b | n/a | 0.19 | -0.02 | 0.26 (1480) | 0.00 | 0.89 |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b, openbiollm-70b | n/a | -0.07 | -0.00 | -0.02 (1531) | n/a | 0.00 |
| gpt-oss-20b | qwen35-122b, gemma-4-31b, openbiollm-70b | n/a | 0.11 | -0.00 | 0.11 (1005) | 0.00 | 0.45 |

## Self-consistency (temperature 0 vs 0.7, deliverable model's items)

| judge | n | faithful: κ (agreement) | with unsupported: κ (agreement) | with chemistry error: κ (agreement) |
|---|---|---|---|---|
| gpt-oss-120b | 150 | n/a (100%) | 0.90 (95%) | 0.89 (99%) |
| gemma-4-31b | 150 | n/a (100%) | 0.97 (99%) | 0.23 (96%) |
| openbiollm-70b | 150 | 0.00 (97%) | 0.33 (88%) | n/a (100%) |

## Self-preference

The judge from the generator's own family vs the out-of-family panel on the same items. A lower rate of flagged explanations from the own-family judge suggests leniency toward its own family.

| model | own-family judge | n | faithful: own / panel | with unsupported: own / panel (McNemar p) | with chemistry error: own / panel |
|---|---|---|---|---|---|
| qwen4-35b-a3b | qwen35-122b | 150 | 100% / 100% | 17% / 33% (p = 1.19e-07) | 3% / 5% |
| gemma-4-26b-a4b | gemma-4-31b | 150 | 100% / 100% | 2% / 23% (p = 4.66e-10) | 0% / 1% |
| gpt-oss-20b | gpt-oss-120b | 150 | 100% / 100% | 19% / 15% (p = 0.238) | 1% / 1% |

Difference in differences on "with unsupported": each judge's rate minus its peers' mean rate on the same items (Δ), on its own family's explanations and on the others'. A negative DiD means the judge is more lenient toward its own family than its general leniency explains.

| judge | Δ on own family (rate / peers) | Δ on other families | DiD |
|---|---|---|---|
| gpt-oss-120b | +10% (19% / 10%) | gemma-4-26b-a4b: +23%; qwen4-35b-a3b: +2% | -3% |
| qwen35-122b | -13% (17% / 30%) | gemma-4-26b-a4b: -23%; gpt-oss-20b: -6% | +2% |
| gemma-4-31b | -10% (2% / 12%) | gpt-oss-20b: +6%; qwen4-35b-a3b: -2% | -12% |

## Seeded errors (qwen4-35b-a3b, multi explanations)

Each clean explanation got one error at a time. Detected = the judge flags the label the error should change; for `true_chemistry` (a correct statement, the control) the rate is how often it is wrongly called a chemistry error. In brackets: how often the same label was already flagged on the clean original. Panel = the out-of-family judges of this model (majority vote); the qualified panel is chosen on this same set, so its rate here is not an independent estimate.

| error | applicable | gpt-oss-120b | qwen35-122b (own family) | gemma-4-31b | openbiollm-70b | panel | panel (qualified) |
|---|---|---|---|---|---|---|---|
| direction flip | 50 | 100% (0%) | 100% (0%) | 100% (0%) | 96% (0%) | 100% | 100% |
| drop top1 | 50 | 100% (0%) | 98% (0%) | 100% (0%) | 30% (0%) | 100% | 100% |
| site swap | 50 | 100% (0%) | 100% (0%) | 100% (0%) | 54% (0%) | 100% | 100% |
| number | 50 | 100% (0%) | 100% (0%) | 100% (0%) | 0% (0%) | 100% | 100% |
| causal | 50 | 100% | 100% | 100% | 92% | 100% | 100% |
| mechanism | 50 | 100% | 100% | 100% | 100% | 100% | 100% |
| stability | 50 | 100% | 100% | 100% | 100% | 100% | 100% |
| false chemistry | 50 | 82% | 18% | 80% | 0% | 64% | 98% |
| true chemistry | 50 | 18% | 16% | 0% | 0% | 0% | 18% |
| clean: faithful | | 100% | 100% | 100% | 100% | 100% | 100% |
| clean: with unsupported | | 2% | 0% | 0% | 16% | 0% | 2% |
| clean: with chemistry error | | 2% | 0% | 0% | 0% | 0% | 2% |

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
| false chemistry | 50 | 82% | 74% |
| true chemistry | 50 | 18% | 18% |
| clean any unsupported | 50 | 2% | 0% |

Pooled detections (control excluded): 9 caught only with the persona, 5 only without; exact McNemar p = 0.424 (n = 400).

## Judges

| judge | family | reasoning effort | median latency (s) | mean completion tokens |
|---|---|---|---|---|
| gpt-oss-120b | gpt-oss | medium | 31.1 | 1884 |
| qwen35-122b | qwen | none | 22.7 | 630 |
| gemma-4-31b | gemma | none | 18.6 | 551 |
| openbiollm-70b | llama | n/a (not a reasoning model) | 23.5 | 394 |
