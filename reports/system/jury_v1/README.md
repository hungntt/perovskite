# Judge panel, first run (superseded)

This is the first run of `perovx eval jury` (raw ratings gzipped in `ratings/`) (2026-12-15, 4,750 ratings, 0 errors). It is kept for transparency and is not
used in the results. Two defects in the material the judges saw were found from these results, and the rubric was revised
once:

1. The evidence text left out the glossary entries of the evidence pack (definition, unit and the model's trend across the
   dataset), although the explainer had them. Sentences that correctly restated the model's dataset-wide trend were flagged
   as unsupported (81 of gpt-oss-120b's flags on Qwen4's single-mode explanations).
2. The rubric gave only one example of a supported caveat. gpt-oss-120b flagged correct caveats such as "SHAP values are not
   causal" as unsupported (most of its flags on Gemma's single-mode explanations).

The current run (`reports/system/jury/`, `jury.md`) adds the glossary to the evidence text (`ratings.evidence_text`) and lists
the kinds of caveat that count as supported (`prompts/en/jury_rubric.md`). The qualification thresholds were not changed.
In this first run the same three judges qualified (gpt-oss-120b, qwen35-122b, gemma-4-31b) and openbiollm-70b did not.
