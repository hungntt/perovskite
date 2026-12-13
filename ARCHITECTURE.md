# Architecture

perovx predicts the formation enthalpy (ΔHf) of ABO3 perovskite oxides with a LightGBM ensemble and explains each prediction in
plain English through four LLM agents. All phases of the plan are built. Data, ML, routing, XAI and the deterministic tools are
Phases 0–4. The agents are Phase 6, the evaluation is Phase 7, case studies are Phase 8, the release is Phase 8.5 and the paper
artifacts are Phase 9. RAG and the external-database cross-check were removed from scope (addendum 4).

## Principle: numbers come from tools, never from an LLM

Deterministic Python produces:
- formula parsing and A/B site handling;
- features, predictions and uncertainty;
- SHAP values and DFT lookups;
- every number shown to a user.

An LLM may choose which tools to run and write prose around their output. It may not produce, alter or round a number, or
assign a site. Both small local LLMs mis-parsed SrTiO3's sites in the feasibility check, so this rule is not negotiable. The
next section lists the five layers that enforce it.

## How LLM numbers are prevented

1. **The prediction block is rendered by code.** This covers the predicted ΔHf, the other A/B order, the DFT reference, the
   uncertainty level, the warnings and the stability note (`tools/render.py`, `agents/compose.py`). The LLM's prose comes after
   this block and never replaces it.
2. **The Explainer receives pre-formatted strings.** `EvidencePack.to_prompt_json()` is the only material it sees, and every
   number in it is already a string at its display precision (SHAP to 3 decimals, ΔHf to 3 decimals, oxidation states as
   integers). The prompt says to copy numbers verbatim and never to compute.
3. **The Critic checks every number.** `NUMBER_MISMATCH` compares each number in the prose with the numbers in the serialised
   pack. A number must match within `number_tolerance` or at its stated rounding. The check ignores formula subscripts, ion
   charges and ordinals.
4. **The Predictor's one-sentence note is discarded if it contains a number,** or causal or stability wording. A deterministic
   sentence replaces it.
5. **If the Explainer cannot pass the Critic within two revisions, a fallback replaces it.** The fallback is the deterministic
   explanation from `render.shap_sentences`. It is marked as a fallback, and evaluation counts it as not faithful.

## LLM backend

| Setting | Value (`configs/llm.yaml`) |
|---|---|
| Model | `qwen4-35b-a3b`: Qwen4-35B-A3B, open weights, mixture of experts (35B total, about 3B active per token), FP8 |
| Server | Aleph Inference Gateway of the Digital Research Alliance of Canada (Vulcan, vLLM on 2× L40S), `https://inference.vulcan.alliancecan.ca/v1` |
| Calls | OpenAI-compatible chat completions. Every agent output uses `response_format: json_schema` with `strict: true`, built from the pydantic schemas by `llm.strict_schema` |
| Decoding | temperature 0.0, seed 0. Evaluation repeats use temperature 0.2 with seeds 0, 1, 2. `reasoning_effort: none` was chosen in the Phase 6a spike: `low` gave the same faithfulness and was 60% slower |
| Robustness | Bounded retries on 503 (`model_scaled_to_zero`, `model_not_ready`, `insufficient_capacity`) and 429 within `retry_deadline_s`. No retry on 400 or 404. A reply that fails schema validation is re-asked up to `format_retries` times |
| Cache and traces | SQLite disk cache keyed on the full request body (`.cache/llm_cache.sqlite`), so `--offline` replays every result without the server. JSONL traces in `traces/` |
| Key | `ALEPH_API_KEY` from the environment or a git-ignored `.env`. On Vulcan, jobs read `TYK_KEY` from `~/.aleph_tyk.env`. The key is never logged; `perovx llm check` prints where the key came from, not the key |
| Evaluation judge | `judge`: `gpt-oss-120b` (OpenAI gpt-oss-120b, open weights, 117B MoE, about 5.1B active), reasoning effort medium. It decides whether a non-SHAP sentence is supported by the evidence for the unsupported-sentence metric. It is held fixed for every model compared and is not one of them, so no model judges its own explanations |
| Model comparison | `benchmark_models`: `qwen4-35b-a3b` (reasoning none), `gpt-oss-20b` (low, its minimum; it always reasons) and `gemma-4-26b-a4b` (none). `llm_config_for(model)` applies the per-model settings; everything else is shared |

Any OpenAI-compatible server that supports `json_schema` response formats works: change `base_url`, `model` and
`api_key_env`. A local vLLM server is one example.

## Agent graph

```
START -> orchestrator_intent -> parse_validate --(out of scope / all refused)--> compose_refusal -> END
                                      '--ok--> predictor --(predict | lookup)--> compose -> END
                                                   '--(explain | compare)--> explainer -> critic --pass--> compose -> END
                                                                                 ^          '--revise (n < 2)--'
                                                                                 '-- still failing --> fallback -> compose
```

LangGraph `StateGraph` (`agents/graph.py`). The same tools, evidence and LLM serve four modes, which are the Phase 7 ablation:

| Mode | What runs |
|---|---|
| `multi` | The full graph above |
| `multi_nocritic` | Explainer → compose. No revision; fallback only when the LLM returns no valid JSON |
| `single` | Deterministic intent and tools, then one LLM call per composition with a generic prompt (no roles, no Critic) |
| `llm_only` | No tools. The LLM estimates ΔHf and explains it on its own. Its number is recorded for the evaluation and never shown as a prediction |

## Agents

| Agent | LLM output (schema) | Inputs | Code guardrails |
|---|---|---|---|
| Orchestrator | `Intent(task, formulas, tool_plan, asks_about_stability)` | the user's query and the regex formula candidates | `validate_intent` keeps only formulas found in the query, adds missing required tools, and overrides `out_of_scope` when a valid formula is present. If the LLM fails, `heuristic_intent` takes over |
| Predictor | `PredictorNote(note)`, one sentence | the tool outputs (prediction kind, uncertainty level, warnings) | the note is replaced if it contains a number, or causal or stability wording |
| Explainer | `Explanation(sentences[], caveats[])`. Each sentence has `text`, `kind` (shap, descriptor, dft, context), `feature_ids`, `directions[]` and `evidence_ids[]` | `EvidencePack` (top-5 SHAP with labels and direction phrases, descriptors, glossary entries, DFT reference, warnings, chemistry conflicts) | the Critic; `Explanation.prose()` joins the sentences, and code adds the caveats |
| Critic | `CriticJudgement` (LLM part only) | the explanation and the pack | nine deterministic checks run first; the LLM reviews only `context` sentences against the glossary entry they cite |

### Tool calling without native tool calls

V9 lists tool calling as a technique. vLLM servers often lack native function calling, so tool use is model-chosen and
code-dispatched:
- The Orchestrator's `Intent` has a field `tool_plan: list[ToolName]`, and strict JSON decoding limits it to the allowed tool
  names: `parse_formula`, `validate`, `predict`, `lookup_dft`, `shap_explain`.
- Code validates the plan against `REQUIRED_TOOLS[task]`. Missing tools are added, and the correction is recorded in
  `intent_corrections`.
- Code then runs the tools in `TOOL_ORDER`. No tool argument comes from the LLM except the formula strings, and those are
  re-parsed and must appear in the query.

## Tools (deterministic, `src/perovx/tools/`)

| Tool | Module | Output |
|---|---|---|
| `parse_formula` | `formula.py` | `ParsedComposition`. Accepts `SrTiO3`, `Sr, Ti` / `Sr Ti` (unordered pair: both orders), and `A=Sr B=Ti` / `A: Sr, B: Ti` (explicit order). Otherwise a coded refusal |
| `validate` | `formula.py` | domain flags (73-element grid, oxidation-state rule, charge balance) |
| `predict` | `predict.py` | `Prediction`: both A/B orders. Each order has the ensemble mean, std, uncertainty level, kNN distance, applicability-domain flags, the coordination numbers of the Shannon radii and `radius_cn_fallback`. The lower order is reported unless the user fixed the order |
| `lookup_dft` | `lookup.py` | `DFTLookup`: Emery & Wolverton (2017) ΔHf per labelled order, or "no DFT value in the dataset" |
| policy | `policy.py` | `PolicyDecision`: refusal, warning and stability messages (table below) |
| `shap_explain` | `explain.py` | top-k TreeSHAP items of the same bundle that made the prediction (additive to 1e-3 eV/atom) |
| render | `render.py` | every user-facing number and sentence of the prediction block |

`runtime.SystemContext` holds the router, glossary and bundles. It runs the chain warm in a median of 292 ms (p90 317 ms) on an
NVIDIA GB10 (20 Arm cores), so 100% of 200 compositions stay under 1 s; see `scripts/measure_warm_latency.py`.

## Evidence ids and schemas

Every `ExplanationSentence.evidence_ids` entry is one of `shap:<feature_id>`, `glossary:<feature_id>`, `descriptor:<name>` or
`dft:<composition_key>`, and must be in `EvidencePack.allowed_evidence_ids`. A `context` sentence (general chemistry) must cite
a `glossary:` entry and must not go beyond what that entry says.

All LLM schemas are in `agents/schemas.py`: `Intent`, `PredictorNote`, `Explanation`, `CriticJudgement` and `LLMOnlyAnswer`. A
test checks that each one is valid under strict JSON-schema decoding: every object closed, every field required, no open maps,
no numeric bounds. Evidence classes are in `agents/evidence.py`, and the final response (`FinalResponse`, `ResponseItem`) is in
`agents/compose.py`.

## Critic codes

| Code | Fires when |
|---|---|
| `EVIDENCE_ID_UNKNOWN` | an evidence id is not in the pack |
| `FEATURE_NOT_IN_EVIDENCE` | a feature is tagged or named that is not among the pack's SHAP items or descriptors. A descriptor counts under its own name (`oxB_sf`, `mu_sf`) and under the glossary feature that explains it (`oxA_sf`, `rB_sf`); before the model comparison only the glossary feature counted, a false positive that Gemma and gpt-oss triggered |
| `DIRECTION_MISMATCH` | a shap or descriptor sentence states a direction (in its tag or its text) opposite to the instance SHAP sign |
| `TOP3_COVERAGE` | fewer than 2 of the top-3 SHAP features are named with the correct direction |
| `NUMBER_MISMATCH` | a number does not match any evidence value |
| `CAUSAL_LANGUAGE` | causal wording appears ("causes", "governs", ...; lexicon in `configs/agents.yaml`) |
| `STABILITY_OVERCLAIM` | stability wording appears without the caveat that ΔHf is not thermodynamic stability |
| `MISSING_OOD_WARNING` | a warning of the prediction (`knn_far`, `element_not_in_training`, `uncertainty_very_high`) is not restated |
| `CHEM_CONFLICT_UNFLAGGED` | a top-3 attribution contradicts the chemists' `chem_expected_trend` (taking the value's position relative to the dataset median into account), and the text does not say so. The SHAP direction is never "corrected" to match chemistry: faithfulness is to the model |
| `UNSUPPORTED_CONTEXT` (LLM) | a context sentence goes beyond the glossary entry it cites |

Any code triggers a revision, up to `max_revisions: 2`, and then the fallback.

**Faithfulness** (`eval/faithfulness.py`) counts an explanation as faithful when at least 2 of the top-3 SHAP features are
named, each with:
- a `feature_ids` tag;
- a glossary alias in the text;
- the correct tag direction;
- the correct text direction.

## Response policy

This table is the single source of truth. `src/perovx/tools/policy.py` and `tools/formula.py` implement it, and a test keeps the
codes in sync.

| Situation | Behaviour |
|---|---|
| Not parseable, or not a simple ABO3 oxide (doped or fractional, double perovskite, halide or other anion, wrong stoichiometry, more than 2 cations, unknown element) | **Refuse** with the coded reason; no number |
| An element outside the 73 elements of the training grid | **Refuse**: `ELEMENT_OUT_OF_DOMAIN`; no number |
| The question is not about ΔHf of an ABO3 oxide (band gap, synthesis route, ...) | **Out of scope**: a fixed message, no number |
| `knn_far` or `uncertainty_very_high` | Predict, with a warning. The explanation must restate it |
| No charge-balanced oxidation assignment | Predict, with a note (oxidation-state and radius features are undefined) |
| A Shannon radius was taken at a CN other than XII (A) or VI (B) | Predict, with a note (`radius_cn_fallback`). `strict_cn: true` in `configs/data.yaml` turns the fallback off |
| The composition has a DFT value | Show it beside the out-of-fold prediction: "DFT ΔHf (Emery & Wolverton 2017): X eV/atom", and the prediction marked "model prediction made without this compound in training (out-of-fold model)" |
| No DFT value for the composition or for one order | Say "no DFT value in the dataset"; do not guess why |
| The user asks about stability, Ehull or synthesisability | Give ΔHf with the note "ΔHf is not thermodynamic stability". **Never estimate Ehull** |
| Leave-out model (`variant="leaveout_<group>"`) and an element absent from its training data | Predict, with a strong out-of-domain warning (`element_not_in_training`) |

Refusal codes: `EMPTY_INPUT`, `UNPARSEABLE`, `UNKNOWN_ELEMENT`, `FRACTIONAL_OR_DOPED`, `HALIDE_OR_NON_OXIDE`, `DOUBLE_PEROVSKITE`,
`TOO_MANY_CATIONS`, `WRONG_STOICHIOMETRY`, `ELEMENT_OUT_OF_DOMAIN`, `SITE_SPEC_INVALID`, `SITE_SPEC_MISMATCH`.

## Out-of-fold routing (why a case study is not an in-sample fit)

The 73-element grid contains almost every valid ABO3 query, so a model trained on everything has already seen it. `ModelRouter`
sends a composition with a DFT label to the fold model that never trained on it (`prediction_kind = "out_of_fold"`,
`trained_on_this_composition = False`). A composition with no DFT label goes to `deployed`. Each bundle stores in
`metadata.json` the composition keys it was trained on. Tests check that:
- the routed bundle never contains the composition;
- the P2 MAE recomputed through the router equals the out-of-fold benchmark number (to 1e-6);
- all of explain50 is out-of-fold.

## Uncertainty

The reported uncertainty is the spread of K=10 ensemble members, shown only as a relative level: low, medium or high, set by
tertiles of out-of-fold std. It is **not** a confidence interval. The method is chosen by Spearman(std, |error|) on the P2
chosen order; the options were a seed ensemble, a composition-bootstrap ensemble and RF tree std. See
`reports/ml/benchmark.md`.

## Explanations and the glossary

SHAP is TreeSHAP of the ensemble mean (LightGBM `pred_contrib`), computed with the same bundle that made the prediction.

**Wording.** A feature "raises / lowers the predicted ΔHf" or "contributes to the model's prediction", never "causes" or
"governs". ΔHf is never used to infer stability.

**The glossary** (`xai/feature_glossary.yaml`) gives each of the 23 deployed features:
- a label, a definition, a unit and a source;
- English aliases, with a sign for exact-duplicate features (`mu`, `oxB`, `dchi_OA`, `dchi_OB`);
- `chem_expected_trend`, which the chemists fill in.

**Global trends.** Global SHAP is out-of-fold. `perovx xai report` lists every feature whose global trend differs from the
chemists' expected trend.

## Evaluation (Phase 7)

**Frozen sets** in `data/eval/` (sha256 manifest):
- `explain50` and `dev20`: fold-0, charge-balanced, A ≠ B, stratified by element group;
- `queries_nl`: 40 natural-language queries with gold intents;
- `invalid_ood`: 30 inputs to refuse, warn on, or answer with a caveat.

**Runs.** `perovx eval run` writes resumable JSONL rows to `reports/system/runs/<model>/`: 4 modes × 3 repeats × 50
explanations, plus 3 repeats of each query set. `--models all` runs every model of `benchmark_models` in one process (one
SQLite writer for the shared cache), interleaving their jobs so that each model gets a share of the workers. Every row records
its `model` and `judge_model`.

**Rescoring.** `perovx eval rescore` recomputes every score from the stored explanations with the current scoring code and
judge, without new agent calls. After a judge change, `--online` lets the new judge make its calls; the earlier judge's
sentence verdicts are kept once in `hallucination_prev`, which the report uses for the judge-agreement table.

**Report.** `perovx eval report` computes:
- faithfulness (mean ± std over repeats, bootstrap CI);
- fallback rate and the unsupported-sentence rate (deterministic codes plus an LLM judge for non-SHAP sentences);
- NUMBER_MISMATCH counts and latency;
- exact McNemar tests against `multi`;
- Critic code frequencies;
- intent accuracy and refusal behaviour.

It writes the deliverable model's report (`ablation.md`, `summary.json`), one report per model (`models/<model>.md`), and the
comparison (`models.md`, `models.csv`, `models.json`): faithfulness, fallback, how often the Critic flagged a first draft,
unsupported sentences, NUMBER_MISMATCH, format retries and latency for each model and mode; McNemar tests within each model
(multi vs no Critic, single and LLM-only, on faithful and on "no unsupported sentence"); and the agreement (Cohen's κ) between
the fixed judge and the model's own earlier verdicts.

**Human rating.** `perovx eval ratings-export` / `ratings-import` run the blinded two-rater round trip: Cohen's κ, adjudication
and consensus faithfulness.

**Phase 7 job.** It ran on an Alliance Vulcan CPU node (`scripts/alliance/eval_vulcan.sh`), next to the gateway.

## Artifacts

| Path | Contents |
|---|---|
| `data/processed/perovskites_v1.1.parquet` | labelled rows, curation flags, folds, all feature sets |
| `data/processed/pair_grid_v1.1.parquet` | structure-free features for all 5,329 ordered pairs |
| `data/eval/` | frozen evaluation sets and their manifest |
| `models/{deployed, fold0..fold4, leaveout_<group>}/` | ensemble, applicability domain, `metadata.json` (training keys, thresholds, git commit) |
| `src/perovx/xai/feature_glossary.yaml` | glossary, awaiting chemist approval |
| `src/perovx/agents/prompts/en/` | the prompts of every agent, the single-agent baseline, the LLM-only baseline and the evaluation judge |
| `reports/ml/`, `reports/xai/` | benchmark and SHAP reports |
| `reports/system/` | Phase 6a spike, Phase 7 runs (`runs/<model>/`), ablation tables, model comparison (`models.md`), ratings |
| `reports/case_studies/` | four case studies and the held-out-lanthanides demo |
| `.cache/llm_cache.sqlite`, `traces/` | LLM cache (offline replay) and call traces |
