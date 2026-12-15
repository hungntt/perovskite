# perovx: an explainable multi-agent system for the formation enthalpy (ΔHf) of ABO3 perovskite oxides

This is the code for the QNU 2027 proposal (V9). A LightGBM ensemble on structure-free features predicts ΔHf from the two
element symbols, and four LLM agents explain each prediction in plain English. The agents are an Orchestrator, a Predictor,
an Explainer and a Critic.

**Every number comes from deterministic tools.** The LLM chooses tools and writes prose. The Critic checks that prose
against the SHAP values, the glossary, the descriptors and the DFT reference.

**Status: all phases of the plan are built.**
- Data v1.1, the ML benchmark, out-of-fold routing, XAI and the tools.
- The agents.
- The Phase 6a spike and the Phase 7 evaluation.
- Case studies and the held-out-element demo.
- The release and the paper artifacts.

`ARCHITECTURE.md` describes the design, the response policy and the Critic codes.

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                    # tests that need models, reports or the LLM cache skip until those exist
```

Versions are pinned in `pyproject.toml`: numpy 2.5.4, pandas 2.3.3, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1,
shap 0.54.1, pymatgen 2026.10.24, matminer 0.10.1 and langgraph 1.2.19, among others. Licence: Apache-2.0 for the code
(`LICENSE`) and CC BY 4.0 for the dataset (Emery & Wolverton 2017).

### The LLM

The system uses **Qwen4-35B-A3B** (open weights; a mixture of experts with 35B parameters, about 3B active) on the Alliance
Aleph Inference Gateway (`https://inference.vulcan.alliancecan.ca/v1`, vLLM on L40S). It is set in `configs/llm.yaml`. To
connect:
1. Log into Vulcan once. The gateway writes a per-user key to `~/.aleph_tyk.env` (`TYK_KEY`).
2. Put that key in a git-ignored `.env` as `ALEPH_API_KEY=...`; `.env.example` lists the variable name.
3. Run `perovx llm check`. It tests the connection and prints where the key came from, never the key itself.

Any OpenAI-compatible server that supports `response_format: json_schema` works, for example a local vLLM: change
`base_url`, `model` and `api_key_env`.

Two more settings in `configs/llm.yaml` serve the evaluation only:
- `judge`: `gpt-oss-120b` decides whether a non-SHAP sentence is supported by the evidence. It is the same for every model
  compared, and none of them judges its own explanations.
- `benchmark_models`: the three open-weight models compared in Phase 7, each with the lowest reasoning setting it allows.
  - `qwen4-35b-a3b`: no thinking;
  - `gpt-oss-20b` (21B MoE, about 3.6B active): `low`, because gpt-oss always reasons;
  - `gemma-4-26b-a4b` (MoE, about 3.8B active): no thinking.
- `jury`: a panel of LLM judges that fills in the human rating form (`perovx eval jury`). Each judge has a model family, and a
  model's explanations are scored only by the judges from the other families. The Aleph catalog has few strong chat models
  outside the Qwen, gpt-oss and Gemma families, so the panel is `gpt-oss-120b`, `qwen35-122b`, `gemma-4-31b` and
  `openbiollm-70b` (a Llama-3-70B fine-tune). Every model compared then gets three out-of-family judges.

Every LLM response is cached in `.cache/llm_cache.sqlite`, so `--offline` reproduces the reported results without the
server.

## Commands, in order

| Command | What it does | Output |
|---|---|---|
| `perovx data download` | Fetch Emery & Wolverton 2017 (figshare 5334142, CC BY 4.0) and verify md5 and sha256. Idempotent | `data/raw/` |
| `perovx data build` | Curate the data, build structure-free (`_sf`) features, assign folds, freeze v1.1. Rebuilds are byte-identical | `data/processed/`, `data/DATA_CARD.md` |
| `perovx ml benchmark [--tune]` | Protocols P1–P6, paired statistics, uncertainty method, applicability domain, figures | `reports/ml/` |
| `perovx ml train` | Export every bundle: `fold0..fold4` (each without its fold), `deployed`, `leaveout_<group>` | `models/*/` |
| `perovx xai report` | Out-of-fold SHAP, grouped SHAP, permutation importance, partial dependence, trend tables (model vs the chemists' expected trend) | `reports/xai/` |
| `perovx predict "SrTiO3"` | Deterministic prediction, no LLM. Accepts `"Sr, Ti"` and `"A=Sr B=Ti"`; options `--question`, `--variant leaveout_lanthanides`, `--json` | stdout |
| `perovx llm check [--models all]` | One small request per model (`all` adds the judge) | stdout |
| `perovx ask "Why is ΔHf of LaCoO3 so negative?"` | The multi-agent system; `--mode multi\|multi_nocritic\|single\|llm_only`, `--variant`, `--json` | stdout |
| `perovx eval make-sets` | Freeze `explain50`, `dev20`, `queries_nl`, `invalid_ood` (sha256 manifest) | `data/eval/` |
| `perovx eval spike` | Phase 6a: Explainer and Explainer+Critic on dev20 at two reasoning efforts | `reports/system/spike_6a.md` |
| `perovx eval run [--models all]` | Phase 7 runs: 4 modes × 3 repeats × explain50, plus queries_nl and invalid_ood × 3, for each model. Resumable; `--offline` uses the cache only | `reports/system/runs/<model>/` |
| `perovx eval rescore [--online]` | Recompute every score from the stored explanations with the current scoring code and judge; `--online` after a judge change | the run rows |
| `perovx eval report` | Ablation tables, McNemar tests, Critic codes, intent accuracy and refusal behaviour per model; the model comparison and judge agreement | `reports/system/ablation.md`, `summary.json`, `models.md`, `models/<model>.md` |
| `perovx eval ratings-export` / `ratings-import` | Blinded two-rater sheets (150 items, with the evidence each explanation may use), then κ, adjudication, consensus faithfulness and agreement with the judge panel | `ratings/`, `reports/system/ratings.md` |
| `perovx eval jury [--models all]` | The LLM judge panel on the rating items of every model, a repeat for self-consistency, seeded errors and a persona ablation. Resumable; `--offline` uses the cache only | `reports/system/jury/`, `jury.md`, `ratings/jury_panel.csv` |
| `perovx xai chem-trends` / `chem-adopt` | The draft expected chemical trends with references, and a review sheet for the chemists; `chem-adopt` copies the confirmed trends into the glossary | `reports/xai/chem_trends_draft.md`, `ratings/chem_trends_review.xlsx` |
| `perovx eval all` | Regenerate every Phase 7 table from the cache | as above |
| `perovx case-study` | SrTiO3, BaTiO3, LaMnO3, LaCoO3 through the full system, plus the held-out-lanthanides demo | `reports/case_studies/` |
| `perovx paper` | Every article table (Markdown and LaTeX) and figure (PDF) | `reports/paper/` |
| `perovx release` | Dataset CSV with `radius_cn_fallback`, data card, licences, sdist, `USAGE.md`, the LLM cache | `release/perovx-<version>/` |

Each labelled composition is predicted by the fold model that never saw it (`out_of_fold`); the 7 compositions with no DFT
value use `deployed`. `notebooks/demo.ipynb` is built by `scripts/build_demo_notebook.py`. It walks from the dataset to the
benchmark table, a SHAP plot, a prediction and three `ask` examples.

**Speed** (V9: under one second per A–B combination). The warm deterministic chain runs parse, validation, prediction of
both orders, DFT lookup, policy and top-5 SHAP. Over 200 compositions it takes a median of **292 ms** (p90 317 ms, max
501 ms), so 100% are under 1 s. The machine is an NVIDIA GB10 with 20 Arm cores (10 Cortex-X925 + 10 Cortex-A725) and
128 GB, CPU only (`scripts/measure_warm_latency.py`). An explanation adds the LLM calls, a median of about 6 s on the shared
gateway.

## Running on the Alliance clusters

`scripts/alliance/setup_venv.sh` builds the venv on Vulcan with the exact pinned PyPI wheels. The Alliance Python refuses
manylinux wheels and its wheelhouse has other versions, so the script shadows `_manylinux.py` for that one install.

Two Slurm jobs use account `aip-hcao3` on CPU nodes:
- `scripts/alliance/eval_vulcan.sh` runs the Phase 7 evaluation of every model next to the gateway (`MODELS=...` for a
  subset). It checks each model, then runs, rescores with the judge, and reports. The key is read on the node from
  `~/.aleph_tyk.env`. Submit it from a login shell (`ssh vulcan 'bash -lc "sbatch ..."'`) so that `module` is defined.
- `scripts/alliance/repro_vulcan.sh` is a clean-room rebuild of the dataset and every model on x86. It compares predictions
  with the models built here (`scripts/compare_repro.py`) and writes `reports/system/repro/repro.md`.

Vulcan compute nodes can reach PyPI and the gateway but not figshare, so the raw file is verified there rather than
downloaded.

## Results

All numbers below are regenerated by the commands above; the LLM calls replay from the cache.

**ML (reports/ml/benchmark.md).**
- The deployed K=10 LightGBM ensemble on `site_compact_sf` (23 structure-free features) reaches P2 MAE **0.105 eV/atom**,
  R² 0.968 (the single model reaches 0.100).
- It beats composition-only features by 16.6% (paired CI −0.024 to −0.016 eV/atom).
- Element-group leave-out (P5) raises the MAE to 0.25–0.66 eV/atom.

**Phase 6a spike (dev20, reports/system/spike_6a.md).**
- Explainer + Critic with `qwen4-35b-a3b`: 100% valid JSON, 100% faithful, 0 NUMBER_MISMATCH.
- 5.6 s median per explanation at `reasoning_effort: none`. `low` gave the same quality and took 8.9 s.

**Phase 7 (reports/system/ablation.md, models.md).**
- **Runs.** Each model has 810 runs on an Alliance Vulcan CPU node next to the gateway:
  - Qwen4: job 2981712;
  - gpt-oss-20b and Gemma 4: job 2983063, 1,620 runs in 29 min with 0 errors;
  - the 26 runs redone after the Critic fix below: job 2983409.
- **Scoring.** The main table covers explain50: 50 frozen fold-0 compositions, all out-of-fold, × 3 repeats. Unsupported
  sentences are judged by `gpt-oss-120b` for every model.

| mode, with `qwen4-35b-a3b` | faithful | explanations with ≥1 unsupported sentence | NUMBER_MISMATCH sentences | latency median / p90 |
|---|---|---|---|---|
| `multi` (Orchestrator, Predictor, Explainer, Critic) | **100%** | **0%** | **0** | 9.3 / 25.7 s |
| `multi_nocritic` | 100% | 0% | 0 | 9.2 / 25.7 s |
| `single` (one generic LLM call over the same tools) | 100% | 92% | 84 | 12.9 / 14.7 s |
| `llm_only` (no tools) | 0% | 100% | 561 | 13.7 / 17.0 s |

**Model comparison.** The same evaluation was run with three open-weight models. The tools, prompts, Critic and scoring are
identical; only the LLM changes. Rates are over 150 explanations per cell.

| model | multi: faithful / with unsupported / NUMBER_MISMATCH | single: faithful / with unsupported | llm_only: ΔHf MAE vs DFT | intent after validation | multi latency median |
|---|---|---|---|---|---|
| `qwen4-35b-a3b` | 100% / 0% / 0 | 100% / 92% | 0.933 eV/atom | 97.5% | 9.3 s |
| `gpt-oss-20b` | 100% / 0% / 0 | 97% / 37% | 1.335 eV/atom | 95.8% | 7.0 s |
| `gemma-4-26b-a4b` | 100% / 0% / 0 | 98% / 0% | 0.763 eV/atom | 97.5% | 29.6 s |

- **The system's guarantees hold for every model.** All three reach 100% faithful, no unsupported sentence and no number
  outside the evidence in mode `multi`. All three handle invalid_ood 100% correctly. The ΔHf MAE is 0.097 eV/atom for all of
  them, because the numbers come from the tools.
- **A single LLM call over the same tools: how well it stays within the evidence depends on the model.**
  - All three name the top features well (97–100% faithful). gpt-oss-20b keeps to the evidence more than Qwen4: 37% of
    its explanations have an unsupported sentence.
  - **Faithfulness score revised (2026-12-15).** gpt-oss-20b was first scored 43% faithful (McNemar p = 4.7e-10 against
    `multi`), because the score only recognised a feature by its glossary alias. gpt-oss-20b names features through the
    element instead: "the high electronegativity of Au", "Ni's 8 d-valence electrons", "Bi has a high electronegativity".
    The LLM judge panel rated all 50 of repeat 0 faithful, which exposed the gap. The score now also reads a site-free
    property phrase bound to the site's element or a site word (`property_en` in the glossary, `Glossary.find_bound`). The
    element decides the site, so a sentence that names the other site's element still fails. Hyphens and spaces now match
    alike ("d-valence" = "d valence").
  - Rescored from the stored explanations: gpt-oss-20b single 43% → 97%, Qwen4 single 98% → 100%; no explanation lost credit,
    and the Critic still passes all 900 recorded `multi` and `multi_nocritic` explanations. The 4 gpt-oss-20b explanations
    still unfaithful state a signed contribution ("adds +0.288 eV/atom") without a direction word.
  - Qwen4 adds inferences that the evidence does not state: 92% of its explanations have an unsupported sentence.
  - Gemma 4 stays within the evidence: 98% faithful, 0% unsupported.
- **The LLM alone** is off by 0.76–1.34 eV/atom with every model. Exact McNemar, multi vs llm_only, p = 1.8e-15 for each.
- **Intent.** Code validation of the Orchestrator's intent lifts accuracy from 86.7–95.8% (raw LLM) to 95.8–97.5%.
- **The Critic.** It flagged no first draft with any model, so `multi` equals `multi_nocritic`. A controlled corruption test
  (`perovx eval critic-stress`, reports/system/critic_stress.md) shows it works as a safety net:
  - it detects 100% of flipped directions (text or tag), changed numbers, causal wording, stability claims, fake evidence
    ids, foreign features and dropped top features;
  - it gives 0% false positives.
- **A Critic false positive.** The comparison first showed the Critic revising 15% of Gemma's first drafts. Every flag was a
  false positive: a sentence about a descriptor in the pack (`oxB_sf`, `mu_sf`) tagged by its own name was reported as
  FEATURE_NOT_IN_EVIDENCE. The check now accepts descriptor names, and a regression test covers it. The 26 affected runs
  were redone and every row was rescored.
- **Judge agreement.** On Qwen4's explanations, `gpt-oss-120b` agrees with Qwen4 judging itself on 85% of the single-mode
  sentences (κ 0.55) and 92% of the llm_only sentences (κ 0.40). It is the stricter judge: in single mode it finds 27% of
  sentences unsupported, against 14%.
- **Refusal behaviour.** invalid_ood is 100% correct for refuse, warn and answer-with-caveat over 3 repeats with every model.
  With every model, each explanation of a warned composition restates the warning.

**Case studies (reports/case_studies/).**
- SrTiO3, BaTiO3, LaMnO3 and LaCoO3 have out-of-fold errors of 0.004–0.039 eV/atom against DFT, and all four explanations
  are faithful.
- The held-out-lanthanides demo uses the ensemble trained without any lanthanide on 10 literature compounds. An
  out-of-domain warning fired on 10 of 10, and the MAE was 0.305 eV/atom versus 0.078 out-of-fold.

**Reproducibility (reports/system/repro/repro.md).**
- Every bundle, retrained from scratch on Vulcan (x86_64), gives bit-identical predictions to the models built here
  (aarch64): 4,144 of 4,144 predictions, max difference 0.
- The dataset rebuild is identical in every deployed feature.

**LLM judge panel (reports/system/jury.md).**
- **Setup.**
  - Four judges from four model families on the Aleph gateway: `gpt-oss-120b`, `qwen35-122b`, `gemma-4-31b` and
    `openbiollm-70b` (a Llama-3-70B fine-tune).
  - Each explanation is judged only by judges from the other families.
  - A judge sees what a human rater sees: the evidence with the feature glossary, the top-3 SHAP features and the numbered
    sentences. It uses the human rubric plus one chemistry-error item.
  - 4,750 ratings took 80 minutes with 0 errors.
- **Which judges vote.**
  - Nine kinds of error were inserted, one at a time, into the 50 clean Qwen4 `multi` explanations.
  - A judge votes only if it passes thresholds set before any result was seen: mean detection ≥ 80%, the correct-chemistry
    control called an error ≤ 20%, and clean explanations flagged ≤ 20%.
  - Results (detection / control false alarm / clean flagged): `gpt-oss-120b` 97% / 2% / 0%, `qwen35-122b` 89% / 16% / 0%,
    `gemma-4-31b` 98% / 0% / 0%. `openbiollm-70b` reaches 47% mean detection and does not vote.
  - The three that vote catch 98–100% of these errors:
    - a flipped direction;
    - a dropped top feature;
    - swapped A/B sites;
    - a wrong number;
    - a causal, mechanism or stability claim.
  - A false chemistry statement is the hard case: 78% (`gpt-oss-120b`), 80% (`gemma-4-31b`) and 16% (`qwen35-122b`).

| generator | multi: faithful / with unsupported | single: faithful, panel / automatic | single: with unsupported, panel / automatic | single: with chemistry error |
|---|---|---|---|---|
| `qwen4-35b-a3b` | 100% / 0% | 100% / 100% | 88% / 90% | 6% |
| `gpt-oss-20b` | 100% / 2% | 100% / 98% | 30% / 44% | 2% |
| `gemma-4-26b-a4b` | 100% / 2% | 100% / 100% | 8% / 0% | 0% |

- **The panel confirms the automatic results for `multi`.** One explanation in 50 is flagged for gpt-oss-20b and for
  Gemma, and no chemistry error is found.
- **On Qwen4 `single` the panel and the automatic score agree** (κ 0.86 on "with unsupported").
- **On faithfulness the panel found a flaw in the automatic score.** It rated gpt-oss-20b `single` 100% faithful against 36%
  automatic; the score missed features named through their element. After the fix (see above) the two agree: 100% against 98%.
- **Reliability.**
  - Rerunning at temperature 0.7 gives κ 0.85 (`gpt-oss-120b`) and 0.87 (`gemma-4-31b`) on "with unsupported".
  - The voting judges agree pairwise with κ 0.79 on Qwen4's items and 0.61 on gpt-oss-20b's.
  - On Gemma's items κ is 0.28 with 97% raw agreement, because almost nothing is flagged.
- **Self-preference.**
  - `qwen35-122b` flags 12% of Qwen4's explanations against its peers' 29% (McNemar p = 3e-8). It stays 9 points more
    lenient after its general leniency on other families is removed (difference in differences).
  - `gpt-oss-120b` (+1 point) and `gemma-4-31b` (0) show no such effect. This is why no judge scores its own family.
- **The chemist persona has no measurable effect.** `gpt-oss-120b` with and without the persona sentence: 7 errors are
  caught only with it and 9 only without (exact McNemar p = 0.80, n = 400).
- **First run revised.** The first run (`reports/system/jury_v1/`) exposed two gaps in what the judges were shown:
  - the evidence had no feature glossary with the model's global trends, so the judges flagged correct global-trend
    sentences;
  - the rubric did not say that a caveat agreeing with the evidence is supported, so `gpt-oss-120b` flagged correct
    caveats.

  Both were fixed, also in the human sheets, and every rating was redone.
- **Limits.**
  - The voting judges are chosen on the same seeded set that reports their detection rates.
  - With two voting judges, an explanation is flagged when either one flags it.
  - The panel does not replace the chemists: a small human-rated set is still needed to show that it agrees with them.

**Expected chemical trends, AI draft (reports/xai/chem_trends_draft.md).**
- **What it is.** A proposed `chem_expected_trend` for each of the 23 deployed features, with its basis and references
  (Pauling 1932, Ellingham 1944, Goldschmidt 1926, Shannon 1976, Takayama-Muromachi & Navrotsky 1988, Bartel 2019).
- **Coverage.** 13 features get a direction, and all 13 agree with the model's global SHAP trend. With them, 4 of the 50
  explain50 compositions would get a chemistry-conflict note.
- **Not used yet.**
  - The author of the draft had seen the model's trends, so the agreement is not independent evidence.
  - A chemist confirms or corrects each row in `ratings/chem_trends_review.xlsx`. Then `perovx xai chem-adopt` writes the
    confirmed rows into the glossary.

**Human rating** is pending.
- The 150 blinded items are in `ratings/rater_{1,2}.xlsx`. They were regenerated with the same evidence and glossary that
  the judges see.
- `perovx eval ratings-import` also reports the panel's agreement with the raters.

## Where the numbers live

- `reports/ml/benchmark.md`: the ML benchmark and the proposal target check. P2, the leak-free minimum over both A/B orders,
  is the headline.
- `reports/xai/xai_summary.md`: SHAP findings and the model-vs-chemistry trend table.
- `reports/system/spike_6a.md`: the Phase 6a spike.
- `reports/system/ablation.md`: the Phase 7 ablation (deliverable model).
- `reports/system/models.md`: the three-model comparison and the judge agreement; `reports/system/models/<model>.md` for
  the full report of each model.
- `reports/case_studies/`: case studies and the held-out-lanthanides demo.
- `reports/system/jury.md`: the LLM judge panel (verdicts, judge qualification on seeded errors, self-preference, persona
  ablation); `reports/system/jury_v1/` keeps the first run.
- `reports/xai/chem_trends_draft.md`: the AI-drafted expected chemical trends, awaiting a chemist.
- `reports/paper/`: the article tables and figures.
- `data/DATA_CARD.md`: what the dataset contains, the A/B duplicates, the CN fallback shares, and the forbidden features.

## Ground rules

- **Every deployed input is computable from the two element symbols.** Emery's radii and valences only appear in diagnostic
  feature sets.
- **Only element-identity-derived quantities are features.** DFT outputs and metadata (stability, magnetic moment, volume,
  band gap, lattice parameters, `In literature`, ...) are forbidden, and a test enforces it.
- **SHAP wording:** a feature "raises / lowers the predicted ΔHf" or "contributes to the model's prediction", never causal
  wording. ΔHf is never used to infer stability or Ehull.
- **No LLM number reaches the user.** The prediction block is rendered by code, and the Critic flags any number that is not
  in the evidence (`NUMBER_MISMATCH`).
- **Machine settings:** XGBoost runs on CPU (`tree_method="hist"`), and LightGBM runs single-threaded per fit
  (`lightgbm_n_jobs: 1`).

## Open items for the team (not code)

1. **Approval.** The chemists need to approve:
   - the deployed feature list (`site_compact_sf`, 23 features);
   - the glossary labels and aliases;
   - `chem_expected_trend` for each feature. An AI draft with references is in `reports/xai/chem_trends_draft.md`; confirm or
     correct it in `ratings/chem_trends_review.xlsx`, then run `perovx xai chem-adopt`. Until then the glossary field is
     empty and `CHEM_CONFLICT_UNFLAGGED` cannot fire;
   - the factor groups in `configs/xai.yaml`;
   - the Critic lexicons in `configs/agents.yaml`.
2. **Two raters** for the 150-item sheets in `ratings/rater_{1,2}.xlsx`: one team member and one chemistry lecturer outside
   the team. Then run `perovx eval ratings-import`, which also compares the raters with the LLM judge panel. The sheets
   were regenerated on 2026-12-15 with the evidence and glossary; older copies should not be filled.
3. **The LLM in the proposal text.** V9 says an open-source LLM of about 7–8B parameters. The system runs Qwen4-35B-A3B
   (open weights, 35B in total, about 3B active per token). It is compared with gpt-oss-20b (about 3.6B active) and Gemma 4
   26B-A4B (about 3.8B active). The wording should name these models.
4. **The Shannon radius wording.** V9 says CN XII for A and CN VI for B. 85.8% of grid pairs with an A-site radius use
   another CN because Shannon has no XII value, so add "or the nearest available coordination number". `strict_cn: true` is
   the alternative.
