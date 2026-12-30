# PeroX: Evidence-Grounded Neuro-Symbolic Explanations of Perovskite Oxide Formation Enthalpy Predictions

Code, data and stored results for the paper. PeroX predicts the formation enthalpy (ΔHf) of ABO3 perovskite oxides from two
element symbols and explains each prediction with four LLM agents. Deterministic tools compute every number. Each
explanation is neuro-symbolic: every sentence carries a symbolic claim (feature, direction, evidence ID) that code can verify. A
Critic checks it with symbolic rules and an LLM review.

## Setup

Python 3.12.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
perox ml train        # builds the LightGBM ensembles in models/ (about 2 GB, not stored in this repository)
pytest                # tests that need the ensembles are skipped until they exist
```

The LLM steps need an OpenAI-compatible server that supports JSON-schema output, for example vLLM. Set `base_url` and the
models in `configs/llm.yaml`, and put the key in `.env` (see `.env.example`). `perox llm check` tests the connection.

```bash
perox predict SrTiO3                                        # prediction only, no LLM
perox ask "Explain the predicted formation enthalpy of SrTiO3."
```

## Reproducing the paper

| Result | Command | Stored output |
|---|---|---|
| Dataset and features | `perox data build` | `data/processed/` |
| Table I, prediction accuracy | `perox ml benchmark` | `reports/ml/` |
| SHAP attribution | `perox xai report` | `reports/xai/` |
| Table II and Fig. 3, explanation quality | `perox eval run --models all`, then `perox eval report` | `reports/system/runs/`, `models.md` |
| Critic corruption test (not in the paper) | `perox eval critic-stress` | `reports/system/critic_stress.md` |
| Table III, judges and panel; Fig. 4 | `perox eval jury`, then `perox eval jury-report` | `reports/system/jury/`, `jury.md` |
| Table III, Critic column | `python -m perox.eval.critic_seeded` (calls the LLM) | `reports/system/critic_seeded.json` |
| Judge selection on held-out halves | `python scripts/jury_split_half.py` | printed |
| Case studies, held-out lanthanides | `perox case-study` | `reports/case_studies/` |
| Tool-chain latency | `python scripts/measure_warm_latency.py` | printed |
| Rebuild on a second machine | `python scripts/compare_repro.py` | printed |

`perox eval report`, `critic-stress`, `jury-report` and `jury_split_half.py` rebuild their tables from the stored LLM outputs
without calling an LLM. `perox eval run` and `perox eval jury` skip items that are already stored. To generate new outputs, move
`reports/system/runs/` or `reports/system/jury/` away first. New LLM outputs can differ in wording from the stored ones.

**Names in the code.** `multi` is PeroX, `multi_nocritic` is PeroX without Critic, `single` is single-call and `llm_only` is
LLM-only. `explain50`, `queries_nl` and `invalid_ood` are the explanation, query and boundary sets.

## Layout

- `src/perox/`: `data`, `models`, `xai`, `tools`, `agents` (prompts included) and `eval`
- `configs/`: settings for data, models, agents and LLMs
- `data/`: the source file, the processed dataset with fixed folds, and the frozen evaluation sets. `DATA_CARD.md` describes them
- `reports/`: stored results

## Licence

The code is Apache-2.0 (`LICENSE`). The dataset derives from Emery and Wolverton, *Scientific Data* 4, 170153 (2017),
[doi:10.1038/sdata.2017.153](https://doi.org/10.1038/sdata.2017.153), CC BY 4.0.
