"""Build and execute notebooks/demo.ipynb (Phase 8): dataset overview -> benchmark table -> a SHAP plot -> predict -> three
`ask` examples (valid, out-of-domain, invalid).

Usage: .venv/bin/python scripts/build_demo_notebook.py [--no-execute]
The ask cells call the LLM in configs/llm.yaml; queries already answered (case studies, held-out demo) replay from the cache.
"""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
cells = [
    new_markdown_cell(
        "# perovx demo\n\n"
        "Formation enthalpy (ΔHf) of ABO3 perovskite oxides: a LightGBM ensemble on structure-free features, explained by four "
        "LLM agents (Orchestrator, Predictor, Explainer, Critic). Every number below comes from deterministic tools; the LLM "
        "writes prose only, and the Critic checks it against the evidence."),
    new_markdown_cell("## 1. Dataset (Emery & Wolverton 2017, CC BY 4.0)"),
    new_code_cell(
        "import os, json\n"
        "os.chdir(os.environ.get('PEROVX_ROOT', '..'))\n"
        "import pandas as pd, matplotlib.pyplot as plt\n"
        "from perovx.data.build import load_dataset\n"
        "df = load_dataset()\n"
        "clean = df[~df.is_outlier]\n"
        "print(f\"{len(df)} labelled rows, {df.composition_key.nunique()} compositions, \"\n"
        "      f\"{len(set(df.A) | set(df.B))} elements, {int(df.is_outlier.sum())} flagged outliers\")\n"
        "print(f\"ΔHf range {df.dhf.min():.2f} to {df.dhf.max():.2f} eV/atom; \"\n"
        "      f\"charge-balanced (rule-based oxidation states): {(df.ox_rule_source != 'none').mean():.0%} of rows\")\n"
        "fig, ax = plt.subplots(figsize=(6, 3))\n"
        "ax.hist(clean.dhf, bins=60, color='#2a6fdb')\n"
        "ax.set_xlabel('DFT ΔHf (eV/atom)'); ax.set_ylabel('rows'); ax.set_title('Formation enthalpy, non-outlier rows')\n"
        "plt.show()"),
    new_markdown_cell("## 2. Benchmark (out-of-fold, five-fold grouped CV)\n\nP2, the lower of the two A/B orders, is the "
                      "headline protocol and is free of order leakage."),
    new_code_cell(
        "from IPython.display import Markdown, display\n"
        "display(Markdown(open('reports/paper/table_benchmark.md', encoding='utf-8').read()))"),
    new_markdown_cell("## 3. Global SHAP (out-of-fold): which features the model relies on"),
    new_code_cell(
        "from perovx.xai.glossary import load_glossary\n"
        "gl = load_glossary()\n"
        "imp = pd.read_csv('reports/xai/importance_oof.csv').head(10).iloc[::-1]\n"
        "fig, ax = plt.subplots(figsize=(7, 3.8))\n"
        "ax.barh([gl.label(f) for f in imp.feature_id], imp.mean_abs_shap, color='#2a6fdb')\n"
        "ax.set_xlabel('mean |SHAP| (eV/atom): contribution to the model\\'s prediction')\n"
        "ax.set_title('Top 10 features, out-of-fold SHAP')\n"
        "plt.show()"),
    new_markdown_cell("## 4. Deterministic prediction (no LLM)\n\nBoth A/B orders, the DFT value beside an out-of-fold "
                      "prediction (the fold model never saw SrTiO3), the uncertainty level and the top SHAP features."),
    new_code_cell(
        "from perovx.runtime import SystemContext\n"
        "from perovx.tools.render import render_prediction\n"
        "ctx = SystemContext()\n"
        "t = ctx.run_tools('SrTiO3', explain=True)\n"
        "print(render_prediction(t.parsed, t.prediction, t.dft, t.policy, t.validation, t.evidence))\n"
        "print(f\"\\ntool chain: {t.timings_s['total'] * 1000:.0f} ms (first call includes loading the model)\")"),
    new_markdown_cell("## 5. The multi-agent system\n\n`Agents.ask` is what `perovx ask` runs. Three queries: a valid one, one "
                      "out of the model's domain (the lanthanides held out of training), and an invalid one."),
    new_code_cell(
        "from perovx.agents.graph import Agents\n"
        "agents = Agents(ctx=ctx)\n"
        "resp, recs = agents.ask('Explain the predicted formation enthalpy of LaCoO3.')\n"
        "print(resp.text)\n"
        "print(f\"\\n[{len(recs)} LLM calls, model {resp.llm_model}, revisions {resp.items[0].revisions}]\")"),
    new_code_cell(
        "resp, recs = agents.ask('Explain the predicted formation enthalpy of DyCoO3.', variant='leaveout_lanthanides')\n"
        "print(resp.text)"),
    new_code_cell(
        "resp, recs = agents.ask('What is the formation enthalpy of CsPbI3?')\n"
        "print(resp.text)"),
]
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "demo.ipynb"
out.parent.mkdir(exist_ok=True)
if "--no-execute" not in sys.argv:
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
nbformat.write(nb, out)
print(f"wrote {out}")
