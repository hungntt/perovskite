"""Phase 4.1: refusals load nothing heavy; SystemContext runs the tool chain once per process."""
import subprocess
import sys
import time

import pytest

from perovx.config import project_root

needs_bundles = pytest.mark.skipif(not (project_root() / "models" / "fold4" / "metadata.json").exists(), reason="run `perovx ml train`")


@pytest.mark.parametrize("text", ["PoTiO3", "La0.5Sr0.5CoO3"])
def test_refusal_in_a_fresh_process_is_fast_and_imports_nothing_heavy(text):
    code = ("import sys, time; t=time.time(); from perovx.runtime import SystemContext; "
            f"o=SystemContext().run_tools({text!r}); assert o.refused; "
            "heavy=[m for m in ('lightgbm','shap','matminer','sklearn') if m in sys.modules]; "
            "print(round(time.time()-t,2), heavy)")
    t = time.time()
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=project_root()).stdout
    wall = time.time() - t
    secs, heavy = out.split(" ", 1)
    assert heavy.strip() == "[]", heavy
    assert wall < 3.0, f"refusal took {wall:.1f} s"


@needs_bundles
def test_system_context_runs_the_tool_chain_and_reuses_bundles():
    from perovx.runtime import SystemContext

    ctx = SystemContext()
    a = ctx.run_tools("SrTiO3")
    b = ctx.run_tools("Ti, Sr")
    assert not a.refused and a.prediction.dhf_pred == b.prediction.dhf_pred and a.evidence.shap_top[0].feature_id
    assert a.prediction.bundle in ctx.router._bundles and len(ctx.router._bundles) == 1
    assert b.timings_s["total"] < 5.0
    assert ctx.run_tools("CsPbI3").refused
