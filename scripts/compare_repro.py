"""Cross-machine reproduction check of the trained bundles.

predict <out.csv>        predictions (both A/B orders) of 300 fixed compositions with the models under PEROVX_ROOT: routed
                         out-of-fold (covers fold0..fold4), deployed, and every leaveout_<group>
compare <a.csv> <b.csv>  max / median absolute difference per model -> stdout and repro.md next to <a.csv>
"""
import platform
import sys
from pathlib import Path

import pandas as pd

VARIANTS = ["routed_oof", "deployed", "leaveout_lanthanides", "leaveout_actinides", "leaveout_tm3d", "leaveout_alkali_alkaline_earth",
            "leaveout_noble_4d5d"]


def predict(out: str) -> None:
    from perovx.data.build import load_dataset
    from perovx.runtime import SystemContext

    keys = load_dataset().composition_key.drop_duplicates().sample(300, random_state=0).tolist()
    ctx = SystemContext(max_cached=6)
    rows = []
    for v in VARIANTS:
        for k in keys:
            a, b = k.split("|")
            t = ctx.run_tools(f"{a}{b}O3" if a != b else f"{a}2O3", variant=None if v == "routed_oof" else v, explain=False)
            if t.refused:
                continue
            for o in t.prediction.orders:
                rows.append({"model": v, "bundle": t.prediction.bundle, "key": k, "A": o.A, "B": o.B, "mean": o.mean, "std": o.std})
    pd.DataFrame(rows).assign(machine=platform.machine()).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} predictions)")


def compare(a: str, b: str) -> str:
    x, y = pd.read_csv(a), pd.read_csv(b)
    m = x.merge(y, on=["model", "bundle", "key", "A", "B"], suffixes=("_a", "_b"))
    m["d_mean"] = (m.mean_a - m.mean_b).abs()
    m["d_std"] = (m.std_a - m.std_b).abs()
    t = m.groupby("model").agg(n=("key", "size"), max_d=("d_mean", "max"), med_d=("d_mean", "median"), max_s=("d_std", "max"))
    t = t.reindex([v for v in VARIANTS if v in t.index])
    L = ["# Cross-machine reproduction of the trained bundles\n",
         f"Models trained independently on two machines from the same code and frozen dataset: `{Path(a).name}` "
         f"({x.machine.iloc[0]}) vs `{Path(b).name}` ({y.machine.iloc[0]}). {len(m)} predictions of 300 compositions, both A/B "
         "orders.\n",
         "| model | predictions | max abs. diff of ΔHf (eV/atom) | median abs. diff | max abs. diff of ensemble std |", "|---|---|---|---|---|"]
    L += [f"| {r.Index} | {int(r.n)} | {r.max_d:.2e} | {r.med_d:.2e} | {r.max_s:.2e} |" for r in t.itertuples()]
    text = "\n".join(L) + "\n"
    (Path(a).parent / "repro.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2])
    else:
        print(compare(sys.argv[2], sys.argv[3]))
