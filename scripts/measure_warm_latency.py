"""Warm-path latency of the deterministic tool chain (addendum 2 Phase 4.1; addendum 4: '< 1 s per A-B combination').

Usage: .venv/bin/python scripts/measure_warm_latency.py [n]   Loads every bundle once, then times parse + validate + predict
(both orders) + DFT lookup + policy + SHAP top-5 for n labelled compositions spread over all folds, and prints median / p90 / max.
"""
import platform
import statistics
import sys
import time

from perovx.data.build import load_dataset
from perovx.runtime import SystemContext

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ctx = SystemContext(max_cached=12)
t = time.perf_counter()
ctx.warm(bundles=["deployed", "fold0", "fold1", "fold2", "fold3", "fold4"])
print(f"warm-up (6 bundles): {time.perf_counter() - t:.1f} s")
keys = load_dataset().query("in_primary").composition_key.drop_duplicates().sample(n, random_state=0).tolist()
times = []
for k in keys:
    a, b = k.split("|")
    out = ctx.run_tools(f"{a}{b}O3" if a != b else f"{a}2O3")
    times.append(out.timings_s["total"])
times.sort()
print(f"{platform.machine()} {platform.processor() or ''} | n={n} | median {statistics.median(times)*1000:.0f} ms | "
      f"p90 {times[int(0.9*len(times))]*1000:.0f} ms | max {times[-1]*1000:.0f} ms | share < 1 s: {sum(x < 1 for x in times)/len(times):.1%}")
