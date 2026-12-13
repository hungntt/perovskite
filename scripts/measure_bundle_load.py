"""Measure load time and resident memory of model bundles in a fresh process (addendum 1, Phase 2c item 2).
Usage: .venv/bin/python scripts/measure_bundle_load.py [bundle ...]   Threshold: > 10 s -> switch to LightGBM native text format."""
import resource
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import psutil  # noqa: E402

from perovx.models.router import ModelRouter  # noqa: E402

names = sys.argv[1:] or ["fold0", "deployed"]
proc = psutil.Process()
router = ModelRouter(max_cached=10)
print(f"baseline RSS {proc.memory_info().rss / 1e6:.0f} MB")
for n in names:
    before = proc.memory_info().rss
    t = time.time()
    b = router.bundle(n)
    dt = time.time() - t
    print(f"{n:34s} load {dt:5.1f}s   +RSS {(proc.memory_info().rss - before) / 1e6:6.0f} MB   members {len(b.ensemble.models)}  "
          f"n_jobs {sorted({m.get_params()['n_jobs'] for m in b.ensemble.models})}")
print(f"total RSS {proc.memory_info().rss / 1e9:.2f} GB, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
