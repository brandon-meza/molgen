"""Check that the metric code here reproduces known MOSES values before any of our own models are scored.

Two reference sets are scored as if they were generated molecules:
  train30k  a random 30,000-molecule sample of the MOSES training split -> compare with the published "Train" row
  test30k   a random 30,000-molecule sample of the MOSES test split     -> sanity checks (Novelty must be 1.0,
            SNN/Test must be 1.0 because every molecule is in the test set itself)

Published values are quoted from the MOSES repository README (benchmark table). Sample-size-robust metrics
(IntDiv, IntDiv2, Filters, SNN, Frag, Scaf) should agree closely; FCD is sensitive to sample size, so a
30,000-molecule sample is not expected to match a value computed on the whole split.

  python scripts/verify_metrics.py            # writes results/metric_verification.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from molgen import data as D  # noqa: E402
from molgen.metrics import moses_metrics  # noqa: E402

# MOSES README, "Train" row (benchmark table). Quoted, not recomputed.
PUBLISHED_TRAIN = {"valid": 1.0, "unique@1000": 1.0, "unique@10000": 1.0, "FCD/Test": 0.008, "FCD/TestSF": 0.4755,
                   "SNN/Test": 0.6419, "SNN/TestSF": 0.5859, "Frag/Test": 1.0, "Frag/TestSF": 0.9986,
                   "Scaf/Test": 0.9907, "Scaf/TestSF": 0.0, "IntDiv": 0.8567, "IntDiv2": 0.8508,
                   "Filters": 1.0, "Novelty": 1.0}
ROBUST = ["valid", "unique@1000", "unique@10000", "SNN/Test", "SNN/TestSF", "Frag/Test", "Frag/TestSF",
          "Scaf/Test", "IntDiv", "IntDiv2", "Filters"]
TOL = 0.01


def main(n: int = 30_000, seed: int = 0, workers: int = 8) -> None:
    rng = np.random.default_rng(seed)
    out = {"n": n, "seed": seed, "published_train_row": PUBLISHED_TRAIN, "tolerance_for_robust_metrics": TOL}
    for split in ("train", "test"):
        pool = D.load_split(split)
        sample = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
        out[f"{split}{n // 1000}k"] = moses_metrics(sample, workers=workers)
    got = out[f"train{n // 1000}k"]
    diffs = {k: {"computed": got[k], "published": PUBLISHED_TRAIN[k], "abs_diff": abs(got[k] - PUBLISHED_TRAIN[k])}
             for k in ROBUST if k in got}
    out["robust_metric_comparison"] = diffs
    out["robust_metrics_within_tolerance"] = sorted(k for k, v in diffs.items() if v["abs_diff"] <= TOL)
    out["robust_metrics_outside_tolerance"] = sorted(k for k, v in diffs.items() if v["abs_diff"] > TOL)
    out["notes"] = {
        "FCD": "FCD depends on sample size, so a 30k sample is not expected to match a whole-split value.",
        "Novelty": "A training sample cannot be novel against the training set, so the computed value is 0; "
                   "the published Train row states 1.0. The test sample below is the clean check: it shares no "
                   "molecule with the training split, and its Novelty must be 1.0.",
        "Scaf/TestSF": "The published Train row reports 0.0; scaffold overlap with the scaffold split is the "
                       "quantity this split was built to make zero.",
        "Scaf/Test": "Expected to fall short of the published value: the set of Bemis-Murcko scaffolds a sample "
                     "covers grows with sample size, so a 30k sample of the training split cannot match a value "
                     "computed over the whole 1.58M-molecule split.",
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metric_verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("robust_metrics_within_tolerance", "robust_metrics_outside_tolerance")},
                     indent=2))


if __name__ == "__main__":
    main()
