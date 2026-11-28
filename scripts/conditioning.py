"""Property-conditioning check: recompute logP of generated molecules with RDKit and compare with the request."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from molgen.metrics import logp_check  # noqa: E402

meta = json.loads((ROOT / "results" / "train_cond_seed0.json").read_text())
names = [f"cond_seed0_bin{b}_s0" for b in range(5)] + ["uncond_seed0_s0"]
out = logp_check(ROOT, names, meta["logp_bin_edges"])
(ROOT / "results" / "conditioning.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
