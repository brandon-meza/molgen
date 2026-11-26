"""MOSES metrics for saved samples, the property-conditioning check, and the copy/novelty analysis.

Uses the official `moses.metrics.get_all_metrics` (with the shims in compat.py), so the numbers are comparable
with the published MOSES table.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from . import compat  # noqa: F401  (must come before moses)
from . import data as D


def read_sample(root: pathlib.Path, name: str) -> list[str]:
    """Generated SMILES, keeping empty lines as '' (an invalid generation) so counts stay honest."""
    return (root / "results" / "samples" / f"{name}.txt").read_text().split("\n")[:-1]


def moses_metrics(smiles: list[str], workers: int = 8, device: str = "cuda") -> dict:
    """MOSES metrics. Invalid generations must stay in the list: validity is one of the metrics."""
    import moses
    m = moses.get_all_metrics([s for s in smiles], n_jobs=workers, device=device)
    return {k: float(v) for k, v in m.items()}


def copy_analysis(smiles: list[str], train: list[str], n_probe: int = 2000, n_reference: int = 200_000,
                  seed: int = 0) -> dict:
    """How much of the sample is copied: exact training molecules, and nearest-neighbour similarity."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    rng = np.random.default_rng(seed)
    valid = [s for s in smiles if s]
    train_set = set(train)
    exact = sum(s in train_set for s in valid)
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    probe = list(rng.choice(valid, min(n_probe, len(valid)), replace=False))
    tr_probe = list(rng.choice(train, min(n_reference, len(train)), replace=False))
    fp_t = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in tr_probe]
    sims = []
    for s in probe:
        m = Chem.MolFromSmiles(s)
        sims.append(max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), fp_t)))
    sims = np.array(sims)
    return {"n_valid": len(valid), "exact_training_copies": int(exact),
            "exact_training_copy_rate": exact / max(len(valid), 1),
            "exact_copies_checked_against": len(train),
            "nn_probe_molecules": len(probe), "nn_reference_training_molecules": len(tr_probe),
            "nn_similarity_median": float(np.median(sims)), "nn_similarity_above_0.9": float((sims > 0.9).mean()),
            "nn_similarity_p99": float(np.percentile(sims, 99))}


def logp_check(root: pathlib.Path, names: list[str], edges: list[float]) -> dict:
    """Did conditioning move the distribution? logP of every generated molecule is recomputed with RDKit."""
    from rdkit import Chem
    from rdkit.Chem import Crippen
    out = {"bin_edges": edges, "bins": {}}
    for name in names:
        smiles = [s for s in read_sample(root, name) if s]
        vals = np.array([Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in smiles])
        asked = name.split("_bin")[1].split("_")[0] if "_bin" in name else "unconditional"
        inside = (np.digitize(vals, edges) == int(asked)).mean() if asked != "unconditional" else float("nan")
        out["bins"][asked] = {"name": name, "n_valid": len(vals), "n_unique": len(set(smiles)),
                              "logp_median": float(np.median(vals)), "logp_p10": float(np.percentile(vals, 10)),
                              "logp_p90": float(np.percentile(vals, 90)), "share_in_requested_bin": float(inside)}
    return out


def run_metrics(root: pathlib.Path, names: list[str], workers: int = 8) -> dict:
    path = root / "results" / "metrics.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    train = D.load_split("train")
    for name in names:
        smiles = read_sample(root, name)
        print(f"metrics for {name} ({len(smiles)} generations) ...", flush=True)
        try:
            moses = moses_metrics(smiles, workers)
        except Exception as e:   # a control can be degenerate; record that instead of losing the whole run
            moses = {"error": repr(e)}
            print("  metrics failed:", e, flush=True)
        out[name] = {"moses": moses, "copies": copy_analysis(smiles, train)}
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out[name], indent=2), flush=True)
    return out
