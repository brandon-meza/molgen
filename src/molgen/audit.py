"""Data audit for the MOSES splits and the SELFIES encoding. Writes results/audit.json; no numbers are typed."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import selfies as sf

from . import data as D


def run_audit(results_dir: pathlib.Path, vocab_path: pathlib.Path, sample: int = 50_000, seed: int = 0) -> dict:
    splits = {s: D.load_split(s) for s in D.SPLITS}
    rng = np.random.default_rng(seed)
    out = {"n": {k: len(v) for k, v in splits.items()},
           "unique_smiles": {k: len(set(v)) for k, v in splits.items()},
           "overlap_train_test": len(set(splits["train"]) & set(splits["test"])),
           "overlap_train_scaffolds": len(set(splits["train"]) & set(splits["test_scaffolds"])),
           "overlap_test_scaffolds": len(set(splits["test"]) & set(splits["test_scaffolds"])),
           "selfies_sample_size": sample, "seed": seed}

    # SELFIES encode/decode on a sample of the training set: does the molecule survive the round trip?
    idx = rng.choice(len(splits["train"]), sample, replace=False)
    smi = [splits["train"][i] for i in idx]
    sel = [D.to_selfies(s) for s in smi]
    ok = [(s, e) for s, e in zip(smi, sel) if e is not None]
    from rdkit import Chem
    canon = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s, _ in ok]
    back = [D.selfies_to_smiles(e) for _, e in ok]
    out["selfies_encode_failed"] = int(sum(e is None for e in sel))
    out["selfies_roundtrip_same_molecule"] = int(sum(a == b for a, b in zip(canon, back)))
    out["selfies_roundtrip_rate"] = out["selfies_roundtrip_same_molecule"] / len(ok)
    lens = np.array([len(list(sf.split_selfies(e))) for _, e in ok])
    out["selfies_tokens"] = {"min": int(lens.min()), "median": float(np.median(lens)), "mean": float(lens.mean()),
                             "p99": float(np.percentile(lens, 99)), "max": int(lens.max())}
    smi_len = np.array([len(s) for s in smi])
    out["smiles_chars"] = {"median": float(np.median(smi_len)), "max": int(smi_len.max())}

    # Vocabulary of the sample, saved apart from runs/vocab.txt: training builds its own vocabulary from the
    # full split, and the models must be decoded with that one. Unknown tokens would drop molecules at training
    # time, so the training script reports how many were dropped.
    v = D.Vocab.from_selfies([e for _, e in ok])
    v.save(vocab_path)
    out["vocab_size"] = len(v)
    out["vocab_path"] = str(vocab_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
