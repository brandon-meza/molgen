"""The two controls: unigram token sampling and the untrained network. Both must score badly."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from molgen import data as D  # noqa: E402
from molgen.model import Config, SelfiesTransformer, unigram_sample  # noqa: E402


def save(name: str, smiles: list[str | None], info: dict) -> None:
    out = ROOT / "results" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.txt", "w") as f:
        for s in smiles:
            f.write((s or "") + "\n")
    info |= {"name": name, "n_decoded_valid": sum(s is not None for s in smiles),
             "n_unique_valid": len({s for s in smiles if s})}
    (out / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


def main(n: int = 30_000, seed: int = 0) -> None:
    z = np.load(ROOT / "runs" / "train_cache.npz", allow_pickle=True)
    tok = dict(zip([str(t) for t in z["tok_tokens"]], [int(c) for c in z["tok_counts"]]))
    length = dict(zip([int(v) for v in z["len_values"]], [int(c) for c in z["len_counts"]]))
    sel = unigram_sample(n, tok, length, seed=seed)
    save(f"unigram_s{seed}", [D.selfies_to_smiles(s) for s in sel], {"control": "unigram", "seed": seed})

    vocab = D.Vocab.load(ROOT / "runs" / "vocab.txt")
    meta = json.loads((ROOT / "results" / "train_uncond_seed0.json").read_text())
    cfg = Config(**meta["config"])
    torch.manual_seed(seed)
    model = SelfiesTransformer(cfg).to("cuda").eval()         # initialised, never trained
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = model.sample(n, "cuda", vocab.stoi[D.BOS], vocab.stoi[D.EOS], generator=g)
    save(f"untrained_s{seed}", [D.selfies_to_smiles(vocab.decode(r)) for r in ids.numpy()],
         {"control": "untrained network", "seed": seed})


if __name__ == "__main__":
    main()
