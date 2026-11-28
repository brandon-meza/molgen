"""Sample molecules from a checkpoint and save them as SMILES, with the decoding statistics."""
from __future__ import annotations

import json
import pathlib
import time

import torch

from . import data as D
from .model import Config, SelfiesTransformer


def load_model(root: pathlib.Path, tag: str, device: str = "cuda"):
    ck = torch.load(root / "runs" / f"{tag}.pt", map_location=device, weights_only=False)
    cfg = Config(**ck["config"])
    model = SelfiesTransformer(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg, ck["meta"]


def sample_to_file(root: pathlib.Path, tag: str, n: int = 30_000, cond_bin: int | None = None, seed: int = 0,
                   device: str = "cuda") -> dict:
    model, cfg, meta = load_model(root, tag, device)
    vocab = D.Vocab.load(root / "runs" / "vocab.txt")
    st = vocab.stoi
    if len(vocab) != cfg.vocab_size:
        raise ValueError(f"runs/vocab.txt has {len(vocab)} tokens but {tag} was trained with {cfg.vocab_size}")
    if (cond_bin is None) != (cfg.n_cond == 0):
        raise ValueError(f"model {tag} has n_cond={cfg.n_cond}; cond_bin={cond_bin}")
    if cond_bin is not None and not 0 <= cond_bin < cfg.n_cond:
        raise ValueError(f"cond_bin must be in 0..{cfg.n_cond - 1}, got {cond_bin}")
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    ids = model.sample(n, device, st[D.BOS], st[D.EOS], temperature=1.0,
                       cond_id=None if cond_bin is None else cfg.vocab_size + cond_bin, generator=gen)
    sel = [vocab.decode(row) for row in ids.numpy()]
    smiles = [D.selfies_to_smiles(s) for s in sel]
    name = f"{tag}" + (f"_bin{cond_bin}" if cond_bin is not None else "") + f"_s{seed}"
    out_dir = root / "results" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.txt", "w") as f:
        for s in smiles:
            f.write((s or "") + "\n")
    info = {"name": name, "tag": tag, "n_requested": n, "cond_bin": cond_bin, "sample_seed": seed,
            "n_decoded_valid": sum(s is not None for s in smiles),
            "n_empty_selfies": sum(len(s) == 0 for s in sel),
            "n_unique_valid": len({s for s in smiles if s}), "sample_seconds": round(time.time() - t0, 1)}
    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return info
