"""Encode the training split once (cached), then train the SELFIES transformer.

  python -m molgen.cli train --seed 0
  python -m molgen.cli train --seed 0 --conditional
"""
from __future__ import annotations

import json
import math
import pathlib
import time
from collections import Counter

import numpy as np
import selfies as sf
import torch

from . import data as D
from .model import Config, SelfiesTransformer

MAX_LEN = 56          # from results/audit.json: longest training molecule is far below this
VAL_FRACTION = 0.01
N_BINS = 5            # logP quintiles for the conditional model


def _encode_worker(args):
    smiles, = args
    return D.to_selfies(smiles)


def build_cache(cache: pathlib.Path, vocab_path: pathlib.Path, workers: int = 10) -> dict:
    """SELFIES-encode the whole training split once and save ids + logP. Re-used by every seed."""
    import multiprocessing as mp
    from rdkit import Chem
    from rdkit.Chem import Crippen
    smiles = D.load_split("train")
    t0 = time.time()
    with mp.Pool(workers) as p:
        sel = p.map(D.to_selfies, smiles, chunksize=2000)
        logp = p.map(_logp, smiles, chunksize=2000)
    keep = [(s, e, lp) for s, e, lp in zip(smiles, sel, logp) if e is not None and lp is not None]
    vocab = D.Vocab.from_selfies([e for _, e, _ in keep])
    vocab.save(vocab_path)
    ids, fits = D.encode_all([e for _, e, _ in keep], vocab, MAX_LEN)
    dropped = int((~fits).sum())
    lp = np.array([x for _, _, x in keep], dtype=np.float32)[fits]   # same rows as ids
    assert len(lp) == len(ids)
    tok_counts = Counter(t for _, e, _ in keep for t in sf.split_selfies(e))
    len_counts = Counter(len(list(sf.split_selfies(e))) for _, e, _ in keep)
    np.savez_compressed(cache, ids=ids, logp=lp,
                        tok_tokens=np.array(list(tok_counts)), tok_counts=np.array(list(tok_counts.values())),
                        len_values=np.array(list(len_counts)), len_counts=np.array(list(len_counts.values())))
    return {"n_smiles": len(smiles), "n_encoded": len(keep), "n_dropped_by_length_or_token": int(dropped),
            "vocab_size": len(vocab), "max_len": MAX_LEN, "encode_seconds": round(time.time() - t0, 1)}


def _logp(smiles: str):
    from rdkit import Chem
    from rdkit.Chem import Crippen
    m = Chem.MolFromSmiles(smiles)
    return float(Crippen.MolLogP(m)) if m is not None else None


def train(root: pathlib.Path, seed: int = 0, conditional: bool = False, epochs: int = 2, batch_size: int = 512,
          lr: float = 3e-4, warmup: int = 200, device: str = "cuda", quick: bool = False) -> dict:
    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    cache, vocab_path = runs / "train_cache.npz", runs / "vocab.txt"
    meta_path = runs / "cache_meta.json"
    if not (cache.exists() and vocab_path.exists() and meta_path.exists()):   # the three files belong together
        meta_path.write_text(json.dumps(build_cache(cache, vocab_path), indent=2) + "\n")
    meta = json.loads(meta_path.read_text())
    z = np.load(cache, allow_pickle=True)
    ids, logp = z["ids"], z["logp"]
    vocab = D.Vocab.load(vocab_path)
    if quick:
        ids, logp = ids[:50_000], logp[:50_000]

    edges = np.quantile(logp, np.linspace(0, 1, N_BINS + 1)[1:-1]) if conditional else None
    cond = np.digitize(logp, edges) if conditional else None

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(ids), generator=g).numpy()
    n_val = int(len(ids) * VAL_FRACTION)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    cfg = Config(vocab_size=len(vocab), max_len=MAX_LEN + (1 if conditional else 0), n_cond=N_BINS if conditional else 0)
    torch.manual_seed(seed)
    model = SelfiesTransformer(cfg).to(device)
    n_param = sum(p.numel() for p in model.parameters())

    def batches(idx_pool, bs, shuffle=True, gen=None):
        order = torch.randperm(len(idx_pool), generator=gen).numpy() if shuffle else np.arange(len(idx_pool))
        for b in range(0, len(order) - bs + 1 if shuffle else len(order), bs):
            sel = idx_pool[order[b:b + bs]]
            x = torch.from_numpy(ids[sel].astype(np.int64))
            if conditional:
                c = torch.from_numpy(cond[sel].astype(np.int64))[:, None] + cfg.vocab_size
                x = torch.cat([c, x], 1)
            yield x.to(device, non_blocking=True)

    steps_per_epoch = len(train_idx) // batch_size
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(s / max(total, 1), 1.0)))))
    hist, t0, step = [], time.time(), 0
    for ep in range(epochs):
        model.train()
        for x in batches(train_idx, batch_size, True, g):
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = model.loss(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0:
                print(f"[{time.time() - t0:7.1f}s] epoch {ep} step {step}/{total} loss {loss.item():.4f}", flush=True)
        model.eval()
        with torch.no_grad():
            vl = [model.loss(x).item() for x in batches(val_idx, batch_size, False)]
        hist.append({"epoch": ep, "val_loss": float(np.mean(vl)), "step": step})
        print(f"[{time.time() - t0:7.1f}s] epoch {ep} val_loss {hist[-1]['val_loss']:.4f}", flush=True)
    tag = f"{'cond' if conditional else 'uncond'}_seed{seed}" + ("_quick" if quick else "")
    out = {"tag": tag, "seed": seed, "conditional": conditional, "epochs": epochs, "batch_size": batch_size,
           "lr": lr, "n_parameters": n_param, "config": cfg.to_dict(), "val_loss_per_epoch": hist,
           "final_val_loss": hist[-1]["val_loss"], "train_molecules": int(len(train_idx)),
           "val_molecules": int(len(val_idx)), "train_seconds": round(time.time() - t0, 1), "cache_meta": meta,
           "logp_bin_edges": [float(e) for e in edges] if conditional else None}
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), "meta": out}, runs / f"{tag}.pt")
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / f"train_{tag}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("tag", "n_parameters", "final_val_loss", "train_seconds")}, indent=2))
    return out
