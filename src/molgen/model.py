"""A small decoder-only transformer over SELFIES tokens, and the two controls."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    max_len: int = 56
    d_model: int = 256
    n_layer: int = 8
    n_head: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    n_cond: int = 0          # number of condition tokens prepended (0 = unconditional model)

    def to_dict(self) -> dict:
        return asdict(self)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn = nn.MultiheadAttention(c.d_model, c.n_head, dropout=c.dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(c.d_model, c.d_ff), nn.GELU(), nn.Linear(c.d_ff, c.d_model),
                                nn.Dropout(c.dropout))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False, is_causal=True)
        x = x + a
        return x + self.ff(self.ln2(x))


class SelfiesTransformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.cfg = c
        n_in = c.vocab_size + c.n_cond                 # condition tokens get ids after the vocabulary
        self.tok = nn.Embedding(n_in, c.d_model, padding_idx=0)
        self.pos = nn.Embedding(c.max_len + 1, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None])
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))

    def loss(self, batch):
        """Next-token cross-entropy; padding (id 0) is ignored. The condition token, if any, is never predicted."""
        logits = self(batch[:, :-1])
        target = batch[:, 1:]
        skip = self.cfg.n_cond > 0                      # with a condition token, the first target is [bos]
        return F.cross_entropy(logits[:, skip:].reshape(-1, logits.size(-1)),
                               target[:, skip:].reshape(-1), ignore_index=0)

    @torch.no_grad()
    def sample(self, n: int, device, bos_id: int, eos_id: int, batch_size: int = 1024, temperature: float = 1.0,
               cond_id: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        """Return (n, max_len) token ids. Rows end at [eos]; everything after is padding."""
        self.eval()
        out = []
        while sum(len(o) for o in out) < n:
            b = min(batch_size, n - sum(len(o) for o in out))
            start = [cond_id, bos_id] if cond_id is not None else [bos_id]
            idx = torch.tensor([start] * b, device=device)
            done = torch.zeros(b, dtype=torch.bool, device=device)
            for _ in range(self.cfg.max_len - len(start)):
                logits = self(idx)[:, -1] / temperature
                logits[:, 0] = -float("inf")            # never emit [pad]
                nxt = torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=generator)
                nxt[done] = 0
                idx = torch.cat([idx, nxt], 1)
                done |= nxt.squeeze(1) == eos_id
                if bool(done.all()):
                    break
            out.append(idx[:, len(start):].cpu())
        width = max(o.shape[1] for o in out)
        return torch.cat([F.pad(o, (0, width - o.shape[1])) for o in out])[:n]


def unigram_sample(n: int, token_counts, length_counts, seed: int = 0):
    """Control: tokens drawn independently from the training token frequencies, lengths from the training
    length distribution. It must score badly on every distribution metric."""
    import numpy as np
    rng = np.random.default_rng(seed)
    toks, tp = zip(*sorted(token_counts.items()))
    tp = np.array(tp, float) / sum(tp)
    lens, lp = zip(*sorted(length_counts.items()))
    lp = np.array(lp, float) / sum(lp)
    out = []
    for L in rng.choice(lens, n, p=lp):
        out.append("".join(rng.choice(toks, int(L), p=tp)))
    return out
