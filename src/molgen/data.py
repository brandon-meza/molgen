"""MOSES data and the SELFIES tokeniser.

The MOSES splits ship inside the `molsets` package (MIT), so no download is needed:
train / test / test_scaffolds. They are read from there and never redistributed by this repository.
"""
from __future__ import annotations

import gzip
import pathlib
from dataclasses import dataclass

import numpy as np
import selfies as sf
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
SPLITS = ("train", "test", "test_scaffolds")
PAD, BOS, EOS = "[pad]", "[bos]", "[eos]"


def moses_dir() -> pathlib.Path:
    from . import compat  # noqa: F401  (registers the rdkit.six shim before moses is imported)
    import moses.dataset as md
    return pathlib.Path(md.__file__).resolve().parent / "data"


def load_split(split: str) -> list[str]:
    """SMILES of one MOSES split, in file order."""
    if split not in SPLITS:
        raise ValueError(split)
    with gzip.open(moses_dir() / f"{split}.csv.gz", "rt") as f:
        head = f.readline().strip().split(",")
        col = head.index("SMILES")
        return [line.rstrip("\n").split(",")[col] for line in f if line.strip()]


def to_selfies(smiles: str) -> str | None:
    """SELFIES string, or None if RDKit or SELFIES cannot handle the molecule."""
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        return sf.encoder(Chem.MolToSmiles(m))
    except Exception:
        return None


def selfies_to_smiles(s: str) -> str | None:
    """Canonical SMILES of a SELFIES string, or None if it does not decode to a valid molecule."""
    try:
        smi = sf.decoder(s)
    except Exception:
        return None
    if not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


@dataclass
class Vocab:
    tokens: list[str]                      # index -> token, index 0 is PAD

    @property
    def stoi(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    @classmethod
    def from_selfies(cls, strings: list[str]) -> "Vocab":
        alphabet = sorted(sf.get_alphabet_from_selfies(strings))
        return cls([PAD, BOS, EOS] + alphabet)

    def encode(self, s: str, max_len: int) -> list[int] | None:
        """[BOS] tokens [EOS] padded to max_len, or None if a token is unknown or it does not fit."""
        st = self.stoi
        toks = list(sf.split_selfies(s))
        if any(t not in st for t in toks) or len(toks) + 2 > max_len:
            return None
        ids = [st[BOS]] + [st[t] for t in toks] + [st[EOS]]
        return ids + [0] * (max_len - len(ids))

    def decode(self, ids) -> str:
        """Token ids -> SELFIES string, stopping at EOS and ignoring PAD/BOS."""
        out = []
        for i in ids:
            t = self.tokens[int(i)]
            if t == EOS:
                break
            if t not in (PAD, BOS):
                out.append(t)
        return "".join(out)

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)   # runs/ is not in git: a fresh clone has no such directory
        path.write_text("\n".join(self.tokens) + "\n")

    @classmethod
    def load(cls, path: pathlib.Path) -> "Vocab":
        return cls(path.read_text().split("\n")[:-1])


def encode_all(strings: list[str], vocab: Vocab, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode every SELFIES string; returns the id matrix and a boolean mask of the strings that were kept.

    Strings that do not fit (or hold an unknown token) are dropped from anywhere in the list, so any array
    aligned with `strings` (labels, properties) must be filtered with the same mask, never cut at the end.
    """
    rows = [vocab.encode(s, max_len) for s in strings]
    keep = np.array([r is not None for r in rows], dtype=bool)
    return np.asarray([r for r in rows if r is not None], dtype=np.int16), keep
