"""Fast CPU tests: data invariants, tokeniser round-trip, model shapes, and a metric sanity check.
The full metric verification against published MOSES values is `scripts/verify_metrics.py` (slow, needs FCD)."""
import numpy as np
import pytest
import torch

from molgen import data as D
from molgen.model import Config, SelfiesTransformer, unigram_sample


@pytest.fixture(scope="module")
def train_sample():
    return D.load_split("train")[:2000]


def test_splits_do_not_overlap():
    tr, te, ts = (set(D.load_split(s)) for s in D.SPLITS)
    assert not (tr & te) and not (tr & ts) and not (te & ts)
    assert len(tr) > len(te) > 0


def test_selfies_roundtrip_keeps_the_molecule(train_sample):
    from rdkit import Chem
    for smi in train_sample[:300]:
        sel = D.to_selfies(smi)
        assert sel is not None
        assert D.selfies_to_smiles(sel) == Chem.MolToSmiles(Chem.MolFromSmiles(smi))


def test_vocab_encode_decode_roundtrip(train_sample):
    sel = [D.to_selfies(s) for s in train_sample[:300]]
    v = D.Vocab.from_selfies(sel)
    assert v.tokens[0] == D.PAD and v.tokens[1] == D.BOS and v.tokens[2] == D.EOS
    for s in sel:
        ids = v.encode(s, 64)
        assert ids is not None and len(ids) == 64
        assert v.decode(ids) == s


def test_vocab_rejects_unknown_token_and_overlong(train_sample):
    sel = [D.to_selfies(s) for s in train_sample[:50]]
    v = D.Vocab.from_selfies(sel)
    assert v.encode("[Xe]", 64) is None               # token not in the vocabulary
    assert v.encode(sel[0], 3) is None                 # does not fit


def test_encode_all_counts_dropped(train_sample):
    sel = [D.to_selfies(s) for s in train_sample[:200]]
    v = D.Vocab.from_selfies(sel)
    ids, keep = D.encode_all(sel + ["[Xe]"], v, 64)
    assert (~keep).sum() == 1 and ids.shape == (200, 64)


def test_encode_all_mask_keeps_labels_aligned(train_sample):
    """A molecule dropped from the middle must not shift the labels of the ones after it."""
    sel = [D.to_selfies(s) for s in train_sample[:20]]
    v = D.Vocab.from_selfies(sel)
    strings = sel[:5] + ["[Xe]"] + sel[5:]
    labels = np.arange(len(strings))
    ids, keep = D.encode_all(strings, v, 64)
    kept_labels = labels[keep]
    assert len(kept_labels) == len(ids) and 5 not in kept_labels
    for row, lab in zip(ids, kept_labels):
        assert v.decode(row) == strings[lab]


def test_model_is_causal():
    """Changing a later token must not change the logits of an earlier position."""
    torch.manual_seed(0)
    m = SelfiesTransformer(Config(vocab_size=10, max_len=8, d_model=32, n_layer=2, n_head=4, d_ff=64, dropout=0.0)).eval()
    a = torch.tensor([[1, 4, 5, 6, 7]])
    b = a.clone(); b[0, -1] = 8
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[:, :-1], lb[:, :-1], atol=1e-6)
    assert not torch.allclose(la[:, -1], lb[:, -1])


def test_loss_ignores_padding():
    torch.manual_seed(0)
    m = SelfiesTransformer(Config(vocab_size=10, max_len=8, d_model=32, n_layer=2, n_head=4, d_ff=64, dropout=0.0)).eval()
    x = torch.tensor([[1, 4, 5, 2, 0, 0, 0, 0]])
    y = x.clone(); y[0, 5] = 0                          # still padding
    with torch.no_grad():
        assert torch.allclose(m.loss(x), m.loss(y))


def test_sampling_stops_at_eos_and_is_seeded():
    torch.manual_seed(0)
    cfg = Config(vocab_size=10, max_len=12, d_model=32, n_layer=2, n_head=4, d_ff=64, dropout=0.0)
    m = SelfiesTransformer(cfg).eval()
    g1 = torch.Generator().manual_seed(3)
    g2 = torch.Generator().manual_seed(3)
    a = m.sample(8, "cpu", bos_id=1, eos_id=2, batch_size=8, generator=g1)
    b = m.sample(8, "cpu", bos_id=1, eos_id=2, batch_size=8, generator=g2)
    assert torch.equal(a, b)
    for row in a:                                       # nothing but padding after [eos]
        r = row.tolist()
        if 2 in r:
            assert set(r[r.index(2) + 1:]) <= {0}


def test_conditional_model_takes_condition_ids():
    cfg = Config(vocab_size=10, max_len=12, d_model=32, n_layer=2, n_head=4, d_ff=64, dropout=0.0, n_cond=5)
    m = SelfiesTransformer(cfg).eval()
    x = torch.tensor([[10 + 3, 1, 4, 5, 2]])            # condition id 3 sits after the vocabulary
    with torch.no_grad():
        assert m(x).shape == (1, 5, 10) and torch.isfinite(m.loss(x))


def test_unigram_control_is_seeded_and_mostly_nonsense(train_sample):
    from collections import Counter
    import selfies as sf
    sel = [D.to_selfies(s) for s in train_sample[:500]]
    tc = Counter(t for s in sel for t in sf.split_selfies(s))
    lc = Counter(len(list(sf.split_selfies(s))) for s in sel)
    a = unigram_sample(50, tc, lc, seed=1)
    assert a == unigram_sample(50, tc, lc, seed=1)
    # SELFIES always decodes, so these are "valid"; they should still be unlike the training molecules
    assert sum(D.selfies_to_smiles(s) in set(train_sample) for s in a) == 0


def test_moses_metric_code_runs_after_the_shims():
    """The shims in compat.py must leave the official metric code working (full check: scripts/verify_metrics.py)."""
    from molgen.metrics import moses_metrics
    test = D.load_split("test")[:300]
    m = moses_metrics(test, workers=2, device="cpu")
    assert m["valid"] == 1.0
    assert m["unique@1000"] == pytest.approx(1.0, abs=1e-9)
    assert m["Filters"] > 0.9
    assert np.isclose(m["Novelty"], 1.0)                # the test split shares nothing with train


def test_vocab_save_creates_its_directory(tmp_path):
    """`runs/` is not in git, so the first command in the README writes into a directory that does not exist."""
    v = D.Vocab([D.PAD, D.BOS, D.EOS, "[C]"])
    p = tmp_path / "runs" / "vocab.txt"
    v.save(p)
    assert D.Vocab.load(p).tokens == v.tokens
