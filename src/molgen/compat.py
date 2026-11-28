"""Compatibility shim for `molsets` 0.3.1 (released 2020) on current RDKit.

Two things in it no longer exist in the current stack, and both are one-liners, so they are restored **in this
process only** instead of editing the installed package. Import this module before importing `moses`.

1. `moses.metrics.SA_Score.sascorer` does `from rdkit.six import iteritems`; RDKit dropped its bundled `six`.
2. `moses.metrics.utils` does `DataFrame.append`, removed in pandas 2.0 (it is used once, to concatenate the
   MCF and PAINS filter tables).

`scripts/verify_metrics.py` checks that the metric code still reproduces the numbers published for MOSES
(`results/metric_verification.json`), so the shims are verified by their output, not assumed to be harmless.
`tests/test_molgen.py` runs the patched metrics on a small sample as a smoke test.
"""
from __future__ import annotations

import sys
import types


def install() -> None:
    if "rdkit.six" not in sys.modules:
        import rdkit
        six = types.ModuleType("rdkit.six")
        six.iteritems = lambda d: iter(d.items())
        sys.modules["rdkit.six"] = six
        rdkit.six = six
    import pandas as pd
    if not hasattr(pd.DataFrame, "append"):
        def _append(self, other, ignore_index=False, sort=False, **_):
            return pd.concat([self, other], ignore_index=ignore_index, sort=sort)
        pd.DataFrame.append = _append


install()
