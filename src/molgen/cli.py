"""Command line: molgen {audit,train,sample,metrics,report}."""
from __future__ import annotations

import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="molgen")
    p.add_argument("--root", type=pathlib.Path, default=ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit", help="MOSES split and SELFIES audit -> results/audit.json")
    t = sub.add_parser("train", help="train the SELFIES transformer")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--conditional", action="store_true")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--quick", action="store_true", help="50k molecules (smoke test only)")
    s = sub.add_parser("sample", help="sample molecules from a trained checkpoint")
    s.add_argument("--tag", required=True)
    s.add_argument("--n", type=int, default=30_000)
    s.add_argument("--cond-bin", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("metrics", help="MOSES metrics for saved samples")
    m.add_argument("--tags", nargs="+", required=True)
    m.add_argument("--workers", type=int, default=8)
    sub.add_parser("report", help="tables and figures from results/")
    a = p.parse_args(argv)
    if a.cmd == "audit":
        import json
        from .audit import run_audit
        print(json.dumps(run_audit(a.root / "results", a.root / "runs" / "audit_vocab.txt"), indent=2))
    elif a.cmd == "train":
        from .train import train
        train(a.root, seed=a.seed, conditional=a.conditional, epochs=a.epochs, quick=a.quick)
    elif a.cmd == "sample":
        from .sample import sample_to_file
        sample_to_file(a.root, a.tag, a.n, a.cond_bin, a.seed)
    elif a.cmd == "metrics":
        from .metrics import run_metrics
        run_metrics(a.root, a.tags, workers=a.workers)
    elif a.cmd == "report":
        from .report import make_report
        make_report(a.root)


if __name__ == "__main__":
    main()
