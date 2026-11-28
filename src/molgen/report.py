"""Tables and figures from results/ only, and the README results block."""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# MOSES README benchmark table, quoted for comparison (trained by their authors, not re-run here).
PUBLISHED = {
    "Train (MOSES paper)": {"valid": "1.0", "unique@10000": "1.0", "FCD/Test": "0.008", "SNN/Test": "0.6419",
                            "Frag/Test": "1.0", "Scaf/Test": "0.9907", "IntDiv": "0.8567", "Filters": "1.0",
                            "Novelty": "1.0"},
    "CharRNN (MOSES paper)": {"valid": "0.9748", "unique@10000": "0.9994", "FCD/Test": "0.0732", "SNN/Test": "0.6015",
                              "Frag/Test": "0.9998", "Scaf/Test": "0.9242", "IntDiv": "0.8562", "Filters": "0.9943",
                              "Novelty": "0.8419"},
    "VAE (MOSES paper)": {"valid": "0.9767", "unique@10000": "0.9984", "FCD/Test": "0.099", "SNN/Test": "0.6257",
                          "Frag/Test": "0.9994", "Scaf/Test": "0.9386", "IntDiv": "0.8558", "Filters": "0.997",
                          "Novelty": "0.6949"},
    "JTN-VAE (MOSES paper)": {"valid": "1.0", "unique@10000": "0.9996", "FCD/Test": "0.3954", "SNN/Test": "0.5477",
                              "Frag/Test": "0.9965", "Scaf/Test": "0.8964", "IntDiv": "0.8551", "Filters": "0.976",
                              "Novelty": "0.9143"},
    "LatentGAN (MOSES paper)": {"valid": "0.8966", "unique@10000": "0.9968", "FCD/Test": "0.2968", "SNN/Test": "0.5371",
                                "Frag/Test": "0.9986", "Scaf/Test": "0.8867", "IntDiv": "0.8565", "Filters": "0.9735",
                                "Novelty": "0.9498"},
}
COLS = ["valid", "unique@10000", "FCD/Test", "SNN/Test", "Frag/Test", "Scaf/Test", "IntDiv", "Filters", "Novelty"]
HEAD = ["Valid", "Unique@10k", "FCD/Test", "SNN/Test", "Frag/Test", "Scaf/Test", "IntDiv", "Filters", "Novelty"]
CONTROLS = {"unigram_s0": "Unigram tokens (control)", "untrained_s0": "Untrained network (control)"}


def load(root, name):
    p = root / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(v, n=4):
    return "—" if v is None else f"{v:.{n}f}"


def scored_seeds(M: dict) -> list[str]:
    """Unconditional seeds whose MOSES metrics were computed (a failed run records {"error": ...})."""
    return sorted(k for k in M if k.startswith("uncond_seed") and "error" not in M[k]["moses"])


def block(root: pathlib.Path) -> str:
    M = load(root, "metrics.json") or {}
    seeds = scored_seeds(M)
    L = []
    if seeds:
        vals = {c: np.array([M[k]["moses"][c] for k in seeds]) for c in COLS}
        n_per_seed = sorted({(load(root, f"samples/{k}.json") or {}).get("n_requested") for k in seeds})
        n_txt = f"{n_per_seed[0]:,}" if len(n_per_seed) == 1 and n_per_seed[0] else "?"
        L += [f"### MOSES benchmark, {n_txt} generated molecules per seed ({len(seeds)} seeds, mean ± sd)", "",
              "| Model | " + " | ".join(HEAD) + " |", "|---|" + "---|" * len(HEAD)]
        L.append("| **This model (SELFIES transformer)** | " + " | ".join(
            f"{vals[c].mean():.4f} ± {vals[c].std(ddof=1):.4f}" if len(seeds) > 1 else f"{vals[c].mean():.4f}"
            for c in COLS) + " |")
        for k, label in CONTROLS.items():
            if k in M and "error" not in M[k]["moses"]:
                L.append(f"| {label} | " + " | ".join(_fmt(M[k]["moses"].get(c)) for c in COLS) + " |")
        for name, row in PUBLISHED.items():
            L.append(f"| {name} | " + " | ".join(row.get(c, "—") for c in COLS) + " |")
        L += ["", "Rows marked \"MOSES paper\" are quoted from the benchmark's published table; those models were "
                  "trained by their authors, not re-run here. Lower FCD is better; for the others, higher is "
                  "better except where noted in the MOSES documentation.", ""]
        tr = load(root, f"train_{seeds[0].rsplit('_s', 1)[0]}.json")
        if tr:
            L += [f"Model size {tr['n_parameters'] / 1e6:.1f}M parameters, {tr['epochs']} epochs over "
                  f"{tr['train_molecules']:,} molecules, {tr['train_seconds'] / 60:.0f} min per seed on one GPU; "
                  f"final validation loss {tr['final_val_loss']:.4f} (held-out slice of the training split).", ""]
    V = load(root, "metric_verification.json")
    if V:
        ok, bad = V["robust_metrics_within_tolerance"], V["robust_metrics_outside_tolerance"]
        L += ["### Is the metric code trustworthy?", "",
              f"Scoring a {V['n']:,}-molecule sample of the MOSES **training** split with this code reproduces the "
              f"published \"Train\" row within {V['tolerance_for_robust_metrics']} for "
              f"{len(ok)} of {len(ok) + len(bad)} sample-size-robust metrics"
              + (f" (outside: {', '.join(bad)})" if bad else "") + ". Full comparison: "
              "`results/metric_verification.json`.", "",
              f"Scaffold coverage grows with sample size, so `Scaf/Test` on a {V['n']:,}-molecule sample is not "
              "expected to reach a value computed over the whole training split. The two clean checks pass "
              f"exactly: a test-split sample scores Novelty {V['test30k']['Novelty']:.1f} and SNN/Test "
              f"{V['test30k']['SNN/Test']:.1f} against the test set itself, and a training sample scores "
              f"Novelty {V['train30k']['Novelty']:.1f}.", ""]
    C = load(root, "conditioning.json")
    if C:
        L += ["### Property conditioning (logP quintile asked for vs logP of what came out)", "",
              "Edges of the training quintiles: " + ", ".join(f"{e:.2f}" for e in C["bin_edges"]) + ".", "",
              "| Asked for | Valid molecules | Unique | Median logP of output | 10th-90th percentile | Share inside the requested bin |",
              "|---|---|---|---|---|---|"]
        for k in sorted(C["bins"], key=lambda x: (x == "unconditional", x)):
            b = C["bins"][k]
            label = "unconditional model" if k == "unconditional" else f"quintile {int(k) + 1}"
            share = "—" if k == "unconditional" else f"{100 * b['share_in_requested_bin']:.1f}%"
            L.append(f"| {label} | {b['n_valid']:,} | {b['n_unique']:,} | {b['logp_median']:.2f} | "
                     f"{b['logp_p10']:.2f} to {b['logp_p90']:.2f} | {share} |")
        L += ["", "logP of every generated molecule is recomputed with RDKit; the model never sees this number.",
              f"A random guess would land in the requested quintile {100 / (len(C['bin_edges']) + 1):.0f}% of the time.",
              ""]
    if seeds and "copies" in M[seeds[0]]:
        L += ["### Is it copying the training set?", "",
              "| Model | Exact training molecules in the sample | Nearest-neighbour Tanimoto to training: median | 99th percentile | Above 0.9 |",
              "|---|---|---|---|---|"]
        for k in seeds[:1] + [c for c in CONTROLS if c in M]:
            c = M[k]["copies"]
            label = "This model (seed 0)" if k.startswith("uncond") else CONTROLS[k]
            L.append(f"| {label} | {100 * c['exact_training_copy_rate']:.2f}% | {c['nn_similarity_median']:.3f} | "
                     f"{c['nn_similarity_p99']:.3f} | {100 * c['nn_similarity_above_0.9']:.2f}% |")
        c0 = M[seeds[0]]["copies"]
        L += ["", f"The exact-copy column is checked against all {c0['exact_copies_checked_against']:,} training "
                  f"molecules. The similarity columns compare {c0['nn_probe_molecules']:,} sampled molecules with a "
                  f"random {c0['nn_reference_training_molecules']:,}-molecule reference (Morgan fingerprints, "
                  "radius 2), so they understate similarity to the full training set.", ""]
    return "\n".join(L) + "\n"


def figures(root: pathlib.Path) -> None:
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)
    C = load(root, "conditioning.json")
    if C:
        import pandas as pd
        from rdkit import Chem
        from rdkit.Chem import Crippen
        fig, ax = plt.subplots(figsize=(6.5, 4))
        data, labels = [], []
        for k in sorted([x for x in C["bins"] if x != "unconditional"]) + ["unconditional"]:
            name = C["bins"][k]["name"]
            smi = [s for s in (root / "results" / "samples" / f"{name}.txt").read_text().split("\n")[:-1] if s]
            data.append([Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in smi])
            labels.append("uncond." if k == "unconditional" else f"Q{int(k) + 1}")
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        for e in C["bin_edges"]:
            ax.axhline(e, color="grey", ls=":", lw=0.8)
        ax.set(xlabel="logP quintile asked for", ylabel="logP of the generated molecule (RDKit)",
               title="logP of generated molecules, by the quintile asked for")
        fig.tight_layout(); fig.savefig(fig_dir / "conditioning_logp.png", dpi=150); plt.close(fig)
    M = load(root, "metrics.json")
    if M:
        seeds = scored_seeds(M)
        names = seeds[:1] + [c for c in CONTROLS if c in M and "error" not in M[c]["moses"]]
        if names:
            fig, ax = plt.subplots(figsize=(6.5, 3.5))
            show = ["valid", "unique@10000", "Frag/Test", "Scaf/Test", "Filters", "Novelty"]
            w = 0.8 / len(names)
            for i, k in enumerate(names):
                label = "This model" if k.startswith("uncond") else CONTROLS[k]
                ax.bar([j + i * w for j in range(len(show))], [M[k]["moses"][c] for c in show], w, label=label)
            ax.set_xticks([j + 0.4 - w / 2 for j in range(len(show))], show, fontsize=8)
            ax.set(ylabel="value (higher is better)", title="Model vs controls")
            ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(fig_dir / "model_vs_controls.png", dpi=150); plt.close(fig)


def sample_grid(root: pathlib.Path, name: str = "uncond_seed0_s0", n: int = 12, seed: int = 0) -> None:
    from rdkit import Chem
    from rdkit.Chem import Draw
    smi = [s for s in (root / "results" / "samples" / f"{name}.txt").read_text().split("\n")[:-1] if s]
    rng = np.random.default_rng(seed)
    pick = [smi[i] for i in rng.choice(len(smi), n, replace=False)]
    img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in pick], molsPerRow=4, subImgSize=(260, 200),
                               legends=[f"{i + 1}" for i in range(n)], returnPNG=False)
    (root / "figures").mkdir(exist_ok=True)
    img.save(root / "figures" / "generated_examples.png")
    # The protocol also asks for molecules the MOSES filters reject, so the reader sees what "fails" looks like.
    from . import compat
    compat.install()
    from moses.metrics.utils import mol_passes_filters
    flagged = [s for s in smi if not mol_passes_filters(Chem.MolFromSmiles(s))]
    pick = [flagged[i] for i in rng.choice(len(flagged), min(8, len(flagged)), replace=False)]
    img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in pick], molsPerRow=4, subImgSize=(260, 200),
                               legends=[f"flagged {i + 1}" for i in range(len(pick))], returnPNG=False)
    img.save(root / "figures" / "generated_flagged.png")


def make_report(root: pathlib.Path) -> None:
    md = block(root)
    (root / "results" / "results_table.md").write_text(md)
    figures(root)
    try:
        sample_grid(root)
    except Exception as e:  # drawing is optional; never block the report
        print("sample grid skipped:", e)
    rd = root / "README.md"
    if rd.exists():
        t = rd.read_text()
        a, b = "<!-- BEGIN RESULTS -->", "<!-- END RESULTS -->"
        if a in t and b in t:
            rd.write_text(t.split(a)[0] + a + "\n" + md + b + t.split(b)[1])
    print(md)
