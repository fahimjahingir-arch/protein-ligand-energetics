"""M1 step 1: is S66x8 actually out-of-sample for the pretrained AP-Net weights?

    python scripts/run_m1_overlap.py --config configs/m1_overlap.yaml

Reads the dimer pickles shipped with AP-Net (never committed: the upstream repository states no
licence), identifies every monomer by its bond graph, and classifies each of the 528 S66x8
dimers by how much of it the training data already contained. Writes to results/m1/:

* overlap_summary.json  - counts per novelty class, the near-duplicate rule and its outcome
* overlap_per_dimer.csv - one row per S66x8 dimer and separation
* monomers.csv          - each S66 monomer and how often it occurs in each AP-Net split
* overlap_nn.png        - nearest-training-neighbour distance against S66x8's own resolution
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from plenergetics import overlap as ov
from plenergetics import provenance as prov

def keyed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    kA = [ov.monomer_key(z, r) for z, r in zip(df.ZA, df.RA)]
    kB = [ov.monomer_key(z, r) for z, r in zip(df.ZB, df.RB)]
    df["keyA"] = [str(k) for k in kA]
    df["keyB"] = [str(k) for k in kB]
    df["pair"] = [ov.pair_key(a, b) for a, b in zip(kA, kB)]
    df["connA"] = [ov.n_components(len(z), ov.bonds(z, r)) for z, r in zip(df.ZA, df.RA)]
    df["connB"] = [ov.n_components(len(z), ov.bonds(z, r)) for z, r in zip(df.ZB, df.RB)]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_overlap.yaml", type=Path)
    ap.add_argument("--out-dir", default="results/m1", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.time()
    root = Path(prov.expand_env(cfg["apnet_repo"])) / "datasets"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits = {name: keyed(pd.read_pickle(root / name / "dimers.pkl")) for name in cfg["training_splits"] + cfg["other_splits"]}
    s66 = keyed(pd.read_pickle(root / cfg["benchmark"] / "dimers.pkl"))

    # --- sanity: bond perception must give one molecule per monomer, and every S66 dimer
    # must keep the same monomer identities across its 8 separations (only the intermolecular
    # distance changes along an S66x8 curve, so any drift would mean the key is fragile).
    disconnected = {n: int(((d.connA != 1) | (d.connB != 1)).sum()) for n, d in {**splits, "s66x8": s66}.items()}
    drift = int((s66.groupby("dimer_name")["pair"].nunique() != 1).sum())

    # --- S66 monomer names, attached to graph keys by parsing the dimer names
    names = defaultdict(Counter)
    for nm, a, b in zip(s66.dimer_name, s66.keyA, s66.keyB):
        nA, nB = ov.split_dimer_name(nm)
        names[a][nA] += 1
        names[b][nB] += 1
    key_name = {k: c.most_common(1)[0][0] for k, c in names.items()}
    ambiguous_names = {k: dict(c) for k, c in names.items() if len(c) > 1}
    # Dimers whose name lists the monomers in the opposite order to the geometry: the graph
    # key, not the name, says which coordinates belong to which molecule.
    order_mismatch = sorted({
        nm for nm, a, b in zip(s66.dimer_name, s66.keyA, s66.keyB)
        if ov.split_dimer_name(nm) != (key_name[a], key_name[b])
    })

    train_keys = set()
    train_pairs = Counter()
    for n in cfg["training_splits"]:
        d = splits[n]
        train_keys |= set(d.keyA) | set(d.keyB)
        train_pairs.update(d.pair)
    other_keys = {n: set(splits[n].keyA) | set(splits[n].keyB) for n in cfg["other_splits"]}
    other_pairs = {n: set(splits[n].pair) for n in cfg["other_splits"]}

    monomer_rows = []
    for k, nm in sorted(key_name.items(), key=lambda kv: kv[1]):
        row = {"monomer": nm, "formula": k.split(":")[0], "graph_key": k.split(":")[1]}
        for n, d in splits.items():
            row[f"n_{n}"] = int((d.keyA == k).sum() + (d.keyB == k).sum())
        monomer_rows.append(row)
    pd.DataFrame(monomer_rows).to_csv(args.out_dir / "monomers.csv", index=False)

    # --- per-dimer novelty class with respect to what the weights were fitted on
    s66["nameA"] = s66.keyA.map(key_name)
    s66["nameB"] = s66.keyB.map(key_name)
    s66["seenA"] = s66.keyA.isin(train_keys)
    s66["seenB"] = s66.keyB.isin(train_keys)
    s66["pair_seen"] = s66.pair.map(lambda p: p in train_pairs)
    s66["n_train_same_pair"] = s66.pair.map(lambda p: train_pairs.get(p, 0))
    s66["novelty"] = [ov.novelty_class(p, a, b) for p, a, b in zip(s66.pair_seen, s66.seenA, s66.seenB)]
    for n in cfg["other_splits"]:
        s66[f"pair_in_{n}"] = s66.pair.map(lambda p, n=n: p in other_pairs[n])

    # --- geometric near-duplicates, for pairs that training contains
    train_all = pd.concat([splits[n] for n in cfg["training_splits"]], ignore_index=True)
    by_pair = {p: g for p, g in train_all.groupby("pair")}

    def as_dimer(r) -> dict:
        return {"ZA": r.ZA, "RA": r.RA, "ZB": r.ZB, "RB": r.RB}

    s66 = s66.sort_values(["dimer_ind", "separation"]).reset_index(drop=True)
    local_step = np.full(len(s66), np.nan)
    for _, g in s66.groupby("dimer_ind"):
        idx = g.index.to_list()
        steps = [ov.symmetric_distance(as_dimer(s66.loc[i]), as_dimer(s66.loc[j])) for i, j in zip(idx, idx[1:])]
        for pos, i in enumerate(idx):
            nbr = [steps[pos - 1]] if pos > 0 else []
            nbr += [steps[pos]] if pos < len(steps) else []
            local_step[i] = min(nbr)
    s66["local_step"] = local_step

    nn_dist, nn_total, nn_dir = [], [], []
    for r in s66.itertuples():
        if not r.pair_seen:
            nn_dist.append(np.nan); nn_total.append(np.nan); nn_dir.append("")
            continue
        g = by_pair[r.pair]
        dists = np.array([ov.symmetric_distance(as_dimer(r), as_dimer(t)) for t in g.itertuples()])
        j = int(np.argmin(dists))
        nn_dist.append(float(dists[j])); nn_total.append(float(g.Total.iloc[j])); nn_dir.append(str(g.dir.iloc[j]))
    s66["nn_dist"] = nn_dist
    s66["nn_ratio"] = s66.nn_dist / s66.local_step
    s66["nn_total"] = nn_total
    s66["nn_total_minus_s66"] = s66.nn_total - s66.Total
    s66["nn_dir"] = nn_dir
    frac = float(cfg["near_duplicate_fraction"])
    s66["near_duplicate"] = s66.nn_ratio < frac

    cols = ["file", "dimer_ind", "dimer_name", "separation", "nameA", "nameB", "Total", "novelty",
            "n_train_same_pair"] + [f"pair_in_{n}" for n in cfg["other_splits"]] + [
            "local_step", "nn_dist", "nn_ratio", "near_duplicate", "nn_total", "nn_total_minus_s66", "nn_dir"]
    s66[cols].to_csv(args.out_dir / "overlap_per_dimer.csv", index=False, float_format="%.6g")

    # --- summary
    per_dimer = s66.groupby("dimer_ind").agg(name=("dimer_name", "first"), novelty=("novelty", "first"))
    per_dimer["category"] = [ov.s66_category(int(i)) for i in per_dimer.index]
    seen_pairs = s66[s66.pair_seen]
    summary = {
        "question": "Which S66x8 dimers did AP-Net's training data already contain, chemically or geometrically?",
        "training_splits": cfg["training_splits"],
        "training_split_sizes": {n: int(len(splits[n])) for n in cfg["training_splits"]},
        "other_split_sizes": {n: int(len(splits[n])) for n in cfg["other_splits"]},
        "benchmark_rows": int(len(s66)),
        "benchmark_dimers": int(per_dimer.shape[0]),
        "sanity": {
            "monomers_not_single_molecule": disconnected,
            "s66_dimers_whose_identity_drifts_across_separations": drift,
            "s66_monomer_keys": len(key_name),
            "s66_monomer_names_mapping_to_one_key": len(key_name) - len(ambiguous_names),
            "name_votes_per_key_where_not_unanimous": ambiguous_names,
            "dimers_whose_name_order_is_reverse_of_geometry_order": order_mismatch,
            "distinct_training_monomers": len(train_keys),
            "distinct_training_pairs": len(train_pairs),
        },
        "s66_monomers_seen_in_training": sorted(key_name[k] for k in key_name if k in train_keys),
        "s66_monomers_unseen_in_training": sorted(key_name[k] for k in key_name if k not in train_keys),
        "dimers_per_novelty_class": {c: int((per_dimer.novelty == c).sum()) for c in ov.NOVELTY_ORDER},
        "rows_per_novelty_class": {c: int((s66.novelty == c).sum()) for c in ov.NOVELTY_ORDER},
        "dimers_per_category_and_novelty": {
            cat: {c: int(((per_dimer.category == cat) & (per_dimer.novelty == c)).sum()) for c in ov.NOVELTY_ORDER}
            for cat in ("hbond", "dispersion", "mixed")
        },
        "pair_seen_dimers": sorted(per_dimer[per_dimer.novelty == "pair_seen"].name.tolist()),
        "both_monomers_seen_dimers": sorted(per_dimer[per_dimer.novelty == "both_monomers_seen"].name.tolist()),
        "pairs_also_in_test_split": {n: sorted(s66[s66[f"pair_in_{n}"]].dimer_name.unique().tolist()) for n in cfg["other_splits"]},
        "near_duplicate_rule": (
            f"a training dimer of the same monomer pair whose contact-fingerprint distance is below "
            f"{frac} x the distance between this S66x8 point and its nearest neighbouring separation of the same dimer"
        ),
        "near_duplicate_rows": int(s66.near_duplicate.sum()),
        "near_duplicate_dimers": sorted(s66[s66.near_duplicate].dimer_name.unique().tolist()),
        "threshold_sensitivity": {
            f"{t:g}": {"rows": int((s66.nn_ratio < t).sum()),
                       "dimers": sorted(s66[s66.nn_ratio < t].dimer_name.unique().tolist())}
            for t in cfg["sensitivity_fractions"]
        },
        "pair_seen_nn_ratio": {
            "min": float(seen_pairs.nn_ratio.min()) if len(seen_pairs) else None,
            "median": float(seen_pairs.nn_ratio.median()) if len(seen_pairs) else None,
            "max": float(seen_pairs.nn_ratio.max()) if len(seen_pairs) else None,
        },
        "pair_seen_nn_label_gap_kcal": {
            "median_abs": float(seen_pairs.nn_total_minus_s66.abs().median()) if len(seen_pairs) else None,
            "max_abs": float(seen_pairs.nn_total_minus_s66.abs().max()) if len(seen_pairs) else None,
        },
        "caveat": cfg["caveat"],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "seconds": round(time.time() - t0, 1),
    }
    (args.out_dir / "overlap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _figure(s66, frac, args.out_dir / "overlap_nn.png")
    print(json.dumps({k: summary[k] for k in ("dimers_per_novelty_class", "near_duplicate_rows",
                                              "pair_seen_dimers", "pair_seen_nn_ratio", "sanity")}, indent=2))


def _figure(s66: pd.DataFrame, frac: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seen = s66[s66.pair_seen].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    if len(seen):
        seps = seen.separation.astype(int) / 100
        for name, g in seen.groupby("dimer_name"):
            ax.plot(g.separation.astype(int) / 100, g.nn_ratio, marker="o", ms=3.5, lw=1.2, label=name)
        ax.axhline(frac, color="0.3", ls="--", lw=1)
        ax.text(seps.min(), frac * 1.08, f"near-duplicate threshold ({frac}x S66x8 step)", fontsize=8, color="0.3")
        ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=2, frameon=False)
    else:
        ax.text(0.5, 0.5, "no S66x8 monomer pair occurs in training", ha="center", transform=ax.transAxes)
    ax.set_xlabel("S66x8 separation (multiple of equilibrium distance)")
    ax.set_ylabel("nearest training dimer distance\n/ S66x8 step to neighbouring separation")
    ax.set_title("S66x8 dimers whose monomer pair AP-Net was trained on", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
