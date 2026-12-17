"""M3 step 3: score the Psi4 recomputations against the published labels and against AP-Net.

    python scripts/run_m3_analyse.py

Reads results/m3/raw/row<N>.json (from run_m3_compute.py) and Psi4's own output files, and
writes per-row residuals, per-stratum summaries, AP-Net's error measured against the
reproduction residual on the same rows, a measured cost model, and one figure. Needs no Psi4.
Refuses to run on a partial subset unless --allow-partial is given, so a summary of 10 rows
cannot be mistaken for a summary of 28.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from plenergetics import reproduce as R
from plenergetics.sapt import COMPONENTS

OUT = Path("results/m3")
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m3_reproduce.yaml", type=Path)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    subset = pd.read_csv(OUT / "subset.csv", dtype={"separation_label": str})
    have = [r for r in subset["row"] if (OUT / "raw" / f"row{r}.json").exists()]
    if len(have) < len(subset) and not args.allow_partial:
        raise SystemExit(f"only {len(have)} of {len(subset)} rows computed; "
                         "finish run_m3_compute.py or pass --allow-partial")

    errs = pd.read_csv(cfg["apnet_errors"])
    errs["row"] = np.arange(len(errs))
    recs = []
    for r in have:
        p = json.loads((OUT / "raw" / f"row{r}.json").read_text(encoding="utf-8"))
        # The label read back from the pickle must equal the curated label the M2 errors were
        # scored against; otherwise the AP-Net error and the residual refer to different rows.
        cur = errs.loc[errs["row"] == r].iloc[0]
        if abs(p["label_kcal_mol"]["total"] - cur["total_kcal"]) > 1e-9:
            raise SystemExit(f"row {r}: exported label disagrees with the curated table")
        recs.append({"row": r, "seconds": p["seconds"],
                     "n_basis": R.basis_functions(OUT / "outputs" / f"row{r}.out"),
                     **R.score_row(p["all_kcal_mol"], p["label_kcal_mol"])})
    scored = subset.merge(pd.DataFrame(recs), on="row")
    keep_err = ["row"] + [f"err_{c}" for c in (*COMPONENTS,)] + [f"{c}_kcal" for c in COMPONENTS]
    scored = scored.merge(errs[keep_err], on="row")
    scored.to_csv(OUT / "per_row.csv", index=False)

    by_stratum = R.summarise(scored, "stratum")
    by_stratum.to_csv(OUT / "by_stratum.csv", index=False)
    floor = R.apnet_vs_floor(scored)
    floor.to_csv(OUT / "apnet_vs_residual.csv", index=False)

    # How much the old 0.064 "floor" overstated or understated each component's ambiguity.
    comp = {c: {"median_abs_residual": float(scored[f"res_{c}"].abs().median()),
                "max_abs_residual": float(scored[f"res_{c}"].abs().max()),
                "worst_row": scored.loc[scored[f"res_{c}"].abs().idxmax(), "dimer_name"]
                + "@" + scored.loc[scored[f"res_{c}"].abs().idxmax(), "separation_label"]}
            for c in (*COMPONENTS, "total", "hf")}
    ratio = (floor.groupby(["stratum", "component"])["ratio"]
             .agg(["min", "median"]).reset_index())

    # Cost: what M0's atom-count model predicted, against what was measured.
    fit_bf = (R.fit_cost_model(scored["n_basis"].tolist(), scored["seconds"].tolist())
              if scored["n_basis"].notna().all() and len(scored) >= 2 else None)
    cost = {"measured_hours": round(float(scored["seconds"].sum()) / 3600, 2),
            "predicted_hours_atom_model": round(float(scored["predicted_seconds"].sum()) / 3600, 2),
            "median_measured_over_predicted": float((scored["seconds"]
                                                     / scored["predicted_seconds"]).median()),
            "basis_function_model": fit_bf}
    if fit_bf:
        pred = R.predict_seconds(fit_bf, scored["n_basis"])
        cost["basis_model_median_abs_rel_error"] = float(
            np.median(np.abs(pred - scored["seconds"]) / scored["seconds"]))

    summary = {
        "n_rows": int(len(scored)), "n_dimers": int(scored["dimer_name"].nunique()),
        "complete": len(have) == len(subset),
        "convention": {
            "rows_best_psi4_sapt0": int((scored["best_convention"] == "psi4_sapt0").sum()),
            "rows_identified": int(scored["convention_identified"].sum()),
            "min_separation_ratio": float(scored["convention_separation_ratio"].min()),
        },
        "residual_by_component": comp,
        "m1_floor_kcal": 0.064,
        "m2_dispersion_mae_all_528": 0.067,
        "apnet_over_residual": ratio.to_dict(orient="records"),
        "cost": cost,
    }
    (OUT / "m3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _figure(scored)
    pd.set_option("display.width", 200)
    print(scored[["row", "stratum", "dimer_name", "separation_label", "n_basis", "seconds",
                  "res_total", "res_elst", "res_exch", "res_ind", "res_disp",
                  "err_total", "best_convention"]].to_string(index=False))
    print("\n", json.dumps({k: summary[k] for k in ("convention", "residual_by_component",
                                                    "cost")}, indent=1))
    print(ratio.to_string(index=False))


def _figure(scored: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"hbond_unseen": "#c0392b", "dispersion_both_seen": "#2471a3", "control": "#7f8c8d"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, comp, title in ((axes[0], "total", "total"), (axes[1], "disp", "dispersion")):
        for s, g in scored.groupby("stratum"):
            ax.scatter(g[f"res_{comp}"].abs().clip(lower=1e-5), g[f"err_{comp}"].abs(),
                       s=28, c=colours.get(s, "k"), label=s.replace("_", " "), alpha=0.85)
        lo, hi = 1e-5, 50
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
        ax.plot([lo, hi], [10 * lo, 10 * hi], color="k", lw=0.6, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, 1); ax.set_ylim(1e-3, 50)
        ax.set_xlabel(f"|Psi4 - published label|, {title} (kcal/mol)")
        ax.set_title(f"{title}: AP-Net error vs reproduction residual", fontsize=10)
    axes[0].set_ylabel("|AP-Net - published label| (kcal/mol)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.text(0.5, -0.02, "solid: error = residual;  dashed: error = 10 x residual.  "
             "Residuals below 1e-5 drawn at 1e-5.", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "apnet_vs_residual.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
