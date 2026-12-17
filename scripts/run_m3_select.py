"""M3 step 1: freeze the subset of S66x8 rows to recompute, and predict what it costs.

    python scripts/run_m3_select.py

Writes results/m3/subset.csv and results/m3/plan.json. Run and committed *before* any Psi4
calculation, so the rows cannot be chosen after seeing which ones reproduce well. Needs no Psi4,
no network and no AP-Net download.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from plenergetics import reproduce as R

OUT = Path("results/m3")
KEEP = ["row", "stratum", "dimer_name", "dimer_ind", "s66_category", "novelty",
        "separation_label", "separation_multiple", "n_atoms", "total_kcal",
        "pred_total", "err_total"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m3_reproduce.yaml", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    table = pd.read_csv(cfg["curated"], dtype={"separation_label": str})
    strata = R.strata_from_config(cfg["strata"])
    subset = R.select_rows(table, strata)

    # AP-Net's error on each chosen row, carried alongside so the plan shows what is at stake.
    errs = pd.read_csv(cfg["apnet_errors"])
    if len(errs) != len(table) or not (errs["dimer_name"].values == table["dimer_name"].values).all():
        raise SystemExit("M2 per-row errors are not aligned with the curated table")
    subset = subset.merge(errs[["pred_total", "err_total"]].assign(row=range(len(errs))), on="row")

    timings = json.loads(Path(cfg["timings_from"]).read_text(encoding="utf-8"))["rows"]
    model = R.fit_cost_model([t["n_atoms"] for t in timings], [t["seconds"] for t in timings])
    subset["predicted_seconds"] = R.predict_seconds(model, subset["n_atoms"]).round(1)

    OUT.mkdir(parents=True, exist_ok=True)
    subset[KEEP + ["predicted_seconds"]].to_csv(OUT / "subset.csv", index=False)
    plan = {
        "n_rows": int(len(subset)),
        "n_dimers": int(subset["dimer_name"].nunique()),
        "by_stratum": {s.name: {"reason": " ".join(s.reason.split()), "dimers": list(s.dimers),
                                "separations": list(s.separations),
                                "n_rows": int((subset["stratum"] == s.name).sum())}
                       for s in strata},
        "cost_model": {**model, "fitted_on": [{k: t[k] for k in ("dimer_name", "n_atoms",
                                                                  "seconds")} for t in timings]},
        "predicted_total_hours": round(float(subset["predicted_seconds"].sum()) / 3600, 2),
        "threads": cfg["threads"],
    }
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    print(subset[["row", "stratum", "dimer_name", "separation_label", "n_atoms",
                  "err_total", "predicted_seconds"]].to_string(index=False))
    print(f"\n{plan['n_rows']} rows, {plan['n_dimers']} dimers; cost model "
          f"{model['a']:.2f} * n^{model['p']:.2f} s -> {plan['predicted_total_hours']} h predicted")


if __name__ == "__main__":
    main()
