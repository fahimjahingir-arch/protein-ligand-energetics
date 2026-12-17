"""M2: how well do the pretrained AP-Net models match the published SAPT0 labels?

    python scripts/run_m2.py

Reads the prediction arrays produced by AP-Net's own inference script (committed under
results/m2/raw/) and the curated table from M1, and scores them. Needs no TensorFlow: the
inference ran once, in a separate environment, and its output is the input here.

Reports error by component against M1's systematic floor, by novelty class *within* S66
category because the two are confounded in this benchmark, and by separation. Baselines are
included so an MAE can be read as better or worse than something rather than in isolation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from plenergetics import compare as C
from plenergetics.sapt import COMPONENTS

RAW = Path("results/m2/raw")
CURATED = Path("results/m1/curated_s66x8.csv")
OUT = Path("results/m2")
#: AP-Net stacks components in this order, with Total inserted first by infer_sapt.py.
ARRAY_ORDER = ("total", *COMPONENTS)


def load_predictions() -> tuple[pd.DataFrame, np.ndarray]:
    """Ensemble-mean prediction per component, plus the per-member array for spread."""
    p = np.load(RAW / "s66x8-predictions.npy")       # [component, member, dimer]
    if p.shape[0] != len(ARRAY_ORDER):
        raise ValueError(f"expected {len(ARRAY_ORDER)} components, got {p.shape[0]}")
    ens = p.mean(axis=1)
    return pd.DataFrame({c: ens[i] for i, c in enumerate(ARRAY_ORDER)}), p


def check_alignment(labels_from_apnet: np.ndarray, curated: pd.DataFrame) -> dict:
    """AP-Net's arrays carry no dimer identity, so prove the row order matches before joining.

    Its inference script saves the labels it used alongside the predictions. If those agree with
    the curated table row for row, the orders are the same and the join is safe. Without this
    the whole analysis could be silently misaligned and every number would still look plausible.
    """
    lab = labels_from_apnet.reshape(len(ARRAY_ORDER), -1)
    diffs = {c: float(np.max(np.abs(lab[i] - curated[f"{c}_kcal"].to_numpy(float))))
             for i, c in enumerate(ARRAY_ORDER)}
    worst = max(diffs.values())
    return {"max_abs_label_difference": diffs, "worst": worst, "aligned": worst < 1e-9}


def baselines(curated: pd.DataFrame) -> pd.DataFrame:
    """What a model has to beat. Predicting zero, and predicting the training-set mean."""
    rows = []
    for name in ("predict_zero", "predict_mean"):
        for c in ARRAY_ORDER:
            y = curated[f"{c}_kcal"].to_numpy(float)
            pred = np.zeros_like(y) if name == "predict_zero" else np.full_like(y, y.mean())
            rows.append({"baseline": name, "component": c,
                         "mae": float(np.mean(np.abs(pred - y))),
                         "rmse": float(np.sqrt(np.mean(np.square(pred - y))))})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curated = pd.read_csv(CURATED)
    pred, per_member = load_predictions()
    align = check_alignment(np.load(RAW / "s66x8-labels.npy"), curated)
    print(f"alignment against the curated table: worst label difference "
          f"{align['worst']:.2e} kcal/mol -> aligned={align['aligned']}")
    if not align["aligned"]:
        raise SystemExit("row orders disagree; refusing to score a misaligned join")

    frame = C.errors(pred, curated)
    clos = C.closure(frame)
    print(f"predicted components sum to the predicted total: {clos['closed']} "
          f"(max residual {clos['max_abs_residual']:.1e})\n")

    comp = C.component_claims(frame)
    print("per component, against M1's systematic floor of "
          "per-component, kcal/mol: " + str(C.COMPONENT_FLOOR_KCAL))
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Ensemble spread: the eight members' disagreement, which is the model's own uncertainty.
    spread = {c: float(np.mean(per_member[i].std(axis=0))) for i, c in enumerate(ARRAY_ORDER)}
    print(f"\nmean ensemble spread (std over the 8 members), kcal/mol:")
    print("  " + "  ".join(f"{c}={v:.3f}" for c, v in spread.items()))

    nov = C.by_novelty_within_category(frame)
    print("\ntotal-energy error by novelty within S66 category:")
    print(nov.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    sep = C.summarise(frame, ["separation_multiple"])
    print("\ntotal-energy error by separation:")
    print(sep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    base = baselines(curated)
    print("\nbaselines:")
    print(base.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # The per-row frame carries the five label columns for all 528 rows, which is the bulk
    # re-export M1 settled should stay out of the repository (docs/M1_CURATION.md). Predictions
    # and errors are this project's own output and are kept; the labels are dropped. Adding any
    # label column back reconstructs the dataset, so the drop is by prefix, not by name.
    public = frame.drop(columns=[c for c in frame.columns
                                 if c.endswith("_kcal") and not c.startswith(("pred_", "err_"))])
    public.to_csv(OUT / "per_row_errors.csv", index=False)
    frame.to_csv(OUT / "per_row_errors_with_labels.csv", index=False)
    comp.to_csv(OUT / "component_errors.csv", index=False)
    nov.to_csv(OUT / "error_by_novelty_within_category.csv", index=False)
    sep.to_csv(OUT / "error_by_separation.csv", index=False)
    base.to_csv(OUT / "baselines.csv", index=False)

    summary = {
        "question": "How well do pretrained AP-Net interaction energies match SAPT0 references "
                    "across dimer types and distances?",
        "n_rows": int(len(frame)), "n_dimers": int(frame["dimer_name"].nunique()),
        "alignment": align, "closure": clos,
        "component_floor_kcal": C.COMPONENT_FLOOR_KCAL,
        "components": comp.to_dict("records"),
        "ensemble_spread_kcal": spread,
        "by_novelty_within_category": nov.astype({"s66_category": str, "novelty": str})
                                         .to_dict("records"),
        "by_separation": sep.to_dict("records"),
        "baselines": base.to_dict("records"),
        "min_group_for_a_claim": C.MIN_GROUP_DIMERS,
    }
    (OUT / "m2_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n",
                                         encoding="utf-8")
    print(f"\nwrote {OUT}/m2_summary.json and five CSVs")


if __name__ == "__main__":
    main()
