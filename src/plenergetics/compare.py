"""Scoring AP-Net's predictions against the published SAPT0 labels.

The comparison is not just "what is the MAE". Two facts established in M1 shape what may be
claimed, and both are enforced here rather than left to the reader:

* **Novelty is confounded with interaction type.** Of the 23 dispersion-dominated S66 dimers, 0
  have their monomer pair in AP-Net's training data and 11 have neither monomer; of the 23
  hydrogen-bonded ones, 8 are pair-seen and 3 unseen. So an error that grows from `pair_seen` to
  `unseen` is also a move from hydrogen bonds to dispersion. Error is therefore reported by
  novelty *within* S66 category, and a cell too small to support a claim says so.
* **Component comparisons carry a systematic floor.** The published labels and a local Psi4 run
  partition the same Hartree-Fock interaction energy slightly differently - up to 0.064 kcal/mol
  on the largest dimer measured. A component difference below that floor is not a finding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sapt import COMPONENTS

#: Per-component systematic floor, in kcal/mol: the largest label-versus-Psi4 partition
#: difference M0 measured (PentanePentane, 34 atoms). Component claims below this are noise.
COMPONENT_FLOOR_KCAL = 0.064

#: A group with fewer *dimers* than this cannot support a claim about its mean error. The count
#: that matters is dimers, not rows: the eight separations of one dimer are the same chemistry
#: sampled at eight distances, so they are not independent evidence about generalisation. A cell
#: holding 24 rows may hold only 3 dimers.
MIN_GROUP_DIMERS = 4

NOVELTY_ORDER = ("pair_seen", "both_monomers_seen", "one_monomer_seen", "unseen")
CATEGORY_ORDER = ("hbond", "dispersion", "mixed")


def errors(predicted: pd.DataFrame, labels: pd.DataFrame, *,
           components=("total", *COMPONENTS)) -> pd.DataFrame:
    """Signed error per row and component, aligned on the row index both frames share.

    Alignment is by position after an explicit length check rather than by merge: the AP-Net
    arrays carry no dimer identity at all, only row order, so a merge key would have to be
    invented and an invented key is how a silent misalignment happens.
    """
    if len(predicted) != len(labels):
        raise ValueError(f"predicted has {len(predicted)} rows and labels {len(labels)}; "
                         "AP-Net's arrays carry no identity, so only equal lengths can align")
    out = labels.reset_index(drop=True).copy()
    pred = predicted.reset_index(drop=True)
    for c in components:
        if c not in pred.columns:
            continue
        out[f"pred_{c}"] = pred[c].to_numpy(float)
        out[f"err_{c}"] = out[f"pred_{c}"] - out[f"{c}_kcal"].to_numpy(float)
    return out


def summarise(frame: pd.DataFrame, by: list[str], component: str = "total") -> pd.DataFrame:
    """Error per group: absolute, relative to interaction strength, and the dimer count.

    Two columns exist because absolute error alone is misleading here. It tracks interaction
    strength - the strongest hydrogen bonds are ten times the size of the weakest dispersion
    complexes - so a group of strong interactions looks worse than a group of weak ones even
    when the model is doing equally well on both. ``mae_over_strength`` divides by the mean
    absolute label, which is what a claim about generalisation has to rest on.
    """
    col = f"err_{component}"
    label_col = f"{component}_kcal"
    g = frame.groupby(by, dropna=False)
    out = pd.DataFrame({
        "n_rows": g.size(),
        "n_dimers": g["dimer_name"].nunique(),
        "mae": g[col].apply(lambda s: float(np.mean(np.abs(s)))),
        "bias": g[col].mean(),
        "rmse": g[col].apply(lambda s: float(np.sqrt(np.mean(np.square(s))))),
        "max_abs": g[col].apply(lambda s: float(np.max(np.abs(s)))),
        "mean_abs_label": g[label_col].apply(lambda s: float(np.mean(np.abs(s)))),
    }).reset_index()
    out["mae_over_strength"] = out["mae"] / out["mean_abs_label"]
    out["too_small_to_claim"] = out["n_dimers"] < MIN_GROUP_DIMERS
    return out


def by_novelty_within_category(frame: pd.DataFrame, component: str = "total") -> pd.DataFrame:
    """The breakdown the confound forces: novelty class inside each S66 category.

    Reporting novelty alone would attribute to novelty an effect that is partly interaction type,
    because the two are not crossed in this benchmark - dispersion has no pair-seen dimers at all.
    """
    out = summarise(frame, ["s66_category", "novelty"], component)
    out["s66_category"] = pd.Categorical(out["s66_category"], CATEGORY_ORDER, ordered=True)
    out["novelty"] = pd.Categorical(out["novelty"], NOVELTY_ORDER, ordered=True)
    return out.sort_values(["s66_category", "novelty"]).reset_index(drop=True)


def component_claims(frame: pd.DataFrame,
                     floor: float = COMPONENT_FLOOR_KCAL) -> pd.DataFrame:
    """Per-component error, and whether it clears the systematic floor from M1.

    A component whose MAE sits below the floor is reported as indistinguishable from the
    label-partition difference rather than as an accurate prediction: the two cannot be told
    apart with these labels.
    """
    rows = []
    for c in COMPONENTS:
        e = frame[f"err_{c}"].to_numpy(float)
        mae = float(np.mean(np.abs(e)))
        rows.append({"component": c, "n": len(e), "mae": mae, "bias": float(np.mean(e)),
                     "rmse": float(np.sqrt(np.mean(np.square(e)))),
                     "floor_kcal": floor,
                     "clears_floor": mae > floor,
                     "multiple_of_floor": mae / floor if floor else float("inf")})
    return pd.DataFrame(rows)


def closure(frame: pd.DataFrame, tol: float = 1e-6) -> dict:
    """Do the predicted components sum to the predicted total?

    AP-Net predicts each component with a separate ensemble and forms the total by adding them,
    so this must hold exactly. It is a check on the loading and alignment code, not on the model.
    """
    parts = sum(frame[f"pred_{c}"].to_numpy(float) for c in COMPONENTS)
    resid = frame["pred_total"].to_numpy(float) - parts
    return {"max_abs_residual": float(np.max(np.abs(resid))),
            "closed": bool(np.max(np.abs(resid)) < tol)}
