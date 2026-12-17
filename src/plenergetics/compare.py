"""Scoring AP-Net's predictions against the published SAPT0 labels.

The comparison is not just "what is the MAE". Two facts established in M1 shape what may be
claimed, and both are enforced here rather than left to the reader:

* **Novelty is confounded with interaction type.** Of the 23 dispersion-dominated S66 dimers, 0
  have their monomer pair in AP-Net's training data and 11 have neither monomer; of the 23
  hydrogen-bonded ones, 8 are pair-seen and 3 unseen. So an error that grows from `pair_seen` to
  `unseen` is also a move from hydrogen bonds to dispersion. Error is therefore reported by
  novelty *within* S66 category, and a cell too small to support a claim says so.
* **Component comparisons carry a systematic floor, and it differs per component.** The published
  labels and a local Psi4 run disagree in two independent ways: a pure exchange-induction
  partition, which leaves electrostatics + exchange + induction identical to 1e-6, and a
  single-signed dispersion offset. So exchange and induction have a floor around 0.03 while
  dispersion's is ten times smaller. One number cannot stand for all four.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sapt import COMPONENTS

#: Per-component systematic floor, in kcal/mol: the largest label-versus-Psi4 residual M3
#: measured over 28 recomputed rows, per component.
#:
#: An earlier version of this module used a single floor of 0.064 for every component. That
#: number is the *exchange* residual on one dimer (PentanePentane in M0), and applying it to
#: dispersion overstated dispersion's floor by 5x against the same dimer and 19x against M3's
#: median. It led M2 to report AP-Net's dispersion error as indistinguishable from label
#: ambiguity when it is in fact about 30x the dispersion residual. The two disagreements have
#: different causes and different sizes, so they get different floors.
COMPONENT_FLOOR_KCAL = {"elst": 0.017, "exch": 0.034, "ind": 0.037, "disp": 0.017}

#: What to use when a single number is unavoidable, e.g. for the total. The total's residual is
#: dispersion's, because the exchange-induction partition cancels inside it.
TOTAL_FLOOR_KCAL = 0.017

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
                     floors: dict[str, float] | None = None) -> pd.DataFrame:
    """Per-component error against that component's own measured floor.

    A component whose MAE sits below its floor cannot be told apart from the label disagreement
    and is not reported as an accurate prediction. Each component is compared against its own
    residual, because exchange and induction disagree by about 0.03 kcal/mol while dispersion
    disagrees by a tenth of that - comparing dispersion against the exchange figure is the
    mistake this signature exists to prevent.
    """
    floors = floors or COMPONENT_FLOOR_KCAL
    missing = [c for c in COMPONENTS if c not in floors]
    if missing:
        raise KeyError(f"no measured floor for {missing}; a shared fallback is what produced "
                       "the withdrawn M2 dispersion claim, so it is not offered")
    rows = []
    for c in COMPONENTS:
        e = frame[f"err_{c}"].to_numpy(float)
        mae = float(np.mean(np.abs(e)))
        floor = floors[c]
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
