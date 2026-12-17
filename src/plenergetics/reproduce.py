"""M3: recompute a chosen subset of published S66x8 labels with Psi4, and read the residuals.

M2 made two claims that lean on the labels being right where it matters: AP-Net misses the
three unseen hydrogen-bonded dimers by ~48% of their interaction energy, and its dispersion
error "sits on the label floor". Both were measured against published references that M0 and
M1 had reproduced on only three dimers. This module decides which rows to recompute, predicts
what that costs, and turns the recomputation into per-row and per-cell residuals that can be
set against AP-Net's error on exactly the same rows.

Everything here is pure: the Psi4 runs happen in a separate interpreter inside WSL and are read
back as JSON, so selection and scoring are testable without a quantum-chemistry install.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .sapt import COMPONENTS, CONVENTIONS, Sapt0, identify_convention, terms_from_psi4

#: The eight S66x8 separations, in the order the dataset stores them within a dimer.
SEPARATION_LABELS = ("090", "095", "100", "105", "110", "125", "150", "200")


@dataclass(frozen=True)
class Stratum:
    """One group of dimers recomputed for one reason, at a fixed set of separations."""

    name: str
    reason: str
    dimers: tuple[str, ...]
    separations: tuple[str, ...]


def strata_from_config(cfg: list[dict]) -> list[Stratum]:
    out = []
    for s in cfg:
        seps = tuple(str(x).zfill(3) for x in s["separations"])
        bad = [x for x in seps if x not in SEPARATION_LABELS]
        if bad:
            raise ValueError(f"stratum {s['name']}: unknown separation labels {bad}")
        out.append(Stratum(s["name"], s["reason"], tuple(s["dimers"]), seps))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate stratum names: {names}")
    return out


def select_rows(table: pd.DataFrame, strata: list[Stratum]) -> pd.DataFrame:
    """The subset to recompute, with the dataset row each entry must be exported from.

    ``table`` is the curated S66x8 table, whose positional index *is* the row in AP-Net's
    pickle (M2 proved that alignment to 7e-15). The row number is carried explicitly so the
    export can be checked against it rather than trusted. A dimer named in two strata, or a
    name the table does not contain, is an error: either would silently change what a cell
    summary means.
    """
    t = table.reset_index(drop=True).copy()
    t["row"] = np.arange(len(t))
    t["separation_label"] = t["separation_label"].astype(str).str.zfill(3)
    seen: dict[str, str] = {}
    parts = []
    for s in strata:
        for d in s.dimers:
            if d in seen:
                raise ValueError(f"dimer {d} is in both {seen[d]} and {s.name}")
            seen[d] = s.name
            if d not in set(t["dimer_name"]):
                raise KeyError(f"dimer {d} is not in the curated table")
        pick = t[t["dimer_name"].isin(s.dimers) & t["separation_label"].isin(s.separations)]
        expected = len(s.dimers) * len(s.separations)
        if len(pick) != expected:
            raise ValueError(f"stratum {s.name}: expected {expected} rows, found {len(pick)}")
        parts.append(pick.assign(stratum=s.name))
    out = pd.concat(parts, ignore_index=True)
    out["n_atoms"] = out["n_atoms_a"] + out["n_atoms_b"]
    return out


def fit_cost_model(n_atoms: list[int], seconds: list[float]) -> dict:
    """A power law, seconds = a * n_atoms**p, fitted in log space to measured runs.

    Crude on purpose: atom count stands in for basis-set size, which is what SAPT0 cost really
    follows, and three points pin it only loosely. It exists to size a run before starting it,
    and its prediction is compared against the measured wall clock afterwards.
    """
    if len(n_atoms) < 2:
        raise ValueError("need at least two timings to fit a cost model")
    x = np.log(np.asarray(n_atoms, dtype=float))
    y = np.log(np.asarray(seconds, dtype=float))
    p, log_a = np.polyfit(x, y, 1)
    return {"a": float(math.exp(log_a)), "p": float(p), "n_points": len(n_atoms)}


def predict_seconds(model: dict, n_atoms) -> np.ndarray:
    return model["a"] * np.asarray(n_atoms, dtype=float) ** model["p"]


_NBF = re.compile(r"Number of basis functions:\s+(\d+)")


def basis_functions(out_file: Path) -> int | None:
    """The dimer-centred basis size from a Psi4 output file: the first count it reports,
    which belongs to the dimer SCF. SAPT0 cost follows this, not the atom count."""
    out_file = Path(out_file)
    if not out_file.exists():
        return None
    m = _NBF.search(out_file.read_text(encoding="utf-8", errors="replace"))
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------- scoring

def score_row(local_all_kcal: dict[str, float], label: dict[str, float]) -> dict:
    """Local-minus-published residuals for one recomputed row.

    Components are compared under Psi4's own grouping, which M1 established the labels use.
    That establishment rested on one dimer, so every row re-runs the convention discrimination
    too: if any row picks a different convention, the M1 finding does not generalise and the
    component residuals below are not comparable.
    """
    published = Sapt0(**{k: label[k] for k in (*COMPONENTS, "total")})
    terms = terms_from_psi4(local_all_kcal)
    local = CONVENTIONS["psi4_sapt0"](terms)
    conv = identify_convention(terms, published)
    out = {f"res_{c}": float(getattr(local, c) - getattr(published, c)) for c in COMPONENTS}
    out["res_total"] = float(local.total - published.total)
    out["res_hf"] = float((local.elst + local.exch + local.ind)
                          - (published.elst + published.exch + published.ind))
    out["res_max_component"] = max(abs(out[f"res_{c}"]) for c in COMPONENTS)
    out["best_convention"] = conv["best"]
    out["convention_identified"] = bool(conv["identified"])
    out["convention_separation_ratio"] = float(conv["separation_ratio"])
    out["smallest_regrouping_kcal"] = float(conv["smallest_regrouping_kcal"])
    for c in COMPONENTS:
        out[f"local_{c}"] = float(getattr(local, c))
    out["local_total"] = float(local.total)
    return out


def apnet_vs_floor(rows: pd.DataFrame) -> pd.DataFrame:
    """AP-Net's error beside the reproduction residual on the same row, per component.

    The ratio |AP-Net error| / |residual| says how many times larger the model's miss is than
    the disagreement between two SAPT0 implementations on the same geometry. A ratio near 1
    means the label cannot tell the model's error from its own ambiguity on that row; a large
    ratio means the label is sharp enough for the error to be the model's. Residuals are
    floored at 1e-4 kcal/mol so one near-exact reproduction does not produce an infinite ratio
    - that floor is reported so it is not mistaken for a measurement.
    """
    out = []
    for c in (*COMPONENTS, "total"):
        res = rows[f"res_{c}"].abs()
        err = rows[f"err_{c}"].abs()
        out.append(pd.DataFrame({
            "row": rows["row"], "dimer_name": rows["dimer_name"], "stratum": rows["stratum"],
            "separation_label": rows["separation_label"], "component": c,
            "abs_residual": res, "abs_apnet_error": err,
            "ratio": err / res.clip(lower=1e-4), "residual_floored": res < 1e-4,
        }))
    return pd.concat(out, ignore_index=True)


def summarise(rows: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per-group residual summary: count, median and max |residual| for every component,
    and AP-Net's MAE on the same rows for comparison."""
    recs = []
    for key, g in rows.groupby(by, sort=False):
        rec = {by: key, "n_rows": len(g), "n_dimers": g["dimer_name"].nunique()}
        for c in (*COMPONENTS, "total"):
            r = g[f"res_{c}"].abs()
            rec[f"median_abs_res_{c}"] = float(r.median())
            rec[f"max_abs_res_{c}"] = float(r.max())
            rec[f"apnet_mae_{c}"] = float(g[f"err_{c}"].abs().mean())
        recs.append(rec)
    return pd.DataFrame(recs)
