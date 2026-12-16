"""The curated S66x8 evaluation table: one row per dimer and separation, with its provenance.

Everything downstream of M1 reads this table rather than the AP-Net pickle, so the decisions
that are easy to get wrong happen once, here, and are tested:

* **Monomer identity comes from the bond graph, never from the dimer's name.** The S66 names are
  written monomer-A-then-B by convention, but at least one is stored the other way round:
  ``NeopentanePentane`` holds pentane in the A slot. Reading identity from the name would
  mislabel which monomer is novel, and novelty is the axis this project reports against.
* **Separation is kept twice** - as the raw S66x8 label and as the multiple of the equilibrium
  distance it denotes - because the label is a zero-padded string ('090') that sorts correctly
  only by accident.
* **Labels carry their unit in the column name.** The pickle's columns are bare, and SAPT0
  components arrive in kcal/mol here but in hartree from Psi4; a silent factor of 627 is the
  single most likely way this project could produce a wrong number.
"""
from __future__ import annotations

import pandas as pd

from . import overlap as ov

#: The S66x8 separations, as the pickle labels them, and what each one means. S66x8 samples each
#: S66 dimer at these multiples of its equilibrium centre-of-mass separation (Rezac 2011).
SEPARATION_MULTIPLE = {"090": 0.90, "095": 0.95, "100": 1.00, "105": 1.05,
                       "110": 1.10, "125": 1.25, "150": 1.50, "200": 2.00}

#: Label columns as the AP-Net pickle spells them, mapped to the names used here. The pickle
#: capitalises these, unlike the repository's own README - M0 found that the hard way.
LABEL_COLUMNS = {"Total": "total_kcal", "Elst": "elst_kcal", "Exch": "exch_kcal",
                 "Ind": "ind_kcal", "Disp": "disp_kcal"}

#: How far the four components may miss the total before the row is called inconsistent. The
#: decomposition is exact by construction, so this is a float-noise tolerance, not a physics one.
CLOSURE_TOL_KCAL = 1e-6


def separation_multiple(label) -> float:
    """'090' -> 0.90. Raises on a label S66x8 does not use, rather than guessing a number."""
    key = str(label).strip()
    if key not in SEPARATION_MULTIPLE:
        raise KeyError(f"not an S66x8 separation label: {label!r}; "
                       f"expected one of {sorted(SEPARATION_MULTIPLE)}")
    return SEPARATION_MULTIPLE[key]


def _split_or_blank(name: str) -> tuple[str, str]:
    """The name's two monomer parts, or blanks if it cannot be split.

    The name is a cross-check here, not the source of identity, so a name this repository does
    not know how to parse must leave the row intact rather than fail the whole table. The graph
    columns beside it are what downstream work reads.
    """
    try:
        return ov.split_dimer_name(str(name))
    except ValueError:
        return "", ""

def closure_error(frame: pd.DataFrame) -> pd.Series:
    """Total minus the sum of its four components, per row, in kcal/mol."""
    parts = frame[["elst_kcal", "exch_kcal", "ind_kcal", "disp_kcal"]].sum(axis=1)
    return frame["total_kcal"] - parts


def curate(s66: pd.DataFrame, novelty_by_dimer: dict[str, str],
           name_order_reversed: tuple[str, ...] = ()) -> pd.DataFrame:
    """Build the evaluation table from the keyed S66x8 frame.

    ``s66`` is the pickle as :func:`run_m1_overlap.keyed` leaves it - geometry columns plus the
    bond-graph keys. ``novelty_by_dimer`` maps a dimer name to its novelty class, carried over
    from the overlap check rather than recomputed, so the two results cannot disagree.
    """
    missing = set(LABEL_COLUMNS) - set(s66.columns)
    if missing:
        raise KeyError(f"the S66x8 frame is missing label columns {sorted(missing)}; "
                       "the pickle capitalises them (Elst/Exch/Ind/Disp), unlike the README")

    out = pd.DataFrame(index=s66.index)
    out["dimer_name"] = s66["dimer_name"].astype(str)
    out["dimer_ind"] = [int(i) for i in s66["dimer_ind"]]
    bad = sorted({i for i in out["dimer_ind"] if not 1 <= i <= 66})
    if bad:
        raise ValueError(f"dimer_ind outside S66's 1-66: {bad[:5]}")
    out["s66_category"] = [ov.s66_category(i) for i in out["dimer_ind"]]
    out["separation_label"] = s66["separation"].astype(str)
    out["separation_multiple"] = [separation_multiple(s) for s in out["separation_label"]]

    # Identity from the graph. The name is kept beside it so a mismatch stays visible instead of
    # being silently overwritten by whichever source was trusted last.
    out["formula_a"] = [ov.formula(z) for z in s66["ZA"]]
    out["formula_b"] = [ov.formula(z) for z in s66["ZB"]]
    out["n_atoms_a"] = [len(z) for z in s66["ZA"]]
    out["n_atoms_b"] = [len(z) for z in s66["ZB"]]
    out["graph_key_a"] = s66["keyA"].astype(str)
    out["graph_key_b"] = s66["keyB"].astype(str)
    named = [_split_or_blank(n) for n in out["dimer_name"]]
    out["name_part_a"] = [a for a, _ in named]
    out["name_part_b"] = [b for _, b in named]

    for src, dst in LABEL_COLUMNS.items():
        out[dst] = s66[src].astype(float)
    out["closure_error_kcal"] = closure_error(out)

    out["name_order_reversed"] = out["dimer_name"].isin(set(name_order_reversed))
    out["novelty"] = out["dimer_name"].map(novelty_by_dimer)
    if out["novelty"].isna().any():
        unmapped = sorted(out.loc[out["novelty"].isna(), "dimer_name"].unique())
        raise KeyError(f"no novelty class for {len(unmapped)} dimers, e.g. {unmapped[:3]}")

    return out.sort_values(["dimer_ind", "separation_multiple"]).reset_index(drop=True)


def audit(table: pd.DataFrame) -> dict:
    """What a reader should be able to check about the table without re-reading the pickle."""
    per_dimer = table.groupby("dimer_name")
    return {
        "n_rows": int(len(table)),
        "n_dimers": int(table["dimer_name"].nunique()),
        "separations_per_dimer": sorted(per_dimer.size().unique().tolist()),
        "dimers_per_category": table.drop_duplicates("dimer_name")["s66_category"]
                                    .value_counts().to_dict(),
        "dimers_per_novelty": table.drop_duplicates("dimer_name")["novelty"]
                                   .value_counts().to_dict(),
        "max_abs_closure_error_kcal": float(table["closure_error_kcal"].abs().max()),
        "closure_within_tolerance": bool(table["closure_error_kcal"].abs().max() < CLOSURE_TOL_KCAL),
        "n_missing_labels": int(table[list(LABEL_COLUMNS.values())].isna().sum().sum()),
        "dimers_with_name_order_reversed": sorted(
            table.loc[table["name_order_reversed"], "dimer_name"].unique().tolist()),
        "total_kcal_range": [float(table["total_kcal"].min()), float(table["total_kcal"].max())],
    }
