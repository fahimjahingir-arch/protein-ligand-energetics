"""SAPT0 bookkeeping: the four components, their sum, and comparison against a reference.

SAPT0 decomposes an interaction energy into electrostatics, exchange, induction and
dispersion. The decomposition is exact by construction - the four components sum to the
total - which makes it a free internal check on any pipeline that produces them: if a parsed
or predicted total does not equal the sum of its parts, the numbers did not come from one
calculation, or a unit or sign was lost on the way.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from .units import HARTREE_KCAL

#: The component order used in every table and figure in this project.
COMPONENTS = ("elst", "exch", "ind", "disp")

#: Psi4 scalar-variable names for each component, and for the total.
PSI4_VARIABLES = {
    "elst": "SAPT ELST ENERGY",
    "exch": "SAPT EXCH ENERGY",
    "ind": "SAPT IND ENERGY",
    "disp": "SAPT DISP ENERGY",
    "total": "SAPT0 TOTAL ENERGY",
}


@dataclass(frozen=True)
class Sapt0:
    """One SAPT0 decomposition, in kcal/mol.

    ``total`` is stored as reported rather than recomputed, so that the two can be compared;
    :meth:`closure_error` is that comparison and is the check worth running on any new source.
    """

    elst: float
    exch: float
    ind: float
    disp: float
    total: float

    @classmethod
    def from_hartree(cls, **values: float) -> "Sapt0":
        return cls(**{k: float(v) * HARTREE_KCAL for k, v in values.items()})

    @property
    def component_sum(self) -> float:
        return float(self.elst + self.exch + self.ind + self.disp)

    def closure_error(self) -> float:
        """Reported total minus the sum of the four components, in kcal/mol."""
        return float(self.total - self.component_sum)

    def is_closed(self, tol: float = 1e-4) -> bool:
        return abs(self.closure_error()) <= tol

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def signs_are_physical(s: Sapt0) -> dict[str, bool]:
    """The sign each SAPT0 component must carry for a bound, closed-shell dimer.

    Electrostatics can be either sign in principle, so it is not checked. Exchange repulsion
    is positive; induction and dispersion are stabilising and therefore negative. A source
    that violates these has a sign-convention problem, which is the failure that silently
    survives a correlation check.
    """
    return {"exch_positive": s.exch > 0, "ind_negative": s.ind < 0, "disp_negative": s.disp < 0}


def compare(predicted: Sapt0, reference: Sapt0) -> dict[str, float]:
    """Signed errors per component and for the total, in kcal/mol (predicted - reference)."""
    out = {f"{c}_error": float(getattr(predicted, c) - getattr(reference, c))
           for c in COMPONENTS}
    out["total_error"] = float(predicted.total - reference.total)
    out["max_abs_component_error"] = max(abs(v) for k, v in out.items() if k != "total_error")
    return out


# --- which grouping convention produced a published set of components -------------------------
#
# SAPT0's four reported components are sums of individual terms, and which term lands in which
# component is a convention. The two that matter here are the exchange-quenching terms:
# EXCH-IND20,R may be reported inside induction or inside exchange, and EXCH-DISP20 inside
# dispersion or inside exchange. The delta-HF correction for higher-order induction may also be
# folded into induction or left out. Comparing a predicted component against a published one is
# meaningless until it is known which convention the published number uses - and the published
# numbers do not say.
#
# This is decidable from data rather than from documentation: each convention moves a specific,
# known amount of energy between components, so recomputing one dimer and scoring every
# convention against the published labels identifies it, provided the candidates are separated
# by more than the numerical noise.

#: Psi4 scalar-variable names for the individual terms a grouping is built from.
PSI4_TERMS = {
    "elst10": "SAPT ELST10,R ENERGY",
    "exch10": "SAPT EXCH10 ENERGY",
    "ind20": "SAPT IND20,R ENERGY",
    "exch_ind20": "SAPT EXCH-IND20,R ENERGY",
    "delta_hf": "SAPT HF(2) ENERGY",
    "disp20": "SAPT DISP20 ENERGY",
    "exch_disp20": "SAPT EXCH-DISP20 ENERGY",
}


def terms_from_psi4(variables: dict[str, float], *, already_kcal: bool = True) -> dict[str, float]:
    """Pull the individual SAPT terms out of Psi4's scalar variables."""
    missing = [n for n in PSI4_TERMS.values() if n not in variables]
    if missing:
        raise KeyError(f"Psi4 output is missing SAPT terms {missing}; "
                       "run the probe with --all-variables")
    scale = 1.0 if already_kcal else HARTREE_KCAL
    return {k: variables[n] * scale for k, n in PSI4_TERMS.items()}


#: Every grouping convention worth distinguishing, as a function of the individual terms. The
#: first is Psi4's own SAPT0 default; the rest are the plausible alternatives a different code
#: or paper might report.
def _grouped(elst: float, exch: float, ind: float, disp: float) -> Sapt0:
    """A grouping only redistributes terms, so its total is the sum of its own components."""
    return Sapt0(elst=elst, exch=exch, ind=ind, disp=disp, total=elst + exch + ind + disp)


CONVENTIONS = {
    "psi4_sapt0": lambda t: _grouped(
        t["elst10"], t["exch10"],
        t["ind20"] + t["exch_ind20"] + t["delta_hf"],
        t["disp20"] + t["exch_disp20"]),
    "exch_ind_in_exch": lambda t: _grouped(
        t["elst10"], t["exch10"] + t["exch_ind20"],
        t["ind20"] + t["delta_hf"],
        t["disp20"] + t["exch_disp20"]),
    "exch_disp_in_exch": lambda t: _grouped(
        t["elst10"], t["exch10"] + t["exch_disp20"],
        t["ind20"] + t["exch_ind20"] + t["delta_hf"],
        t["disp20"]),
    "no_delta_hf": lambda t: _grouped(
        t["elst10"], t["exch10"],
        t["ind20"] + t["exch_ind20"],
        t["disp20"] + t["exch_disp20"]),
}


def hf_total(terms: dict[str, float]) -> float:
    """Electrostatics + exchange + induction, which every convention here leaves unchanged.

    All four conventions only move energy *between* these three components, or in and out of
    dispersion for the exchange-dispersion case. Their sum is therefore the quantity two codes
    can be compared on without first agreeing a convention, and a disagreement in it is a real
    disagreement rather than a bookkeeping one.
    """
    return terms["elst10"] + terms["exch10"] + terms["ind20"] + terms["exch_ind20"] + terms["delta_hf"]


def identify_convention(terms: dict[str, float], published: Sapt0) -> dict:
    """Score every convention against published components and say which one they used.

    Returns the ranking, the separation between the best and the next, and whether that
    separation is large enough for the answer to mean anything. A convention is only
    *identified* when the runner-up is clearly worse; otherwise the honest answer is that this
    dimer cannot tell them apart.
    """
    scored = {}
    for name, build in CONVENTIONS.items():
        got = build(terms)
        deltas = {c: getattr(got, c) - getattr(published, c) for c in COMPONENTS}
        scored[name] = {"deltas": deltas,
                        "max_abs_delta": max(abs(v) for v in deltas.values())}
    order = sorted(scored, key=lambda n: scored[n]["max_abs_delta"])
    best, runner_up = order[0], order[1]
    best_err = scored[best]["max_abs_delta"]
    next_err = scored[runner_up]["max_abs_delta"]
    return {
        "scored": scored,
        "ranking": order,
        "best": best,
        "best_max_abs_delta": best_err,
        "runner_up": runner_up,
        "runner_up_max_abs_delta": next_err,
        "separation_ratio": (next_err / best_err) if best_err else float("inf"),
        "identified": best_err > 0 and next_err / best_err >= 10,
        "hf_total_local": hf_total(terms),
        "hf_total_published": published.elst + published.exch + published.ind,
        "terms_kcal": dict(terms),
        # The smallest amount any regrouping here would move. If the best convention's residual
        # is well under this, the residual cannot be a regrouping at all - it is numerical.
        "smallest_regrouping_kcal": min(abs(terms["exch_ind20"]), abs(terms["exch_disp20"]),
                                        abs(terms["delta_hf"])),
    }
