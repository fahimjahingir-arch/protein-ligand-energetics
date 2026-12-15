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
