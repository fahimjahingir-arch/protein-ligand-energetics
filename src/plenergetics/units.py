"""Energy units. SAPT0 is computed in hartree and reported in kcal/mol everywhere here."""
from __future__ import annotations

#: CODATA 2018 hartree -> kcal/mol (Eh = 4.3597447222071e-18 J; kcal = 4184 J).
HARTREE_KCAL = 627.5094740631
#: kcal/mol -> kJ/mol, for comparison with sources that publish SI units.
KCAL_KJ = 4.184


def hartree_to_kcal(value: float) -> float:
    return float(value) * HARTREE_KCAL


def kcal_to_hartree(value: float) -> float:
    return float(value) / HARTREE_KCAL
