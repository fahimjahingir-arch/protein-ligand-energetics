"""SAPT0 bookkeeping: closure, signs, unit conversion and comparison."""
from __future__ import annotations

import pytest

from plenergetics.sapt import Sapt0, compare, signs_are_physical
from plenergetics.units import HARTREE_KCAL, hartree_to_kcal, kcal_to_hartree


# The water dimer computed in this project's own gate run (results/m0/raw).
WATER = Sapt0(elst=-8.8336, exch=7.1320, ind=-2.1098, disp=-1.2733, total=-5.0847)


class TestUnits:
    def test_round_trip(self):
        assert kcal_to_hartree(hartree_to_kcal(0.25)) == pytest.approx(0.25)

    def test_known_conversion(self):
        # 1 hartree is 627.5 kcal/mol; a wrong constant is the classic silent error here.
        assert hartree_to_kcal(1.0) == pytest.approx(627.5094740631, abs=1e-6)
        assert hartree_to_kcal(-0.008) == pytest.approx(-5.0201, abs=1e-3)


class TestClosure:
    def test_components_sum_to_total(self):
        assert WATER.is_closed(tol=1e-3)
        assert WATER.closure_error() == pytest.approx(0.0, abs=1e-3)

    def test_a_dropped_component_is_caught(self):
        broken = Sapt0(elst=-8.8336, exch=7.1320, ind=-2.1098, disp=0.0, total=-5.0847)
        assert not broken.is_closed()
        assert broken.closure_error() == pytest.approx(-1.2733, abs=1e-3)

    def test_from_hartree_converts_every_field(self):
        s = Sapt0.from_hartree(elst=-0.01, exch=0.008, ind=-0.002, disp=-0.001, total=-0.005)
        assert s.elst == pytest.approx(-0.01 * HARTREE_KCAL)
        assert s.is_closed(tol=1e-9)


class TestSigns:
    def test_physical_dimer_passes(self):
        assert all(signs_are_physical(WATER).values())

    def test_flipped_convention_is_caught(self):
        flipped = Sapt0(elst=8.8336, exch=-7.1320, ind=2.1098, disp=1.2733, total=5.0847)
        s = signs_are_physical(flipped)
        assert not s["exch_positive"] and not s["ind_negative"] and not s["disp_negative"]
        # A sign flip preserves closure, which is why signs are checked separately.
        assert flipped.is_closed(tol=1e-3)


class TestCompare:
    def test_zero_error_against_itself(self):
        d = compare(WATER, WATER)
        assert d["total_error"] == 0.0
        assert d["max_abs_component_error"] == 0.0

    def test_errors_are_signed_and_per_component(self):
        other = Sapt0(elst=-8.0336, exch=7.1320, ind=-2.1098, disp=-1.2733, total=-4.2847)
        d = compare(WATER, other)
        assert d["elst_error"] == pytest.approx(-0.8, abs=1e-6)
        assert d["exch_error"] == 0.0
        assert d["total_error"] == pytest.approx(-0.8, abs=1e-6)
        assert d["max_abs_component_error"] == pytest.approx(0.8, abs=1e-6)
