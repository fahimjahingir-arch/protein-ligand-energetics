"""The curated S66x8 table: units, separation labels, closure, and identity from the graph."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plenergetics import curate as C

# A water molecule and a methane, in bohr-free angstrom coordinates. Geometry only has to be
# chemically sane here: these tests are about bookkeeping, not about energies.
WATER_Z = np.array([8, 1, 1])
WATER_R = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
ETHENE_Z = np.array([6, 6, 1, 1, 1, 1])
ETHENE_R = np.array([[0.0, 0.0, 0.0], [1.33, 0.0, 0.0], [-0.57, 0.92, 0.0],
                     [-0.57, -0.92, 0.0], [1.90, 0.92, 0.0], [1.90, -0.92, 0.0]])


def frame(names=("WaterEthene",), separations=("090", "100", "200"),
          za=WATER_Z, ra=WATER_R, zb=ETHENE_Z, rb=ETHENE_R) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(names, start=1):
        for sep in separations:
            rows.append({
                "dimer_name": name, "dimer_ind": i, "separation": sep,
                "ZA": za, "RA": ra, "ZB": zb, "RB": rb,
                "keyA": "kA", "keyB": "kB",
                "Elst": -5.0, "Exch": 4.0, "Ind": -1.0, "Disp": -2.0, "Total": -4.0,
            })
    return pd.DataFrame(rows)


def novelty(names=("WaterEthene",), cls="both_monomers_seen"):
    return {n: cls for n in names}


class TestSeparationLabels:
    @pytest.mark.parametrize("label,value", [("090", 0.90), ("100", 1.00), ("200", 2.00)])
    def test_known_labels_map_to_their_multiple(self, label, value):
        assert C.separation_multiple(label) == value

    def test_all_eight_s66x8_separations_are_covered(self):
        assert len(C.SEPARATION_MULTIPLE) == 8
        assert min(C.SEPARATION_MULTIPLE.values()) == 0.90
        assert max(C.SEPARATION_MULTIPLE.values()) == 2.00

    def test_an_unknown_label_raises_rather_than_guessing(self):
        """A silent fallback here would put a made-up distance on a real row."""
        with pytest.raises(KeyError, match="not an S66x8 separation"):
            C.separation_multiple("115")

    def test_an_unpaddable_numeric_label_raises(self):
        """'90' is not how S66x8 spells 0.90, and quietly accepting it would mislabel a row."""
        with pytest.raises(KeyError):
            C.separation_multiple(90)


class TestCuratedTable:
    def test_labels_carry_their_unit_in_the_column_name(self):
        t = C.curate(frame(), novelty())
        assert {"total_kcal", "elst_kcal", "exch_kcal", "ind_kcal", "disp_kcal"} <= set(t.columns)
        assert not {"Total", "Elst"} & set(t.columns)

    def test_missing_label_columns_raise_and_say_why(self):
        bad = frame().drop(columns=["Elst"])
        with pytest.raises(KeyError, match="capitalises"):
            C.curate(bad, novelty())

    def test_identity_comes_from_the_graph_not_the_name(self):
        """Slot A holds water here while the name says Methane first; the formula must follow
        the geometry, which is the NeopentanePentane case in miniature."""
        f = frame(names=("EtheneWater",))
        t = C.curate(f, novelty(("EtheneWater",)))
        assert t["formula_a"].iloc[0] == "H2O"
        assert t["formula_b"].iloc[0] == "C2H4"
        assert t["name_part_a"].iloc[0] == "Ethene"

    def test_the_name_is_kept_beside_the_graph_so_a_mismatch_stays_visible(self):
        t = C.curate(frame(), novelty())
        assert {"name_part_a", "name_part_b", "graph_key_a", "graph_key_b"} <= set(t.columns)

    def test_rows_sort_by_dimer_then_separation(self):
        t = C.curate(frame(separations=("200", "090", "100")), novelty())
        assert list(t["separation_multiple"]) == [0.90, 1.00, 2.00]

    def test_s66_category_follows_the_dimer_index(self):
        names = tuple(f"WaterEthene{i}" for i in range(1, 60))
        f = frame(names=names, separations=("100",))
        t = C.curate(f, novelty(names))
        got = dict(zip(t["dimer_ind"], t["s66_category"]))
        assert got[1] == "hbond" and got[23] == "hbond"
        assert got[24] == "dispersion" and got[46] == "dispersion"
        assert got[47] == "mixed"

    def test_novelty_is_carried_over_not_recomputed(self):
        t = C.curate(frame(), novelty(cls="unseen"))
        assert set(t["novelty"]) == {"unseen"}

    def test_a_dimer_with_no_novelty_class_raises(self):
        """Dropping such a row silently would shrink the evaluation set without saying so."""
        with pytest.raises(KeyError, match="no novelty class"):
            C.curate(frame(), {})


class TestClosure:
    def test_exact_decomposition_closes_at_zero(self):
        t = C.curate(frame(), novelty())
        assert t["closure_error_kcal"].abs().max() == 0.0

    def test_a_broken_decomposition_is_reported_not_corrected(self):
        f = frame()
        f.loc[0, "Total"] = -3.0                   # components still sum to -4.0
        t = C.curate(f, novelty())
        assert t["closure_error_kcal"].abs().max() == pytest.approx(1.0)
        assert C.audit(t)["closure_within_tolerance"] is False


class TestAudit:
    def test_counts_match_the_table(self):
        names = ("WaterEthene", "WaterUracil")
        t = C.curate(frame(names=names), novelty(names))
        a = C.audit(t)
        assert a["n_rows"] == 6 and a["n_dimers"] == 2
        assert a["separations_per_dimer"] == [3]
        assert a["n_missing_labels"] == 0

    def test_reversed_order_is_carried_in_not_guessed(self):
        """The flag comes from the overlap step, which holds the name-to-graph-key map.

        Guessing it here from the name's spelling flagged seven dimers against a true count of
        one, so the column is passed in rather than derived.
        """
        t = C.curate(frame(), novelty(), name_order_reversed=("WaterEthene",))
        assert t["name_order_reversed"].all()
        assert C.audit(t)["dimers_with_name_order_reversed"] == ["WaterEthene"]

    def test_nothing_is_flagged_when_nothing_is_passed(self):
        t = C.curate(frame(), novelty())
        assert not t["name_order_reversed"].any()
        assert C.audit(t)["dimers_with_name_order_reversed"] == []

    def test_a_name_the_parser_cannot_split_leaves_the_row_intact(self):
        """The name is advisory; an unknown one must blank its own columns, not fail the table."""
        t = C.curate(frame(names=("ZZZUnknown",)), novelty(("ZZZUnknown",)))
        assert t["name_part_a"].iloc[0] == "" and t["formula_a"].iloc[0] == "H2O"
