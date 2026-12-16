"""Which SAPT0 grouping convention a published set of components used.

The question is real: exchange-induction may be reported inside induction or inside exchange,
and comparing a predicted component against a published one means nothing until it is known
which. These tests use synthetic terms with round numbers so each convention's arithmetic is
checkable by eye, plus one test against the committed Psi4 run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from plenergetics import sapt

#: Round numbers, chosen so every grouping below can be verified mentally.
TERMS = {"elst10": -10.0, "exch10": 8.0, "ind20": -4.0, "exch_ind20": 3.0,
         "delta_hf": -1.0, "disp20": -2.0, "exch_disp20": 0.5}


class TestConventions:
    def test_psi4_default_puts_exchange_induction_in_induction(self):
        s = sapt.CONVENTIONS["psi4_sapt0"](TERMS)
        assert (s.elst, s.exch) == (-10.0, 8.0)
        assert s.ind == pytest.approx(-4.0 + 3.0 - 1.0)
        assert s.disp == pytest.approx(-2.0 + 0.5)

    def test_the_alternative_puts_it_in_exchange(self):
        s = sapt.CONVENTIONS["exch_ind_in_exch"](TERMS)
        assert s.exch == pytest.approx(8.0 + 3.0)
        assert s.ind == pytest.approx(-4.0 - 1.0)

    def test_dropping_delta_hf_changes_only_induction(self):
        a = sapt.CONVENTIONS["psi4_sapt0"](TERMS)
        b = sapt.CONVENTIONS["no_delta_hf"](TERMS)
        assert (b.elst, b.exch, b.disp) == (a.elst, a.exch, a.disp)
        assert b.ind - a.ind == pytest.approx(1.0)

    @pytest.mark.parametrize("name", sorted(sapt.CONVENTIONS))
    def test_every_convention_closes(self, name):
        """A grouping redistributes terms; it must never create or destroy energy."""
        assert sapt.CONVENTIONS[name](TERMS).is_closed()

    def test_every_convention_except_the_dispersion_one_preserves_the_hf_total(self):
        """elst+exch+ind is what two codes can compare without agreeing a convention first."""
        expected = sapt.hf_total(TERMS)
        for name in ("psi4_sapt0", "exch_ind_in_exch"):
            s = sapt.CONVENTIONS[name](TERMS)
            assert s.elst + s.exch + s.ind == pytest.approx(expected)


class TestIdentification:
    def build(self, name):
        s = sapt.CONVENTIONS[name](TERMS)
        return sapt.Sapt0(elst=s.elst, exch=s.exch, ind=s.ind, disp=s.disp, total=s.total)

    @pytest.mark.parametrize("name", sorted(sapt.CONVENTIONS))
    def test_a_convention_identifies_itself_exactly(self, name):
        r = sapt.identify_convention(TERMS, self.build(name))
        assert r["best"] == name
        assert r["best_max_abs_delta"] == pytest.approx(0.0, abs=1e-12)

    def test_near_identical_candidates_are_not_called_identified(self):
        """With a vanishing exchange-induction term two conventions coincide, and saying which
        one was used would be a guess. The result must admit that rather than pick one."""
        flat = {**TERMS, "exch_ind20": 0.0, "exch_disp20": 0.0, "delta_hf": 0.0}
        published = sapt.CONVENTIONS["psi4_sapt0"](flat)
        r = sapt.identify_convention(flat, published)
        assert r["identified"] is False

    def test_missing_terms_say_how_to_get_them(self):
        with pytest.raises(KeyError, match="--all-variables"):
            sapt.terms_from_psi4({"SAPT ELST10,R ENERGY": 1.0})

    def test_hartree_input_is_converted(self):
        variables = {n: 1.0 for n in sapt.PSI4_TERMS.values()}
        got = sapt.terms_from_psi4(variables, already_kcal=False)
        assert got["elst10"] == pytest.approx(627.5094740631)


class TestAgainstTheCommittedRun:
    """The real answer, pinned: the published S66x8 labels use Psi4's own SAPT0 convention."""

    def result(self):
        raw = Path("results/m1/raw/psi4_allvars_s66x8_0.json")
        labels = Path("results/m0/raw/export_s66x8_0.json")
        if not (raw.exists() and labels.exists()):
            pytest.skip("committed Psi4 run not present")
        terms = sapt.terms_from_psi4(json.loads(raw.read_text(encoding="utf-8"))["all_kcal_mol"])
        lab = json.loads(labels.read_text(encoding="utf-8"))["label_kcal_mol"]
        published = sapt.Sapt0(**{k: lab[k] for k in (*sapt.COMPONENTS, "total")})
        return sapt.identify_convention(terms, published)

    def test_the_published_labels_use_psi4s_own_grouping(self):
        r = self.result()
        assert r["best"] == "psi4_sapt0"
        assert r["identified"] is True

    def test_the_runner_up_is_far_worse(self):
        """0.015 against 0.54 kcal/mol: the answer does not hinge on a close call."""
        r = self.result()
        assert r["separation_ratio"] > 20

    def test_the_residual_is_too_small_to_be_a_regrouping(self):
        """The argument the conclusion rests on, as an assertion rather than a remark.

        The smallest term any of these conventions moves is 0.54 kcal/mol on this dimer. The
        best convention's residual is 0.015. A residual an order of magnitude below the
        smallest possible regrouping cannot itself be a regrouping.
        """
        r = self.result()
        assert r["best_max_abs_delta"] < 0.02
        assert r["smallest_regrouping_kcal"] > 0.5
        assert r["best_max_abs_delta"] < r["smallest_regrouping_kcal"] / 10

    def test_both_codes_agree_on_the_hf_total(self):
        """The constraint that makes the conclusion safe: elst+exch+ind match to 1e-7."""
        r = self.result()
        assert abs(r["hf_total_local"] - r["hf_total_published"]) < 1e-6
