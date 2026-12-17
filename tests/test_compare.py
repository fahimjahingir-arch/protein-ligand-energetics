"""Scoring predictions against the published labels, and the two M1 facts that constrain it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plenergetics import compare as C
from plenergetics.sapt import COMPONENTS


def labels(n=12, category="hbond", novelty="pair_seen") -> pd.DataFrame:
    rng = np.random.default_rng(0)
    d = {"dimer_name": [f"D{i:02d}" for i in range(n)],
         "s66_category": category, "novelty": novelty,
         "separation_multiple": np.tile([0.9, 1.0, 1.5, 2.0], n // 4 + 1)[:n]}
    for c in COMPONENTS:
        d[f"{c}_kcal"] = rng.normal(size=n)
    f = pd.DataFrame(d)
    f["total_kcal"] = f[[f"{c}_kcal" for c in COMPONENTS]].sum(axis=1)
    return f


def predictions(frame: pd.DataFrame, shift=0.0) -> pd.DataFrame:
    p = {c: frame[f"{c}_kcal"].to_numpy(float) + shift for c in COMPONENTS}
    p["total"] = sum(p[c] for c in COMPONENTS)
    return pd.DataFrame(p)


class TestAlignment:
    def test_a_length_mismatch_is_refused(self):
        """AP-Net's arrays carry no dimer identity, so a wrong length cannot be recovered from."""
        lab = labels(12)
        with pytest.raises(ValueError, match="no identity"):
            C.errors(predictions(lab).iloc[:8], lab)

    def test_a_perfect_prediction_has_zero_error(self):
        lab = labels()
        e = C.errors(predictions(lab), lab)
        assert np.allclose(e["err_total"], 0.0)

    def test_error_is_predicted_minus_label(self):
        """Sign matters: a positive error must mean the model predicted a weaker interaction."""
        lab = labels()
        e = C.errors(predictions(lab, shift=0.25), lab)
        assert np.allclose(e["err_elst"], 0.25)


class TestSummaries:
    def test_group_sizes_and_metrics_agree(self):
        lab = labels(8)
        e = C.errors(predictions(lab, shift=0.5), lab)
        s = C.summarise(e, ["s66_category"])
        assert int(s["n_rows"].iloc[0]) == 8
        assert s["mae"].iloc[0] == pytest.approx(2.0)      # four components shifted 0.5 each
        assert s["bias"].iloc[0] == pytest.approx(2.0)

    def test_a_group_with_too_few_dimers_is_flagged_not_hidden(self):
        """Several novelty-by-category cells hold three dimers across 24 rows. Counting rows
        would call that plenty; the eight separations of one dimer are the same chemistry."""
        lab = labels(24)
        lab["dimer_name"] = [f"D{i // 8}" for i in range(24)]      # 3 dimers, 8 rows each
        s = C.summarise(C.errors(predictions(lab), lab), ["s66_category"])
        assert int(s["n_rows"].iloc[0]) == 24 and int(s["n_dimers"].iloc[0]) == 3
        assert bool(s["too_small_to_claim"].iloc[0]) is True

    def test_relative_error_divides_by_interaction_strength(self):
        """Absolute error tracks how strong the interaction is, so a claim about generalisation
        has to be made on the normalised number."""
        lab = labels(8)
        lab["total_kcal"] = -10.0
        s = C.summarise(C.errors(predictions(lab, shift=0.0), lab), ["s66_category"])
        assert s["mean_abs_label"].iloc[0] == pytest.approx(10.0)

    def test_bias_and_mae_differ_when_errors_have_both_signs(self):
        lab = labels(8)
        pred = predictions(lab)
        pred.loc[:3, "total"] += 1.0
        pred.loc[4:, "total"] -= 1.0
        s = C.summarise(C.errors(pred, lab), ["s66_category"])
        assert s["mae"].iloc[0] == pytest.approx(1.0)
        assert s["bias"].iloc[0] == pytest.approx(0.0, abs=1e-12)


class TestConfound:
    def test_novelty_is_reported_inside_category(self):
        """The whole point: dispersion has no pair-seen dimers, so novelty alone would conflate
        the two axes."""
        a = labels(6, "hbond", "pair_seen")
        b = labels(6, "dispersion", "unseen")
        b["dimer_name"] = [f"E{i}" for i in range(6)]
        lab = pd.concat([a, b], ignore_index=True)
        out = C.by_novelty_within_category(C.errors(predictions(lab), lab))
        assert set(zip(out["s66_category"].astype(str), out["novelty"].astype(str))) == {
            ("hbond", "pair_seen"), ("dispersion", "unseen")}

    def test_categories_and_novelty_come_out_in_a_fixed_order(self):
        lab = pd.concat([labels(5, "mixed", "unseen"), labels(5, "hbond", "pair_seen")],
                        ignore_index=True)
        lab["dimer_name"] = [f"X{i}" for i in range(10)]
        out = C.by_novelty_within_category(C.errors(predictions(lab), lab))
        assert list(out["s66_category"].astype(str)) == ["hbond", "mixed"]


class TestComponentFloor:
    def test_an_error_under_every_floor_does_not_count_as_a_finding(self):
        lab = labels(8)
        out = C.component_claims(C.errors(predictions(lab, shift=0.005), lab))
        assert not out["clears_floor"].any()
        assert out["multiple_of_floor"].max() < 1

    def test_an_error_well_over_the_floors_does(self):
        lab = labels(8)
        out = C.component_claims(C.errors(predictions(lab, shift=0.5), lab))
        assert out["clears_floor"].all()
        assert out["multiple_of_floor"].min() > 7

    def test_each_component_gets_its_own_floor(self):
        """The bug this replaces: one floor for all four. 0.064 was the *exchange* residual on a
        single dimer, and using it for dispersion overstated dispersion's floor by 5x, which made
        M2 report a resolvable error as indistinguishable from label noise."""
        assert set(C.COMPONENT_FLOOR_KCAL) == set(COMPONENTS)
        assert C.COMPONENT_FLOOR_KCAL["disp"] < C.COMPONENT_FLOOR_KCAL["exch"]

    def test_dispersion_at_m2s_measured_error_now_clears_its_floor(self):
        """AP-Net's dispersion MAE was 0.067, against a floor of 0.017 rather than 0.064."""
        lab = labels(8)
        e = C.errors(predictions(lab), lab)
        for c in COMPONENTS:
            e[f"err_{c}"] = 0.067
        out = C.component_claims(e).set_index("component")
        assert bool(out.loc["disp", "clears_floor"]) is True
        assert out.loc["disp", "multiple_of_floor"] == pytest.approx(0.067 / 0.017, rel=1e-6)

    def test_a_missing_floor_is_refused_rather_than_defaulted(self):
        """A shared fallback is exactly what produced the withdrawn claim."""
        lab = labels(8)
        with pytest.raises(KeyError, match="withdrawn"):
            C.component_claims(C.errors(predictions(lab), lab), floors={"elst": 0.01})


class TestClosure:
    def test_predicted_components_must_sum_to_the_predicted_total(self):
        """AP-Net adds four independent ensembles to get the total, so this is a check on the
        loading and alignment code rather than on the model."""
        lab = labels()
        assert C.closure(C.errors(predictions(lab), lab))["closed"]

    def test_a_broken_sum_is_caught(self):
        lab = labels()
        pred = predictions(lab)
        pred["total"] += 0.1
        assert not C.closure(C.errors(pred, lab))["closed"]
