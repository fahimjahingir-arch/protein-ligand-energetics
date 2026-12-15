"""The interpretation layer, on recorded payloads: these are the rules CI actually protects."""
from __future__ import annotations

import pytest

from plenergetics.gate import BLOCKED, DEGRADED, PASS
from plenergetics import probes as P

# Payloads below are trimmed copies of this project's own recorded probe output
# (results/m0/raw), so the thresholds are tested against the shapes they really meet.
PSI4_OK = {
    "ok": True, "psi4_version": "1.11", "basis": "jun-cc-pvdz", "n_atoms": 6, "seconds": 4.07,
    "kcal_mol": {"elst": -11.255663, "exch": 11.521175, "ind": -3.290574,
                 "disp": -1.777268, "total": -4.802330},
}
APNET_OK = {
    "ok": True, "tensorflow": "2.15.1", "keras": "2.15.0", "n_model_files": 32,
    "loaded_model": "Disp_paper1", "n_parameters": 107029, "load_seconds": 0.62,
    "predict_seconds": 0.41, "prediction_shape": [1, 1], "prediction_finite": True,
}
LABELS_OK = {
    "ok": True, "n_rows": 528, "label_columns": ["Total", "Elst", "Exch", "Ind", "Disp"],
    "max_closure_error": 7.1e-15,
}


class TestPsi4Verdict:
    def test_working_calculation_passes(self):
        c = P.interpret_psi4(PSI4_OK)
        assert c.verdict == PASS and "1.11" in c.detail
        assert c.evidence["signs"] == {"exch_positive": True, "ind_negative": True,
                                       "disp_negative": True}

    def test_import_failure_blocks(self):
        c = P.interpret_psi4({"ok": False, "error": "ModuleNotFoundError: No module named 'psi4'"})
        assert c.verdict == BLOCKED and "ModuleNotFoundError" in c.detail

    def test_components_that_do_not_close_are_degraded_not_passed(self):
        bad = {**PSI4_OK, "kcal_mol": {**PSI4_OK["kcal_mol"], "total": -3.0}}
        c = P.interpret_psi4(bad)
        assert c.verdict == DEGRADED and "closure" in c.detail

    def test_unphysical_signs_are_degraded(self):
        flipped = {**PSI4_OK, "kcal_mol": {"elst": 11.255663, "exch": -11.521175,
                                           "ind": 3.290574, "disp": 1.777268,
                                           "total": 4.802330}}
        c = P.interpret_psi4(flipped)
        assert c.verdict == DEGRADED
        assert "exch_positive" in c.detail and "ind_negative" in c.detail


class TestApnetVerdict:
    def test_loaded_and_callable_passes(self):
        c = P.interpret_apnet(APNET_OK)
        assert c.verdict == PASS and "107,029" in c.detail

    def test_keras3_load_failure_blocks(self):
        # The realistic failure: Keras 3 refuses legacy .h5 models saved in 2020.
        c = P.interpret_apnet({"ok": False, "error": (
            "ValueError: File format not supported: filepath=model.h5. Keras 3 only supports "
            "V3 `.keras` files and legacy H5 format files")})
        assert c.verdict == BLOCKED and "Keras 3" in c.detail

    def test_nan_output_is_degraded(self):
        c = P.interpret_apnet({**APNET_OK, "prediction_finite": False})
        assert c.verdict == DEGRADED


class TestLabelVerdict:
    def test_complete_closing_labels_pass(self):
        assert P.interpret_labels(LABELS_OK).verdict == PASS

    def test_case_of_the_column_names_does_not_matter(self):
        lower = {**LABELS_OK, "label_columns": ["total", "elst", "exch", "ind", "disp"]}
        assert P.interpret_labels(lower).verdict == PASS

    def test_missing_component_column_is_degraded(self):
        c = P.interpret_labels({**LABELS_OK, "label_columns": ["Total", "Elst", "Exch", "Ind"]})
        assert c.verdict == DEGRADED and "disp" in c.detail

    def test_labels_that_do_not_close_are_degraded(self):
        assert P.interpret_labels({**LABELS_OK, "max_closure_error": 0.5}).verdict == DEGRADED

    def test_unreadable_pickle_blocks(self):
        c = P.interpret_labels({"ok": False, "error": "ModuleNotFoundError: No module named 'numpy._core'"})
        assert c.verdict == BLOCKED


def row(total_err=0.001, comp_err=0.015):
    return {"dimer_name": "WaterWater", "row": 0, "n_atoms": 6, "seconds": 4.07,
            "total_error": total_err, "max_abs_component_error": comp_err,
            "local_total": -4.8023, "published_total": -4.8013}


class TestCrosscheckVerdict:
    def test_close_agreement_passes(self):
        c = P.interpret_crosscheck([row(), row(0.012, 0.061)])
        assert c.verdict == PASS and c.evidence["n_dimers"] == 2

    def test_component_disagreement_alone_is_degraded(self):
        c = P.interpret_crosscheck([row(0.001, 0.4)])
        assert c.verdict == DEGRADED and "not yet for a component-wise" in c.detail

    def test_total_disagreement_blocks_the_published_labels(self):
        c = P.interpret_crosscheck([row(1.5, 1.6)])
        assert c.verdict == BLOCKED

    def test_sign_of_the_error_does_not_matter(self):
        assert P.interpret_crosscheck([row(-1.5, 1.6)]).verdict == BLOCKED

    def test_no_rows_blocks(self):
        assert P.interpret_crosscheck([]).verdict == BLOCKED


class TestBudget:
    def test_estimate_scales_with_the_mean(self):
        b = P.estimate_budget([{"seconds": 100.0}, {"seconds": 200.0}], 528, hours_per_run=2.0)
        assert b["mean_seconds"] == 150.0
        assert b["dimers_per_run"] == 48          # 7200 / 150
        assert b["full_dataset_hours"] == pytest.approx(22.0, abs=0.1)

    def test_fast_enough_passes(self):
        c = P.interpret_budget(P.estimate_budget([{"seconds": 10.0}], 528))
        assert c.verdict == PASS

    def test_too_slow_is_degraded_not_blocked(self):
        # Slow is a planning constraint, not an impossibility: the project still runs, with
        # a smaller subset, so this must not read as a blocker.
        c = P.interpret_budget(P.estimate_budget([{"seconds": 3600.0}], 528))
        assert c.verdict == DEGRADED and c.evidence["dimers_per_run"] == 2

    def test_no_measurement_blocks(self):
        assert P.interpret_budget(P.estimate_budget([], 528)).verdict == BLOCKED


def test_crosscheck_row_flattens_a_comparison():
    local = {"elst": -11.2557, "exch": 11.5212, "ind": -3.2906, "disp": -1.7773,
             "total": -4.8023}
    label = {"elst": -11.2551, "exch": 11.5361, "ind": -3.3061, "disp": -1.7762,
             "total": -4.8013}
    r = P.crosscheck_row(local, label, {"row": 0, "n_atoms": 6, "dimer_name": "WaterWater",
                                        "separation": "090", "seconds": 4.07})
    assert r["dimer_name"] == "WaterWater"
    assert r["total_error"] == pytest.approx(-0.001, abs=1e-4)
    # exch and ind carry the largest, nearly cancelling errors: the exchange-induction split.
    assert r["max_abs_component_error"] == pytest.approx(0.0155, abs=1e-3)
