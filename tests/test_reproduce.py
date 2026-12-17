import math

import numpy as np
import pandas as pd
import pytest

from plenergetics import reproduce as R
from plenergetics.sapt import PSI4_TERMS


def _table(dimers=("A", "B", "C")):
    rows = []
    for d in dimers:
        for s in R.SEPARATION_LABELS:
            rows.append({"dimer_name": d, "separation_label": s, "n_atoms_a": 3, "n_atoms_b": 4})
    return pd.DataFrame(rows)


def _strata(**kw):
    base = [{"name": "s1", "reason": "r", "dimers": ["A"], "separations": ["100", "200"]},
            {"name": "s2", "reason": "r", "dimers": ["C"], "separations": [90]}]
    return R.strata_from_config(kw.get("cfg", base))


def test_select_rows_carries_pickle_row_and_stratum():
    out = R.select_rows(_table(), _strata())
    assert list(out["row"]) == [2, 7, 16]          # A@100, A@200, C@090
    assert list(out["stratum"]) == ["s1", "s1", "s2"]
    assert (out["n_atoms"] == 7).all()


def test_integer_separation_is_zero_padded():
    assert _strata()[1].separations == ("090",)


def test_unknown_separation_rejected():
    with pytest.raises(ValueError, match="unknown separation"):
        R.strata_from_config([{"name": "x", "reason": "r", "dimers": ["A"], "separations": ["300"]}])


def test_dimer_in_two_strata_rejected():
    cfg = [{"name": "a", "reason": "r", "dimers": ["A"], "separations": ["100"]},
           {"name": "b", "reason": "r", "dimers": ["A"], "separations": ["200"]}]
    with pytest.raises(ValueError, match="both"):
        R.select_rows(_table(), R.strata_from_config(cfg))


def test_unknown_dimer_rejected():
    cfg = [{"name": "a", "reason": "r", "dimers": ["Z"], "separations": ["100"]}]
    with pytest.raises(KeyError):
        R.select_rows(_table(), R.strata_from_config(cfg))


def test_missing_rows_detected():
    t = _table().iloc[:-1]                         # drop C@200
    cfg = [{"name": "a", "reason": "r", "dimers": ["C"], "separations": ["200"]}]
    with pytest.raises(ValueError, match="expected 1"):
        R.select_rows(t, R.strata_from_config(cfg))


def test_cost_model_recovers_power_law():
    n = [5, 10, 20, 40]
    m = R.fit_cost_model(n, [2.0 * x ** 1.5 for x in n])
    assert m["p"] == pytest.approx(1.5)
    assert m["a"] == pytest.approx(2.0)
    assert R.predict_seconds(m, [10])[0] == pytest.approx(2.0 * 10 ** 1.5)


def test_cost_model_needs_two_points():
    with pytest.raises(ValueError):
        R.fit_cost_model([5], [1.0])


def _terms(**over):
    t = {"elst10": -10.0, "exch10": 9.0, "ind20": -2.0, "exch_ind20": 1.0,
         "delta_hf": -0.5, "disp20": -2.0, "exch_disp20": 0.3}
    t.update(over)
    return {PSI4_TERMS[k]: v for k, v in t.items()}


def _label(elst=-10.0, exch=9.0, ind=-1.5, disp=-1.7):
    return {"elst": elst, "exch": exch, "ind": ind, "disp": disp,
            "total": elst + exch + ind + disp}


def test_score_row_exact_reproduction():
    r = R.score_row(_terms(), _label())
    for c in ("elst", "exch", "ind", "disp", "total", "hf"):
        assert r[f"res_{c}"] == pytest.approx(0.0, abs=1e-12)
    assert r["best_convention"] == "psi4_sapt0"


def test_score_row_partition_shift_leaves_hf_sum_and_total():
    # Move 0.01 from exchange into induction in the label: a partition difference.
    r = R.score_row(_terms(), _label(exch=9.01, ind=-1.51))
    assert r["res_exch"] == pytest.approx(-0.01)
    assert r["res_ind"] == pytest.approx(0.01)
    assert r["res_hf"] == pytest.approx(0.0, abs=1e-12)
    assert r["res_total"] == pytest.approx(0.0, abs=1e-12)
    assert r["res_max_component"] == pytest.approx(0.01)
    assert r["best_convention"] == "psi4_sapt0" and r["convention_identified"]


def test_score_row_detects_other_convention():
    # Label groups exch-ind inside exchange: exch 10.0, ind -2.5.
    r = R.score_row(_terms(), _label(exch=10.0, ind=-2.5))
    assert r["best_convention"] == "exch_ind_in_exch"


def _scored_rows():
    return pd.DataFrame({
        "row": [1, 2], "dimer_name": ["A", "B"], "stratum": ["s", "s"],
        "separation_label": ["100", "200"],
        **{f"res_{c}": [0.01, -0.00001] for c in ("elst", "exch", "ind", "disp", "total")},
        **{f"err_{c}": [0.5, 0.2] for c in ("elst", "exch", "ind", "disp", "total")},
    })


def test_apnet_vs_floor_ratio_and_floor_flag():
    v = R.apnet_vs_floor(_scored_rows())
    tot = v[v["component"] == "total"].set_index("row")
    assert tot.loc[1, "ratio"] == pytest.approx(50.0)
    assert tot.loc[2, "ratio"] == pytest.approx(0.2 / 1e-4)
    assert bool(tot.loc[2, "residual_floored"]) and not bool(tot.loc[1, "residual_floored"])
    assert len(v) == 2 * 5


def test_summarise_counts_dimers_and_takes_abs():
    s = R.summarise(_scored_rows(), "stratum").iloc[0]
    assert s["n_rows"] == 2 and s["n_dimers"] == 2
    assert s["max_abs_res_total"] == pytest.approx(0.01)
    assert s["median_abs_res_total"] == pytest.approx((0.01 + 0.00001) / 2)
    assert s["apnet_mae_total"] == pytest.approx(0.35)


def test_basis_functions_reads_first_count(tmp_path):
    f = tmp_path / "x.out"
    f.write_text("  Number of basis functions: 328\n ...\n  Number of basis functions: 164\n")
    assert R.basis_functions(f) == 328
    assert R.basis_functions(tmp_path / "missing.out") is None
    (tmp_path / "empty.out").write_text("no count here")
    assert R.basis_functions(tmp_path / "empty.out") is None
