"""Tests for the train/test overlap machinery, on hand-built geometries (no AP-Net data needed)."""
from __future__ import annotations

import numpy as np
import pytest

from plenergetics import overlap as ov

WATER_Z = [8, 1, 1]
WATER_R = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2400, 0.9266, 0.0]])


def _rot(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def pentane_skeleton() -> tuple[list[int], np.ndarray]:
    """Five carbons in a zig-zag chain, 1.54 A apart (hydrogens omitted: the graph is the point)."""
    R = np.array([[i * 1.26, 0.89 * (i % 2), 0.0] for i in range(5)])
    return [6] * 5, R


def neopentane_skeleton() -> tuple[list[int], np.ndarray]:
    t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3) * 1.54
    return [6] * 5, np.vstack([[0, 0, 0], t])


def water_dimer(shift: float = 2.9) -> dict:
    RB = WATER_R @ _rot(3).T + np.array([shift, 0.3, 0.1])
    return {"ZA": WATER_Z, "RA": WATER_R, "ZB": WATER_Z, "RB": RB}


# ---------------------------------------------------------------- formulas and bonds

def test_formula_hill_order():
    assert ov.formula([8, 1, 1]) == "H2O"
    assert ov.formula([6, 1, 1, 1, 8, 1]) == "CH4O"
    assert ov.formula([7, 6, 6, 6, 8] + [1] * 7) == "C3H7NO"


def test_bonds_water():
    assert ov.bonds(WATER_Z, WATER_R) == [(0, 1), (0, 2)]


def test_bonds_reject_unknown_element_and_bad_shape():
    with pytest.raises(ValueError, match="covalent radius"):
        ov.bonds([92, 1], np.zeros((2, 3)) + [[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="shape"):
        ov.bonds([8, 1], np.zeros((3, 3)))


def test_n_components():
    assert ov.n_components(3, [(0, 1), (0, 2)]) == 1
    assert ov.n_components(4, [(0, 1)]) == 3
    assert ov.n_components(2, []) == 2


def test_two_separated_waters_are_two_molecules():
    d = water_dimer(shift=3.0)
    Z = d["ZA"] + d["ZB"]
    R = np.vstack([d["RA"], d["RB"]])
    assert ov.n_components(len(Z), ov.bonds(Z, R)) == 2


# ---------------------------------------------------------------- graph identity

def test_wl_hash_invariant_to_atom_order_rotation_and_noise():
    Z, R = pentane_skeleton()
    base = ov.monomer_key(Z, R)
    perm = np.random.default_rng(0).permutation(5)
    noisy = R @ _rot(1).T + 4.0 + np.random.default_rng(2).normal(scale=0.03, size=R.shape)
    assert ov.monomer_key(np.array(Z)[perm], noisy[perm]) == base


def test_wl_hash_separates_isomers_with_the_same_formula():
    # The real case from S66: pentane and neopentane are both C5H12.
    kp = ov.monomer_key(*pentane_skeleton())
    kn = ov.monomer_key(*neopentane_skeleton())
    assert kp.formula == kn.formula
    assert kp.graph != kn.graph


def test_pair_key_is_unordered():
    a = ov.monomer_key(WATER_Z, WATER_R)
    b = ov.monomer_key(*pentane_skeleton())
    assert ov.pair_key(a, b) == ov.pair_key(b, a)
    assert ov.pair_key(a, a) != ov.pair_key(a, b)


# ---------------------------------------------------------------- geometry

def test_fingerprint_invariant_to_rigid_motion_and_permutation():
    d = water_dimer()
    fp = ov.contact_fingerprint(d["ZA"], d["RA"], d["ZB"], d["RB"])
    Q, t = _rot(7), np.array([5.0, -2.0, 1.0])
    perm = [0, 2, 1]  # swap the two hydrogens of B
    fp2 = ov.contact_fingerprint(d["ZA"], d["RA"] @ Q.T + t, np.array(d["ZB"])[perm], (d["RB"] @ Q.T + t)[perm])
    assert np.allclose(fp, fp2)


def test_fingerprint_distance_grows_with_separation_change():
    base = water_dimer(2.9)
    near = ov.symmetric_distance(base, water_dimer(2.95))
    far = ov.symmetric_distance(base, water_dimer(3.5))
    assert 0 < near < far
    assert ov.symmetric_distance(base, base) == 0.0


def test_symmetric_distance_handles_swapped_monomer_order():
    ZA, RA = [6] * 5, pentane_skeleton()[1]
    d1 = {"ZA": WATER_Z, "RA": WATER_R + [6, 0, 0], "ZB": ZA, "RB": RA}
    d2 = {"ZA": ZA, "RA": RA, "ZB": WATER_Z, "RB": WATER_R + [6, 0, 0]}
    assert ov.symmetric_distance(d1, d2) == pytest.approx(0.0, abs=1e-12)


def test_symmetric_distance_refuses_different_chemistry():
    d1 = water_dimer()
    d2 = {"ZA": WATER_Z, "RA": WATER_R, "ZB": [6] * 5, "RB": pentane_skeleton()[1] + 5}
    with pytest.raises(ValueError, match="share monomer formulas"):
        ov.symmetric_distance(d1, d2)


def test_fingerprint_distance_rejects_length_mismatch():
    with pytest.raises(ValueError, match="differ in length"):
        ov.fingerprint_distance(np.zeros(3), np.zeros(4))


# ---------------------------------------------------------------- classification and S66 names

@pytest.mark.parametrize("pair,a,b,expected", [
    (True, True, True, "pair_seen"),
    (False, True, True, "both_monomers_seen"),
    (False, True, False, "one_monomer_seen"),
    (False, False, True, "one_monomer_seen"),
    (False, False, False, "unseen"),
])
def test_novelty_class(pair, a, b, expected):
    assert ov.novelty_class(pair, a, b) == expected
    assert expected in ov.NOVELTY_ORDER


@pytest.mark.parametrize("name,expected", [
    ("WaterWater", ("Water", "Water")),
    ("NeopentanePentane", ("Neopentane", "Pentane")),
    ("BenzeneAcOHOHpi", ("Benzene", "AcOH")),
    ("MeNH2Peptide", ("MeNH2", "Peptide")),
    ("CyclopentaneNeopentane", ("Cyclopentane", "Neopentane")),
    ("PyridinePyridineCHN", ("Pyridine", "Pyridine")),
])
def test_split_dimer_name(name, expected):
    assert ov.split_dimer_name(name) == expected


def test_split_dimer_name_rejects_unknown():
    with pytest.raises(ValueError):
        ov.split_dimer_name("ArgonArgon")


def test_s66_category_boundaries():
    """Rezac et al. (2011) split S66 as 1-23 / 24-46 / 47-66, i.e. 23 / 23 / 20 dimers.

    An earlier version of this test pinned the dispersion boundary at 47 and so locked in an
    off-by-one. Dimer 47 is BenzeneBenzeneTS; 48 and 49 are PyridinePyridineTS and
    BenzenePyridineTS. Putting 47 in a different group from the other two T-shaped dimers is
    incoherent on its face, which is how the error surfaced.
    """
    assert [ov.s66_category(i) for i in (1, 23, 24, 46, 47, 66)] == [
        "hbond", "hbond", "dispersion", "dispersion", "mixed", "mixed"]
    with pytest.raises(ValueError):
        ov.s66_category(67)


def test_s66_groups_have_the_published_sizes():
    """23 hydrogen-bonded, 23 dispersion-dominated, 20 mixed - the counts are the check."""
    from collections import Counter
    counts = Counter(ov.s66_category(i) for i in range(1, 67))
    assert counts == {"hbond": 23, "dispersion": 23, "mixed": 20}
