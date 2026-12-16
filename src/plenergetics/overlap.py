"""Train/test overlap between AP-Net's training data and the S66x8 benchmark.

A pretrained model scored on a benchmark measures generalisation only for benchmark items it
did not see. This module answers that at two levels, because "seen" means different things
for an interaction-energy model:

* **chemical identity** - is a benchmark monomer, or the unordered *pair* of monomers, present
  in the training data? Monomers are identified by their covalent bond graph (bonds inferred
  from covalent radii) hashed with Weisfeiler-Lehman refinement, so identity does not depend
  on atom order, coordinates or small geometric perturbations;
* **geometric near-duplication** - for a pair that is present, does training contain a dimer
  in nearly the *same relative arrangement*? Two dimers of the same pair are compared by a
  rotation-, translation- and within-element permutation-invariant fingerprint: the sorted
  inverse intermolecular distances, grouped by element pair.

The near-duplicate threshold is not a free constant. It is set from the benchmark itself, as a
fraction of the fingerprint distance between consecutive S66x8 points of the same dimer (a
0.05x step in separation): a training dimer closer than that is closer than the benchmark's
own resolution.

Everything here is numpy only, so it runs in CI without the AP-Net or Psi4 environments.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

#: Single-bond covalent radii in angstrom (Cordero et al. 2008), for the elements AP-Net's
#: datasets contain plus the common organic halogens and sulfur.
COVALENT_RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20}

#: A pair of atoms is bonded if their distance is below this multiple of the radius sum.
#: 1.25 tolerates the stretched bonds of AP-Net's perturbed training monomers while staying
#: well below typical non-bonded contacts (H...H across a methyl group is ~1.8 A vs 0.78 A).
BOND_SCALE = 1.25

#: Weisfeiler-Lehman refinement rounds; 4 covers every atom's environment in molecules the
#: size of S66's monomers (the longest, pentane, has a 4-bond carbon backbone radius of 2).
WL_ITERATIONS = 4

_SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br"}


def formula(Z) -> str:
    """Hill-order molecular formula (C first, then H, then the rest alphabetically)."""
    counts = Counter(_SYMBOLS.get(int(z), f"Z{int(z)}") for z in Z)
    order = [s for s in ("C", "H") if s in counts] + sorted(s for s in counts if s not in ("C", "H"))
    return "".join(f"{s}{counts[s] if counts[s] > 1 else ''}" for s in order)


def bonds(Z, R, scale: float = BOND_SCALE) -> list[tuple[int, int]]:
    """Covalent bonds inferred from interatomic distances, as sorted index pairs."""
    Z = np.asarray(Z, dtype=int)
    R = np.asarray(R, dtype=float)
    if R.shape != (len(Z), 3):
        raise ValueError(f"coordinates must be shape ({len(Z)}, 3), got {R.shape}")
    unknown = sorted({int(z) for z in Z} - set(COVALENT_RADII))
    if unknown:
        raise ValueError(f"no covalent radius for atomic numbers {unknown}")
    rad = np.array([COVALENT_RADII[int(z)] for z in Z])
    d = np.linalg.norm(R[:, None, :] - R[None, :, :], axis=-1)
    cutoff = scale * (rad[:, None] + rad[None, :])
    i, j = np.where(np.triu(d < cutoff, k=1))
    return list(zip(i.tolist(), j.tolist()))


def n_components(n_atoms: int, edges) -> int:
    """Number of connected components of a graph (union-find)."""
    parent = list(range(n_atoms))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(a) for a in range(n_atoms)})


def wl_hash(Z, edges, iterations: int = WL_ITERATIONS) -> str:
    """Weisfeiler-Lehman graph hash with element labels.

    Invariant to atom ordering. Like any WL hash it can in principle give two non-isomorphic
    graphs the same value (regular graphs are the textbook case); for small organic molecules
    with element labels that does not happen in practice, and the formula is carried alongside
    as a second, independent key.
    """
    labels = [str(int(z)) for z in Z]
    nbrs: list[list[int]] = [[] for _ in Z]
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    for _ in range(iterations):
        labels = [
            hashlib.sha1(f"{labels[a]}|{','.join(sorted(labels[b] for b in nbrs[a]))}".encode()).hexdigest()[:16]
            for a in range(len(labels))
        ]
    return hashlib.sha1("|".join(sorted(labels)).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class MonomerKey:
    formula: str
    graph: str

    def __str__(self) -> str:
        return f"{self.formula}:{self.graph}"


def monomer_key(Z, R) -> MonomerKey:
    Z = np.asarray(Z, dtype=int)
    return MonomerKey(formula(Z), wl_hash(Z, bonds(Z, R)))


def pair_key(a: MonomerKey, b: MonomerKey) -> tuple[str, str]:
    """Unordered pair: (A, B) and (B, A) are the same dimer."""
    return tuple(sorted((str(a), str(b))))  # type: ignore[return-value]


def contact_fingerprint(ZA, RA, ZB, RB, swap: bool = False) -> np.ndarray:
    """Inverse intermolecular distances, sorted within each (element of A, element of B) block.

    Blocks are concatenated in a fixed element order, so two dimers with the same monomer
    formulas always give vectors of equal length whose entries correspond. Inverse distance
    weights close contacts, which dominate the interaction energy, over far ones. ``swap``
    exchanges the roles of A and B, needed when the two dimers list their monomers in the
    opposite order.
    """
    ZA, ZB = np.asarray(ZA, dtype=int), np.asarray(ZB, dtype=int)
    RA, RB = np.asarray(RA, dtype=float), np.asarray(RB, dtype=float)
    if swap:
        ZA, ZB, RA, RB = ZB, ZA, RB, RA
    inv = 1.0 / np.linalg.norm(RA[:, None, :] - RB[None, :, :], axis=-1)
    parts = []
    for za in sorted(set(ZA.tolist())):
        for zb in sorted(set(ZB.tolist())):
            block = inv[np.ix_(ZA == za, ZB == zb)].ravel()
            parts.append(np.sort(block)[::-1])
    return np.concatenate(parts)


def fingerprint_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Root-mean-square difference of two contact fingerprints, in 1/angstrom."""
    if fp1.shape != fp2.shape:
        raise ValueError(f"fingerprints differ in length: {fp1.shape} vs {fp2.shape}")
    return float(np.sqrt(np.mean((fp1 - fp2) ** 2)))


def symmetric_distance(dimer1: dict, dimer2: dict) -> float:
    """Fingerprint distance between two dimers of the same pair, over both monomer orders.

    When the two monomers are chemically identical either assignment is valid, so the
    smaller distance is the honest one; when they differ, only the order that matches
    formulas is admissible.
    """
    f1A, f1B = formula(dimer1["ZA"]), formula(dimer1["ZB"])
    f2A, f2B = formula(dimer2["ZA"]), formula(dimer2["ZB"])
    fp1 = contact_fingerprint(dimer1["ZA"], dimer1["RA"], dimer1["ZB"], dimer1["RB"])
    best = np.inf
    for swap, (a, b) in ((False, (f2A, f2B)), (True, (f2B, f2A))):
        if (a, b) == (f1A, f1B):
            fp2 = contact_fingerprint(dimer2["ZA"], dimer2["RA"], dimer2["ZB"], dimer2["RB"], swap=swap)
            if fp2.shape == fp1.shape:
                best = min(best, fingerprint_distance(fp1, fp2))
    if not np.isfinite(best):
        raise ValueError("dimers do not share monomer formulas in either order")
    return float(best)


def novelty_class(pair_seen: bool, nA_seen: bool, nB_seen: bool) -> str:
    """Name the overlap level of one benchmark dimer, most-overlapping first."""
    if pair_seen:
        return "pair_seen"
    if nA_seen and nB_seen:
        return "both_monomers_seen"
    if nA_seen or nB_seen:
        return "one_monomer_seen"
    return "unseen"


#: Order used in tables, from most to least overlap with training.
NOVELTY_ORDER = ("pair_seen", "both_monomers_seen", "one_monomer_seen", "unseen")


#: S66 monomer names as they appear inside S66x8 dimer names, longest first so that
#: "Neopentane" is not read as "Pentane" and "MeNH2" not as "Me".
S66_MONOMERS = sorted(
    ["Water", "MeOH", "MeNH2", "Peptide", "Uracil", "Pyridine", "AcOH", "AcNH2", "Benzene",
     "Ethene", "Ethyne", "Pentane", "Neopentane", "Cyclopentane"],
    key=len, reverse=True,
)


def split_dimer_name(name: str) -> tuple[str, str]:
    """'BenzeneAcOHOHpi' -> ('Benzene', 'AcOH'); trailing motif tags are ignored."""
    parts, rest = [], name
    while rest and len(parts) < 2:
        for m in S66_MONOMERS:
            if rest.startswith(m):
                parts.append(m)
                rest = rest[len(m):]
                break
        else:
            break
    if len(parts) != 2:
        raise ValueError(f"cannot split S66 dimer name {name!r}")
    return parts[0], parts[1]


#: Where S66's three groups end. Rezac, Riley and Hobza (2011) divide the set into 23
#: electrostatics-dominated (commonly called hydrogen-bonded), 23 dispersion-dominated and 20
#: mixed dimers: ids 1-23, 24-46 and 47-66. The dispersion boundary is 46, not 47 - dimer 47 is
#: BenzeneBenzeneTS, which belongs with the other T-shaped dimers at 48 and 49 in the mixed
#: group. The authors note the labels are somewhat arbitrary and depend on the decomposition
#: scheme, so they are reported here as a grouping, never as a physical claim.
HBOND_MAX, DISPERSION_MAX = 23, 46


def s66_category(dimer_ind: int) -> str:
    """S66's own grouping: 1-23 hydrogen bonds, 24-46 dispersion, 47-66 mixed."""
    if not 1 <= dimer_ind <= 66:
        raise ValueError(f"S66 dimer index out of range: {dimer_ind}")
    if dimer_ind <= HBOND_MAX:
        return "hbond"
    return "dispersion" if dimer_ind <= DISPERSION_MAX else "mixed"
