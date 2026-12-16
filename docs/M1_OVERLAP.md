# M1, step 1: is S66x8 out-of-sample for the pretrained AP-Net weights?

Run: `python scripts/run_m1_overlap.py --config configs/m1_overlap.yaml` (12-22 s on CPU).
Every number here is in `results/m1/overlap_summary.json`, `overlap_per_dimer.csv` and
`monomers.csv`.

## Why this came first

The project's question is how well a pretrained network reproduces SAPT0 on S66x8. If S66x8
dimers, or near-copies of them, were in the network's training data, that question measures
recall rather than generalisation, and no amount of careful inference in M2 would rescue it.
So the overlap check had to come before any feature or inference work.

The planning note that motivated this assumed AP-Net was trained on about 1.5 million dimers.
**That was wrong.** The training split shipped with the weights holds 9,478 dimers, and the
validation split holds 498 (`training_split_sizes`). A small training set makes an overlap check
both cheap and decisive.

## What "seen" means here

Two levels, because a model can know a molecule without having seen a given arrangement of it:

1. **Chemical identity.** Each monomer is identified by its covalent bond graph: bonds are
   inferred from distances below 1.25 times the sum of covalent radii, and the graph is hashed by
   Weisfeiler-Lehman refinement with element labels. The hash ignores atom order and small
   geometric noise, and it still separates isomers. It tells pentane from neopentane, which share
   the formula C5H12. Each S66x8 dimer is then classed as `pair_seen`, `both_monomers_seen`,
   `one_monomer_seen` or `unseen` with respect to the training and validation splits. Both
   splits count as seen, because the training script selects on validation.
2. **Geometric near-duplication.** For a pair that training contains, the nearest training dimer
   is found using a contact fingerprint: inverse intermolecular distances, sorted within each
   element pair. The fingerprint is invariant to rotation, translation and relabelling of
   same-element atoms. The threshold is taken from the benchmark itself rather than invented.
   A training dimer counts as a near-duplicate if it is closer than **half the distance** between
   the S66x8 point and its nearest neighbouring separation of the same dimer.

Sanity checks, all passing: every monomer in all four splits perceives as exactly one molecule,
and no S66x8 dimer changes identity across its 8 separations. The 14 S66 monomer names map to
14 distinct graph keys.

## Result

| novelty class | dimers | rows (x8 separations) |
|---|---|---|
| pair seen in training | 10 | 80 |
| both monomers seen, never together | 25 | 200 |
| one monomer seen | 14 | 112 |
| unseen | 17 | 136 |

**No S66x8 point has a geometric near-duplicate in training**, at the pre-set 0.5 threshold or
at 0.25. The closest case is PeptideEthene at 1.5x, at 0.56 of a step. Loosening the threshold
to a full step catches 13 of 528 rows in 7 dimers; at two steps it catches 44 rows in all 10
pair-seen dimers (`threshold_sensitivity`). Even the nearest training neighbours carry different
labels: the median absolute gap between an S66x8 total and its nearest training dimer's total is
1.95 kcal/mol (maximum 8.20).

**So the headline question survives.** S66x8 is out of sample geometrically, which matches the
AP-Net paper's own use of it as an external test.

### What it does not license: novelty is confounded with interaction type

| S66 category | pair seen | both seen | one seen | unseen |
|---|---|---|---|---|
| hydrogen-bonded (1-23) | 8 | 11 | 1 | 3 |
| dispersion (24-46) | 0 | 5 | 7 | 11 |
| mixed (47-66) | 2 | 9 | 6 | 3 |

*Corrected 2026-12-16.* The first version of this table put the dispersion boundary at 47 and
read 24 / 19 for dispersion and mixed. S66's own split is 23 / 23 / 20 at ids 1-23, 24-46 and
47-66 (Rezac et al. 2011): dimer 47 is BenzeneBenzeneTS, which belongs with the other T-shaped
dimers at 48 and 49. Only that one dimer moves, from `both_monomers_seen` dispersion to
`both_monomers_seen` mixed; nothing else in this document changes.

The training data are built around N-methylacetamide ("Peptide" in S66), which appears in every
non-side-chain training dimer (7,405 of 9,478). The remaining 2,073 are amino-acid side-chain
pairs, which supply acetamide, methanol, benzene and similar fragments. Six S66 monomers never
appear in training at all: acetic acid, cyclopentane, ethyne, neopentane, pentane and uracil.
That concentrates the unseen chemistry in the dispersion-bound dimers.

Consequence for M2: **an error that grows from `pair_seen` to `unseen` cannot be read as a
novelty effect by itself**, because it is also a move from hydrogen bonds to dispersion. M2
reports error by novelty class *within* each S66 category, and says where a cell is too small
(several have 1-3 dimers) to support a claim.

## A data quirk found on the way

In the dimer named **NeopentanePentane**, the coordinates list pentane first: monomer A has a
longest carbon chain with no carbon bonded to more than two others, and monomer B has a
quaternary carbon. In every other S66x8 dimer, the order of the name matches the order of the
geometry (`dimers_whose_name_order_is_reverse_of_geometry_order`). Totals do not depend on
monomer order. Anything per-monomer does, so this pipeline reads monomer identity from the bond
graph and never from the name.

## Caveats

- The splits checked are the ones shipped with the weights at commit `e477fff`, which the shipped
  training script reads. That the published `paper` models were fitted on exactly these files is
  the natural reading of the repository, not something verified independently.
- The near-duplicate ratio falls at separations of 1.25x and beyond, partly because S66x8's own
  grid coarsens there (steps of 0.15x, 0.25x and 0.5x rather than 0.05x). The denominator grows, so the
  long-range ratios are less strict than the short-range ones. The conclusion rests on the
  short-range rows, where the ratio is 1.3-9.1 for every pair-seen dimer.
- A Weisfeiler-Lehman hash can in principle collide for non-isomorphic graphs. The formula is
  carried as an independent second key, and all 14 S66 monomers resolve to distinct keys.
