# M3: are the published labels sharp enough for M2's claims?

M2 measured AP-Net against the published S66x8 SAPT0 labels. Up to then, those labels had been
reproduced locally on three dimers. Two of M2's claims depend on the labels being right in
specific places:

- **The hbond-unseen failure** (issue #2). AP-Net misses the hydrogen-bonded dimers built from
  uracil or acetic acid by about 48% of the interaction energy.
- **The dispersion anomaly** (issue #1). Relative error is worst for dispersion dimers whose
  monomers were *both* seen in training.

A third claim depended on a single number: dispersion MAE 0.067 "sits on" a 0.064 kcal/mol
label floor.

M3 recomputes exactly those rows with Psi4 1.11 SAPT0/jun-cc-pVDZ and checks how far the labels
are from a fresh calculation, compared with how far AP-Net is from them.

```
python scripts/run_m3_select.py      # freeze the subset (committed before any computation)
PLE_RAW=... python scripts/run_m3_compute.py   # 28 Psi4 runs, ~1.8 h, needs WSL + Psi4
python scripts/run_m3_analyse.py     # scoring; needs no Psi4
```

## The subset, frozen first

28 rows from 12 dimers, chosen by claim rather than by cost, and committed together with a cost
estimate before any of them was computed (`results/m3/subset.csv`):

| stratum | dimers | separations | why |
|---|---|---|---|
| hbond_unseen | AcOHAcOH, AcOHUracil, UracilUracilBP, AcNH2Uracil | 0.90, 1.00, 2.00× | every hbond dimer with an unseen monomer |
| dispersion_both_seen | all five in the anomalous cell | 1.00, 2.00× | issue #1 |
| control | MeOHMeOH, PeptideWater, UracilUracilpipi | 1.00, 2.00× | rows where AP-Net does well |

Every geometry comes from AP-Net's own pickle and is checked against the dimer name and separation
the subset expects. Every label read back is checked against the curated table that M2 scored
against. Psi4's full input and output files are committed under `results/m3/inputs` and
`results/m3/outputs`.

## Results

**Totals reproduce to 0.017 kcal/mol at worst (median 0.0035) on all 28 rows.**

| component | median \|Psi4 − label\| | max | worst row |
|---|---|---|---|
| electrostatics | 0.0019 | 0.017 | BenzeneBenzenepipi 1.00× |
| exchange | 0.016 | 0.034 | AcNH2Uracil 0.90× |
| induction | 0.010 | 0.037 | AcNH2Uracil 0.90× |
| dispersion | 0.0035 | 0.017 | UracilUracilpipi 1.00× |
| total | 0.0035 | 0.017 | UracilUracilpipi 1.00× |
| elst + exch + ind | 1.6 × 10⁻⁷ | 1.2 × 10⁻⁶ | |

The disagreement has two parts, and they are independent of each other:

1. **A pure exchange↔induction partition.** Exchange and induction residuals are equal and
   opposite: their sum with electrostatics agrees to 10⁻⁶ on every row. The partition is about
   0.03 at 0.90×, 0.02 at 1.00× and ≤ 0.001 at 2.00×. This is the same effect M0 found on pentane.
   It now shows up on all 28 rows, so it is systematic rather than a property of one dimer.
2. **All of the total's residual is dispersion.** `res_total − res_disp` is ≤ 1.2 × 10⁻⁶ on every
   row. The local dispersion is also **more negative than the label on all 28 of 28 rows**. The
   bias has one sign, so it is not noise. This run cannot say where it comes from. Candidates
   include a different density-fitting auxiliary basis, a frozen-core setting or a change between
   Psi4 versions. Settling it needs the original input settings, which are not published.

**The convention finding from M1 generalises where it can be tested.** Psi4's own grouping is the
best match on all 16 rows at 0.90× and 1.00×, and each of those rows identifies it by at least
10× over the runner-up. At 2.00× the regrouping terms shrink to between 10⁻⁵ and 0.007 kcal/mol,
so no convention can be told apart there. 11 of the 12 rows at that separation are formally
undecided, including the one row whose best match is another convention.

## What this does to M2's claims

![AP-Net error vs reproduction residual](../results/m3/apnet_vs_residual.png)

- **The hbond-unseen failure belongs to AP-Net, not to the labels.** On those 12 rows AP-Net's
  total error is at least **807×** the reproduction residual (median 2168×). The labels are
  sharp to ~0.01 kcal/mol where the model misses by 1.4–19 kcal/mol. The other limit in issue #2
  remains: the claim still rests on three or four dimers.
- **The dispersion anomaly is not a label artefact either.** On the dispersion-both-seen rows
  AP-Net's total error is at least 79× the residual. The anomaly in issue #1 is the model's, and
  it is still unexplained.
- **M2's "dispersion sits on the floor" overstated the floor.** M2 compared dispersion MAE (0.067)
  with 0.064, but 0.064 was an *exchange/induction partition* residual on pentane, not a
  dispersion residual. The dispersion residual measured here has a median of 0.0035 and a maximum
  of 0.017. On these 28 rows AP-Net's dispersion error is a median **30×** its residual, and only
  5 rows fall below 10× (one below 3×). So the labels *can* resolve AP-Net's dispersion error. M2's
  reading that it is "as accurate as these labels can demonstrate" is withdrawn. The right floor
  for comparing a component is that component's own residual.

## Cost

| | hours |
|---|---|
| predicted from M0's atom-count power law | 0.90 |
| measured (12 threads, WSL) | **1.84** |

The atom-count model underpredicted by a median factor of 1.7. Uracil-containing dimers have
the same atom count as benzene dimers but more heavy atoms, so they carry more basis functions.
A power law in Psi4's own basis-function count, fitted afterwards, is n_bf^1.94 with an 18%
median relative error. That one is fitted on these 28 rows, so it describes this run rather than
validating a forecast. Repeat runs of a single dimer were not timed, and one row
(UracilUracilBP 2.00×) took 635 s against 340 s for the same basis at 1.00×. Wall-clock noise of
that size has not been measured.

## Limits

- 28 rows from 12 of 66 dimers, chosen by claim. The residuals describe these rows, not S66x8 as
  a whole. The controls are three dimers.
- The local reference is one code at one version. "Reproduces" means agreement between two
  SAPT0 runs that presumably differ in some settings, not agreement with the exact SAPT0 answer.
- The single-signed dispersion bias is measured but not explained.
