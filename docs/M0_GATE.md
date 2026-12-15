# M0: the feasibility gate, in prose

The machine-readable version is `results/m0/gate.json`; this is what a reader needs that JSON
cannot carry - what was tried, what nearly stopped it, and what each verdict commits the
project to. Every number here was produced by `scripts/run_m0.py` on the date recorded in that
file.

## Why there is a gate at all

The roadmap's plan depends on two pieces of software behaving on a Windows desktop with no GPU:
Psi4, to produce SAPT0/jun-cc-pVDZ references, and AP-Net, a 2020 neural network whose
pretrained weights are the object of study. Either could have been unavailable, and the honest
responses differ: without AP-Net the project compares against *published* predictions and says
so; without Psi4 it cannot generate references at all. Deciding that after sinking a week into
the dataset would have been expensive, so the gate runs first and the fallback is chosen by a
rule (`gate.decide`) written before the checks ran.

## What was tried, in order

**1. A Linux environment.** Psi4 has no Windows build. WSL2 (Ubuntu 24.04) was already present,
with 14 cores and 31 GB of RAM visible to it, so both probe environments live there and the
gate reaches them with `wsl -e bash -lc`. No conda was installed on either side; micromamba was
fetched into the WSL home directory, which keeps a 3.5 GB dependency out of both the repository
and the OneDrive-synced control folder.

**2. Psi4.** `micromamba create -c conda-forge psi4 python=3.11` resolved and installed without
incident (1.9 GB, Psi4 1.11). A SAPT0/jun-cc-pVDZ calculation on a water dimer returned
components that sum to the reported total to 9e-16 kcal/mol and carry the signs a bound dimer
must have: positive exchange, negative induction and dispersion. One API wrinkle was worth
recording: `psi4.variables()` does not exist in 1.11; the scalar variables are
`psi4.core.variables()`.

**3. AP-Net.** This is where the project could have died. The repository was last pushed in
**June 2020** and asks for "tensorflow 2.1.0 or newer", which reads as reassuring and is not:
its 32 pretrained models are Keras **`.h5`** files, and Keras 3 - the default in every
TensorFlow from 2.16 onwards - refuses to load legacy H5 models of this kind. Installing
"a current TensorFlow" therefore produces a blocked gate. The route that works is to pin
**TensorFlow 2.15.1**, the last release whose bundled Keras is still 2.x: with it, `Disp_paper1`
(107,029 parameters) loads in 0.67 s and completes a forward pass on inputs of its own declared
shapes. This is recorded as a dependency constraint rather than a passing note, because it will
not improve with time - the next person to try `pip install tensorflow` will hit it.

**4. The published labels.** AP-Net ships its datasets as pandas pickles written in 2020. They
still load under pandas 2.2.3. S66x8 holds **528 dimers** with all five SAPT0 labels, and the
four components sum to the published total to 7e-15 kcal/mol across every row. One trap: the
column names are capitalised (`Elst`, `Exch`) in this dataset while the README writes them
lower-case, so a case-sensitive lookup silently finds no components and reports only totals.
The probe folds the case, and a test pins both spellings.

**5. The cross-check.** Three dimers spanning the set - the 6-atom water dimer at 0.9x
equilibrium separation, a 17-atom methanol-pyridine pair at 1.5x, and the 34-atom pentane dimer
that is the largest and most dispersion-dominated in S66x8 - were exported from the dataset's
own geometries and recomputed locally.

| dimer | total error | elst | exch | ind | disp |
|---|---|---|---|---|---|
| WaterWater (6 atoms) | -0.0010 | -0.0006 | **-0.0150** | **+0.0155** | -0.0010 |
| MeOHPyridine (17) | -0.0007 | -0.0011 | -0.0018 | +0.0029 | -0.0007 |
| PentanePentane (34) | -0.0124 | +0.0035 | **-0.0643** | **+0.0608** | -0.0124 |

Totals match to 0.0124 kcal/mol at worst. The components match less well, and the pattern is
the finding: in all three dimers the exchange and induction errors are of **opposite sign and
nearly equal magnitude**, so they cancel in the sum. That is what a different partition of the
exchange-induction term looks like - the same physics, split differently between two
components - and not what an error in geometry, basis or units looks like, since those would
move the total. The gate therefore holds totals to 0.05 kcal/mol and components to 0.10, and M2
must state which convention each number came from before comparing components at all.

**6. The budget.** 117.5 s per dimer on average over the three (4-239 s, rising steeply with
atom count): about **61 dimers per 2-hour run**, and **17.2 hours** for all 528. So M3's
reproduction subset is tens of dimers chosen deliberately, not the whole set, and M1 should use
the published labels as its references - which is exactly what the cross-check licenses.

## Decisions this commits the project to

| decision | alternative | why | cost |
|---|---|---|---|
| Pin TensorFlow 2.15.1 | use a current TensorFlow and convert the weights | conversion would need the original model definition and risks silently altering what is being evaluated; the point is to evaluate *the published model* | a frozen, ageing dependency, documented as such; it will eventually need the conversion anyway |
| Use the published S66x8 labels as references | recompute all 528 locally | reproduced to 0.0124 kcal/mol on a spanning sample, at 17.2 h for the full set | the labels' provenance is AP-Net's, not ours; the cross-check subset is what backs them |
| Keep both environments outside the repository, downloaded at run time | vendor the weights and data | the upstream repository states **no licence**; redistributing 33 MB of someone's models and data without one is not defensible | the project cannot be run from a clone alone; the manifest records the pinned commit and checksum |
| Probes shell out and print one JSON line | import Psi4 and TensorFlow directly | they cannot coexist in one environment here, and CI has neither; the split is what lets the decision rules be tested | an interpreter boundary to cross, and payload parsing to get right |
| Verdicts are `pass` / `degraded` / `blocked` | pass/fail | "works, but not as assumed" is the common case and deserves to survive into the plan rather than be rounded to one of the extremes | one more state to reason about in the decision rule |

## What the gate did not settle

- **Train/test overlap.** AP-Net's published models were trained on 1.5M dimers, and whether
  those overlap S66x8 is not answered here. If they do, this benchmark measures memorisation.
  It is M1's first task and the project's main threat.
- **The featuriser.** The gate called a loaded model on zero-filled inputs of its own declared
  shapes, which tests the graph, not the chemistry. Producing real atom-pair descriptors
  through AP-Net's own code is M2.
- **Which SAPT0 convention the published labels used.** The cancelling exchange/induction
  errors point at one answer; confirming it needs AP-Net's own paper and Psi4's documentation,
  and matters only when components are compared, so it is M2's problem with a note already in
  place.
