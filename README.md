# Protein-ligand interaction energetics: a feasibility-gated benchmark

[![tests](https://github.com/fahimjahingir-arch/protein-ligand-energetics/actions/workflows/tests.yml/badge.svg)](https://github.com/fahimjahingir-arch/protein-ligand-energetics/actions/workflows/tests.yml)

**Question:** how well do pretrained [AP-Net](https://github.com/zachglick/AP-Net) interaction
energies match SAPT0/jun-cc-pVDZ references across dimer types and separations - in total, and
component by component?

**Status: complete.** M0-M4 done; see [`REPORT.md`](REPORT.md) for the full write-up and
[`docs/INTERVIEW.md`](docs/INTERVIEW.md) for the decisions behind it.

**M2:** AP-Net's total-energy MAE on S66x8 is 1.172 kcal/mol, compared with 3.955 for predicting
zero. Most of that error is a bias, toward underbinding. The model also fails on hydrogen-bonded
dimers whose monomers it never saw: the error there is 48% of the interaction energy. Details:
[`docs/M2_APNET.md`](docs/M2_APNET.md).

**M3:** Psi4 was rerun on 28 published labels, chosen before any were computed. Every total
reproduced to within 0.017 kcal/mol, so the labels are sharp enough to support M2's failure
claims: on those rows AP-Net's error is at least 807x the residual. One M2 reading is withdrawn.
Dispersion error does *not* sit on the label floor; it is a median 30x the dispersion residual.
Details: [`docs/M3_REPRODUCTION.md`](docs/M3_REPRODUCTION.md).

**M1 overlap check: S66x8 is out-of-sample.** AP-Net's shipped training and validation data
hold 9,976 dimers. 10 of the 66 S66 dimers have their monomer pair in that data, but **none of
the 528 S66x8 points has a geometric near-duplicate there**: the nearest is 0.56 of S66x8's own
separation step away. The catch is that novelty is confounded with interaction type: 8 of the
10 pair-seen dimers are hydrogen-bonded, and 11 of the 17 fully unseen dimers are
dispersion-bound. So M2 must compare novelty classes *within* S66 categories. Details: [`docs/M1_OVERLAP.md`](docs/M1_OVERLAP.md).

![nearest training neighbour per S66x8 point](results/m1/overlap_nn.png)

M0 exists because the rest of the project is only worth planning if two things run on this
machine: a quantum-chemistry code that can produce SAPT0 references, and a 2020-vintage neural
network whose weights were saved in a Keras format that current versions refuse to read. Both
are now measured rather than assumed, by code in this repository
(`python scripts/run_m0.py`), and the gate writes its own verdicts and the plan they imply.

> Research/education project. Interaction energies here are gas-phase dimer calculations on
> published geometries; nothing in this repository is a binding-affinity or drug-design claim.

## What the gate found

Every number below comes from `results/m0/`, produced by the run recorded in
`results/m0/gate.json`.

| check | verdict | what it measured |
|---|---|---|
| `psi4_sapt0` | pass | Psi4 1.11 computes SAPT0/jun-cc-pVDZ; components close and carry physical signs |
| `apnet_inference` | pass | the 2020 `.h5` weights load and run a forward pass under TensorFlow 2.15 / Keras 2.15 |
| `dataset_labels` | pass | AP-Net's published S66x8 labels read, and their components sum to their totals |
| `reference_crosscheck` | pass | locally recomputed SAPT0 reproduces the published labels |
| `compute_budget` | pass | 117.5 s per dimer on average: ~61 dimers per 2-hour run, 17.2 h for all 528 |

**The decision: the roadmap's full plan stands** - M1 dataset, M2 AP-Net inference, M3 a Psi4
reproduction subset. The fallbacks the gate was written to choose between (scoring published
predictions only, or computing references without predictions) are not needed, and the rule
that would have selected them is in `gate.decide`, not in a paragraph.

### The cross-check that mattered most

Reproducing a published label locally is what decides the project's cost. If the labels can be
reproduced, M1 uses the 528 published S66x8 energies as references and local calculation is
reserved for a subset; if not, every reference has to be computed here - a measured 17.2 hours of CPU
for all 528 - and the project becomes something else.

Three dimers spanning the size and interaction range were recomputed from the dataset's own
geometries (`results/m0/crosscheck.json`):

| dimer | atoms | separation | published total | local total | total error | worst component error | seconds |
|---|---|---|---|---|---|---|---|
| WaterWater | 6 | 0.90x | -4.8013 | -4.8023 | -0.0010 | 0.0155 | 31 |
| MeOHPyridine | 17 | 1.50x | -3.4781 | -3.4788 | -0.0007 | 0.0029 | 83 |
| PentanePentane | 34 | 0.90x | -0.8877 | -0.9001 | -0.0124 | 0.0643 | 239 |

Totals in kcal/mol; separation is a multiple of the S66 equilibrium distance. Wall clock is
12 threads on a desktop CPU, no GPU.

**Totals agree to ~0.001-0.01 kcal/mol.** The individual components agree less well, and the
pattern is informative rather than alarming: the exchange and induction errors are of opposite
sign and nearly equal magnitude, which is the signature of a different split of the
exchange-induction term between the two components rather than of a different calculation. The
sum is unaffected, which is why the gate holds totals to a tighter tolerance (0.05 kcal/mol)
than components (0.10), and why M2 will state which convention each number came from.

## Why the gate is code, not a paragraph

A feasibility note in a README is read once. This one reruns, which matters because every
verdict here depends on dependency versions that move:

- each check records its question, verdict, evidence and wall clock (`results/m0/gate.json`);
- the thresholds that turn evidence into verdicts live in `probes.py` as named constants, and
  are unit-tested against recorded payloads - so CI protects the *rules*, not just the code;
- the fallback plan is produced by `gate.decide`, which reads only verdicts. A check that is
  missing entirely is never treated as a pass: silence is not success;
- probes run in interpreters this package cannot import (Psi4 and TensorFlow live in separate
  multi-gigabyte environments, reached through WSL because Psi4 has no Windows build), so the
  running layer is thin and the interpreting layer is pure.

## Environment, and what is deliberately not here

| piece | where | why |
|---|---|---|
| Psi4 1.11 | a conda environment in WSL (~1.9 GB) | no Windows build; conda-forge is the supported route |
| TensorFlow 2.15.1 / Keras 2.15 | a second WSL environment (~1.6 GB) | **Keras 3 cannot load AP-Net's 2020 `.h5` weights**; 2.15 is the last release whose default Keras still can |
| AP-Net source, weights and datasets (33 MB) | downloaded at run time outside the repository | the upstream repository states **no licence**, so nothing from it is redistributed here |

The pinned upstream commit and the archive's SHA-256 are recorded in `results/m0/gate.json`.
Nothing in this repository requires Psi4 or TensorFlow to be installed: `pip install -e ".[dev]"`
and `pytest` need only `pyyaml`, `numpy` and `pytest`, which is what lets the test suite run in CI.
The M1 script additionally needs `pandas` and `matplotlib` (`pip install -e ".[analysis]"`).

## Reproduce

**Windows (PowerShell), with WSL for the probe environments**

```powershell
py -3 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
python scripts\run_m0.py --config configs\m0_gate.yaml
pip install -e ".[analysis]"
python scripts\run_m1_overlap.py --config configs\m1_overlap.yaml
```

**macOS / Linux**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python scripts/run_m0.py --config configs/m0_gate.yaml   # set use_wsl: false in the config
pip install -e ".[analysis]"
python scripts/run_m1_overlap.py --config configs/m1_overlap.yaml   # set apnet_repo to your download
```

Set the two interpreter paths in `configs/m0_gate.yaml` to your own Psi4 and TensorFlow
environments. `--reuse` re-reads the recorded probe payloads in `results/m0/raw` instead of
rerunning them, which is what you want when only the report changed; the SAPT0 calculations
themselves take minutes each.

## Layout

```
src/plenergetics/
  units.py        hartree <-> kcal/mol
  sapt.py         the four SAPT0 components, closure, sign checks, comparison
  gate.py         Check, verdicts, the decision rule, the report writer
  probes.py       running probes (thin) and interpreting them into verdicts (pure, tested)
  probe_scripts/  the scripts that run inside the Psi4 and TensorFlow environments
  pipeline.py     the M0 run, with a cache so a report rebuild costs nothing
  overlap.py      bond-graph monomer identity, contact fingerprints, novelty classes
scripts/run_m0.py   M0 entry point
scripts/run_m1_overlap.py  M1 train/test overlap check
configs/m0_gate.yaml  interpreter paths, which dimers to cross-check, thresholds
tests/              74 tests; no network, no Psi4, no TensorFlow
results/m0/         gate.json, crosscheck.json, and every raw probe payload
results/m1/         overlap summary, per-dimer table, monomer counts, figure
```

## Tests

74 tests, and they run without Psi4, TensorFlow, WSL or a network. What they pin is the
reasoning: that a SAPT0 decomposition whose components do not sum to its total is reported as
degraded rather than passed; that a *flipped* sign convention is caught even though it preserves
closure; that the published labels' column names may be capitalised or not; that a Keras 3 load
failure reads as blocked; that a large component disagreement with agreeing totals is degraded,
not blocked; that a slow machine is a planning constraint rather than an impossibility; and that
a check which never ran is never counted as a pass.

## Data and licensing

- **AP-Net** - Glick ZL, Metcalf DP, Koutsoukas A, Spronk SA, Cheney DL, Sherrill CD.
  *AP-Net: An atomic-pairwise neural network for smooth and transferable interaction
  potentials.* J Chem Phys 153, 044112 (2020).
  [doi:10.1063/5.0011521](https://doi.org/10.1063/5.0011521). Source, pretrained weights and
  datasets from [github.com/zachglick/AP-Net](https://github.com/zachglick/AP-Net), pinned at
  commit `e477fff`. **That repository states no licence**: it is used here for non-commercial
  research with attribution, nothing from it is redistributed, and it is downloaded at run time
  into a directory outside this repository.
- **S66x8** - Řezáč J, Riley KE, Hobza P. *S66: A well-balanced database of benchmark
  interaction energies.* J Chem Theory Comput 7, 2427-2438 (2011).
  [doi:10.1021/ct2002946](https://doi.org/10.1021/ct2002946). The geometries underlying the
  AP-Net dataset used here.
- **Psi4** - Smith DGA et al. *Psi4 1.4: Open-source software for high-throughput quantum
  chemistry.* J Chem Phys 152, 184108 (2020).
  [doi:10.1063/5.0006002](https://doi.org/10.1063/5.0006002). Version 1.11 was used.

Code in this repository is MIT licensed (see `LICENSE`). The datasets and the upstream model
weights are not covered by it.

## What is still open

- **REPORT.md** and an interview cheat sheet, which bring M0-M3 together.
- The open issues: the dispersion anomaly (#1, which M3 shows is not a label artefact), the
  three-dimer limit (#2) and the unverified weights (#3).
- One finding from M3 is still unexplained. The local dispersion is more negative than the
  published label on all 28 recomputed rows.
