# How well do pretrained AP-Net interaction energies match SAPT0 references?

Fahim Jahingir · December 2026 · [`fahimjahingir-arch/protein-ligand-energetics`](https://github.com/fahimjahingir-arch/protein-ligand-energetics)

## Abstract

AP-Net ([Glick et al. 2020](https://doi.org/10.1063/5.0011521)) predicts SAPT0 interaction
energies and their four components from atom-pair features. This report scores its eight pretrained
model ensembles against the published SAPT0/jun-cc-pVDZ labels for S66x8 — 66 dimers at eight
separations — and then asks whether those labels are sharp enough to support the conclusions.

On all 528 rows the total-energy MAE is **1.172 kcal/mol** against 3.955 for predicting zero. Most
of it is a single-signed bias: +1.045, toward underbinding. Dispersion is the best component at
0.067 and electrostatics the worst at 0.997.

Two conclusions needed the references checked before they could be stated. Recomputing 28 rows with
Psi4 1.11 reproduced every total to within **0.017 kcal/mol**, so AP-Net's failure on
hydrogen-bonded dimers built from unseen monomers — 48% of the interaction energy — is at least
**807×** the reference's own uncertainty. That failure is the model's.

A third conclusion did not survive the check, and is withdrawn here.

## 1. What makes this question harder than it looks

Three things have to be settled before an MAE means anything, and none is given by the dataset.

**Is the benchmark out-of-sample?** AP-Net ships its training data, so this is checkable rather
than assumable. It is not 1.5M dimers as the repository's framing suggests: 9,478 training and 498
validation dimers, and N-methylacetamide appears in every one of the 7,405 non-side-chain training
rows. Identifying each monomer by its bond graph — never by the dimer's name, since
`NeopentanePentane` stores pentane in slot A — gives 10 S66 dimers whose exact monomer pair was
trained on, 25 with both monomers seen separately, 14 with one, and 17 with neither. No S66x8 row
sits within half its own separation step of a training geometry.

**Which grouping convention do the labels use?** SAPT0's four reported components are sums of
individual terms, and the assignment is a convention: exchange-induction may be reported inside
induction or inside exchange, exchange-dispersion inside dispersion or exchange, δHF inside
induction or nowhere. The labels do not say. Comparing a predicted component against a published
one is meaningless until this is known.

**Is novelty confounded with anything?** It is. Of the 23 dispersion-dominated dimers, **zero** have
their monomer pair trained on and 11 have neither monomer; of the 23 hydrogen-bonded ones, 8 are
pair-seen and 3 unseen. An error that grows with novelty is also a move from hydrogen bonds to
dispersion.

## 2. Settling the convention, by measurement

Each candidate convention moves a specific, calculable amount of energy between components, so the
question is decidable from data. One dimer was recomputed with every individual SAPT term captured,
and all four conventions scored against the published labels:

| convention | max \|Δ\| kcal/mol |
|---|---|
| **`psi4_sapt0`** | **0.0155** |
| `exch_disp_in_exch` | 0.5422 |
| `no_delta_hf` | 1.4298 |
| `exch_ind_in_exch` | 2.6791 |

The labels use Psi4's own grouping, and the runner-up is 35× worse. The residual is not itself a
convention difference: the smallest term any convention moves is 0.54 kcal/mol, twenty times the
0.0155 residual, and independently, every convention leaves electrostatics + exchange + induction
untouched — a quantity the two codes agree on to 5 × 10⁻⁸.

M3 later confirmed this on all 16 rows at 0.90× and 1.00×, each identifying Psi4's grouping by at
least 10×. At 2.00× the regrouping terms shrink to between 10⁻⁵ and 0.007, so 11 of 12 rows there
cannot distinguish any convention and are reported as undecided rather than as agreement.

## 3. The result

Ensemble means over eight members per component, 528 rows:

| component | MAE | bias | predict-zero | predict-mean |
|---|---|---|---|---|
| electrostatics | 0.997 | +0.871 | 5.292 | 4.723 |
| exchange | 0.271 | −0.031 | 5.873 | 5.508 |
| induction | 0.270 | +0.221 | 1.611 | 1.686 |
| dispersion | **0.067** | −0.016 | 2.931 | 2.084 |
| **total** | **1.172** | +1.045 | 3.955 | 2.798 |

**The error is a bias, not scatter.** The total's bias is 89% of its MAE, and electrostatics
accounts for most of it. AP-Net systematically predicts a weaker interaction than SAPT0 does.

**The ensemble does not know this.** Its eight members disagree by 0.455 kcal/mol on the total
against an actual error of 1.172 — a 2.6× underestimate of its own error, because every member
shares the bias. An ensemble spread is a measure of variance, and this error is not variance.

## 4. Where it fails, once normalised

Absolute error tracks interaction strength: the strongest hydrogen bonds in S66 are ten times the
size of the weakest dispersion complexes. Reporting error relative to interaction strength changes
two conclusions.

**Separation.** Absolute MAE falls monotonically from 2.144 at 0.90× to 0.523 at 2.00×, which reads
as "most accurate far apart". Relative error is U-shaped — 0.497 at 0.90×, best at **0.207** at
1.10×, and worst at **0.604** at 2.00×, where a 0.523 kcal/mol error sits on a 0.865 kcal/mol
interaction. The absolute view inverts the conclusion.

**Novelty, inside each interaction type.** Group sizes count dimers, not rows: each dimer
contributes eight separations of the same chemistry, so a cell with 24 rows may hold 3 dimers.

| category | novelty | dimers | MAE | MAE / strength |
|---|---|---|---|---|
| hbond | pair seen | 8 | 1.093 | 0.177 |
| hbond | both monomers seen | 11 | 1.037 | 0.219 |
| hbond | **unseen** | *3* | **7.644** | **0.476** |
| dispersion | both monomers seen | 5 | 1.259 | **0.831** |
| dispersion | one monomer seen | 7 | 0.667 | 0.282 |
| dispersion | unseen | 11 | 0.438 | 0.222 |
| mixed | pair seen | *2* | 0.312 | 0.120 |
| mixed | **unseen** | *3* | 1.039 | 0.527 |

For hydrogen-bonded and mixed dimers the novelty effect survives normalisation: relative error
roughly triples from pair-seen to unseen. The three unseen hydrogen-bonded dimers are built from
uracil and acetic acid, the two monomers absent from training, and AP-Net misses them by **48% of
the interaction energy**.

For dispersion it runs backwards. The worst relative error anywhere is dispersion with *both*
monomers seen, improving monotonically as the chemistry becomes less familiar. Nothing here
explains that, and it is reported as an anomaly rather than a finding
([issue #1](https://github.com/fahimjahingir-arch/protein-ligand-energetics/issues/1)).

## 5. Checking the references, and withdrawing a claim

28 rows from 12 dimers were recomputed with Psi4 1.11 SAPT0/jun-cc-pVDZ. The subset was chosen by
which claim it tested rather than by cost, and **frozen and committed before any of it was
computed**, so the choice could not drift toward rows that reproduce well.

Totals reproduce to 0.017 kcal/mol at worst, 0.0035 median. The disagreement has two independent
parts:

1. **A pure exchange↔induction partition.** The two residuals are equal and opposite, and their sum
   with electrostatics agrees to 10⁻⁶ on every row — about 0.03 at 0.90×, 0.02 at 1.00×, ≤ 0.001 at
   2.00×.
2. **A single-signed dispersion offset**, local more negative than the label on **28 of 28 rows**.
   One sign, so not noise. The cause is unknown and settling it needs the original input settings,
   which are not published.

This licenses the failure claims: on the hbond-unseen rows AP-Net's error is at least 807× the
residual (median 2168×), and on the dispersion anomaly at least 79×. Both belong to the model.

**It also withdrew one of this project's own readings.** M2 reported AP-Net's dispersion MAE of
0.067 as sitting on a 0.064 kcal/mol label floor and therefore indistinguishable from reference
ambiguity. The measurement was right; the floor was wrong. 0.064 is the *exchange* residual on one
dimer, and the two mechanisms above have different sizes — applying the exchange figure to
dispersion overstated dispersion's floor five-fold. Against its own measured residual, AP-Net's
dispersion error is about 4× the floor and a median 30× the row-by-row residual. The labels resolve
it comfortably. Dispersion is still AP-Net's best component by a wide margin; it is simply not at
the floor.

Each component now carries its own measured floor, and the code refuses to score a component that
has none rather than falling back to a shared value — the fallback being exactly what produced the
bad claim.

## 6. What this is not

- **Not a verdict on AP-Net.** It is a measurement of eight pretrained ensembles on one benchmark
  the authors did not train on. The paper's own reported numbers were not reproduced; that needs the
  paper's test split, not S66x8.
- **Not a statement about proteins.** S66x8 is small organic dimers. The project's name describes
  the motivation, not the data.
- **Not independent evidence across novelty cells.** The two cells carrying the strongest claim hold
  three dimers each, flagged throughout
  ([issue #2](https://github.com/fahimjahingir-arch/protein-ligand-energetics/issues/2)).
- **Not verified provenance.** The 32 weight files are fingerprinted but match no published
  checksum; that they are the paper's models rests on their naming
  ([issue #3](https://github.com/fahimjahingir-arch/protein-ligand-energetics/issues/3)).
- **Not an absolute reference.** "Reproduces" means two SAPT0 runs agreeing, not agreement with the
  exact SAPT0 answer.

## 7. What would change the conclusion

| finding | what would overturn it |
|---|---|
| hbond-unseen failure | the same test on a benchmark with more unseen hydrogen-bonded dimers |
| underbinding bias | evidence it is specific to S66x8's geometries rather than the model |
| dispersion anomaly | showing the five both-seen dispersion dimers differ in something other than novelty |
| labels are sharp | the original Psi4 settings, which would explain the single-signed dispersion offset |

## 8. Reproducing this

```bash
export PLE_RAW=<where the AP-Net download landed>
export PLE_ENVS=<directory holding the psi4 and apnet environments>

python scripts/run_m1_overlap.py --config configs/m1_overlap.yaml    # 13 s
python scripts/run_m1_curate.py  --config configs/m1_curate.yaml     # 3 s
python scripts/run_m1_convention.py                                  # < 1 s
python scripts/run_m2.py                                             # 2 s
python scripts/run_m3_select.py                                      # < 1 s
python scripts/run_m3_analyse.py                                     # 2 s
```

Two steps are not in that list because they need a GPU-free but heavyweight environment and run
once: AP-Net inference (TensorFlow 2.15, ~12 min, outputs committed under `results/m2/raw/`) and the
Psi4 reproduction (`scripts/run_m3_compute.py`, 1.84 h on 12 threads, inputs and outputs committed
under `results/m3/`). 171 tests run on every push and need neither.

AP-Net states no licence upstream, so its source, weights and dimer pickles are never committed
here. `results/m1/provenance.json` fingerprints all 36 inputs — 63.2 MB — with paths relative to
named roots, so a reader can establish they fetched the same bytes.

## Data

- **AP-Net** source, pretrained weights and S66x8 dimers: `github.com/zachglick/AP-Net` at pinned
  commit `e477fff`, tarball SHA-256 `b0dc0e28…`. Glick ZL, Metcalf DP, Koutsoukas A, Spronk SA,
  Cheney DL, Sherrill CD. *J Chem Phys* **153**, 044112 (2020).
  [doi:10.1063/5.0011521](https://doi.org/10.1063/5.0011521)
- **S66x8 geometries**: Řezáč J, Riley KE, Hobza P. *J Chem Theory Comput* **7**, 2427–2438 (2011).
  [doi:10.1021/ct2002946](https://doi.org/10.1021/ct2002946)
- **Psi4 1.11** for the local SAPT0 references.
