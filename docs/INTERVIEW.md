# Interview notes — protein-ligand energetics (M0–M4)

Not a summary of the README. These are the things worth being able to say out loud, the places
someone will push, and the answers that are actually defensible.

## The project in 90 seconds

"AP-Net is a neural network that predicts SAPT0 interaction energies and their four physical
components. I scored its eight pretrained ensembles against the published SAPT0 labels for S66x8 —
66 dimers at eight separations each — and the total-energy MAE came out at 1.172 kcal/mol, against
3.955 for predicting zero.

But the interesting part wasn't the MAE. Three things had to be settled before it meant anything.
First, whether S66x8 is actually out-of-sample for those weights — AP-Net ships its training data,
so I could check rather than assume, and it turns out 17 of 66 dimers have neither monomer in
training. Second, which SAPT0 grouping convention the labels use, because the four components are
sums of individual terms and the assignment is a convention nobody documents. Third, whether the
labels are sharp enough to carry the conclusions, which I checked by recomputing 28 of them with
Psi4.

That last check overturned one of my own readings, which is the part I'd most want to talk about."

## The question, in one breath

Does a pretrained interaction-energy model reproduce its reference method — and can you tell, given
that the reference itself disagrees with a fresh calculation?

## Decisions and what they cost

| decision | why | what it cost |
|---|---|---|
| Identify monomers by bond graph, never by dimer name | `NeopentanePentane` stores pentane in slot A; the name would mislabel which monomer is novel | a Weisfeiler-Lehman hash and a bond-perception step |
| Report novelty *within* S66 category | dispersion has 0 pair-seen dimers and hbond has 8 — the axes aren't crossed | cells of 1–3 dimers, several too small to claim |
| Normalise error by interaction strength | absolute error tracks how strong the interaction is | two tables instead of one |
| Count dimers, not rows, for group size | 8 separations of one dimer are the same chemistry | four cells flagged that looked adequate before |
| Freeze the M3 subset before computing it | otherwise the choice drifts toward rows that reproduce well | committed a cost estimate that turned out 1.7× low |
| Settle the convention by measurement, not documentation | the labels don't say, and the docs don't either | one extra Psi4 run with all terms captured |

## Four questions this invites

**"Your MAE is 1.17 — is that good?"**
Against predicting zero at 3.955, it's 3.4× better, so the model is doing real work. But the more
useful framing is that 89% of it is a *bias*, not scatter — +1.045 toward underbinding. A model
that's wrong by a consistent offset is a different problem from one that's noisy, and it's the
easier one to fix. The ensemble doesn't know about it: its eight members disagree by 0.455 against
a real error of 1.172, so the spread underestimates the error 2.6× because every member shares the
bias. That's the general trap with ensemble uncertainty — it measures variance, and bias isn't
variance.

**"How do you know S66x8 wasn't in the training data?"**
I checked rather than trusting the framing. AP-Net ships the splits its training script reads. I
hashed every monomer's bond graph and compared pairs: 10 of the 66 dimers have their exact monomer
pair in training, 17 have neither monomer. For geometric near-duplicates I built a contact
fingerprint from sorted inverse intermolecular distances and found no S66x8 row within half its own
separation step of any training dimer. What I *can't* establish is that the shipped weights are the
ones the paper reported — there's no published checksum, and that rests on the directory naming.
It's an open issue rather than something I've papered over.

**"Why does your error get smaller at larger separations?"**
It doesn't, relative to what's being predicted — and this is the one I'd lead with. Absolute MAE
falls monotonically, 2.144 at 0.90× equilibrium down to 0.523 at 2.00×, which looks like the model
is most accurate far apart. Divide by interaction strength and it's U-shaped: best 0.207 at 1.10×,
worst **0.604 at 2.00×**, where a 0.523 error sits on a 0.865 kcal/mol interaction. At long range
the model is predicting a small number badly. The absolute view inverts the conclusion, which is
why both tables are in the report.

**"You withdrew a claim. What happened?"**
I reported AP-Net's dispersion error, 0.067 kcal/mol, as sitting on the label floor of 0.064 —
meaning you couldn't tell it apart from the references disagreeing with each other. The measurement
was right; the floor was wrong. 0.064 was the *exchange* residual on a single dimer, and the
label disagreement has two separate mechanisms: an exchange↔induction partition worth about 0.03,
and a dispersion offset worth a tenth of that. I'd applied one component's floor to a different
component. Dispersion's own residual is 0.0035 median, so AP-Net's error is about 4× its floor, not
1.05×. The fix was per-component floors measured on the same quantity they're applied to, and the
code now raises instead of falling back to a shared value — because the fallback is what caused it.

## Numbers worth remembering

| | |
|---|---|
| total MAE / predict-zero | 1.172 / 3.955 kcal/mol |
| bias as a share of MAE | 89% (+1.045), toward underbinding |
| best, worst component | dispersion 0.067, electrostatics 0.997 |
| ensemble spread vs real error | 0.455 vs 1.172 — a 2.6× underestimate |
| hbond-unseen failure | 7.644 kcal/mol = 48% of the interaction energy, on 3 dimers |
| relative error, best and worst separation | 0.207 at 1.10×, 0.604 at 2.00× |
| label reproduction, 28 rows | 0.017 kcal/mol max, 0.0035 median |
| failure vs reference uncertainty | ≥ 807× (median 2168×) |
| convention identification | Psi4's own grouping, runner-up 35× worse |
| training data, actual size | 9,478 + 498 dimers — not 1.5M |
| novelty split of S66 | 10 pair-seen / 25 both / 14 one / 17 unseen |
| cost | AP-Net inference 12 min; Psi4 subset 1.84 h on 12 threads |

## Weak points to own first

Say these before you're asked.

- **The strongest claim rests on three dimers.** The 48% failure is real and 807× the reference
  uncertainty, but S66x8 contains only three unseen hydrogen-bonded dimers. It's suggestive, not
  established, and it's flagged in the data, the report and an open issue.
- **The dispersion anomaly is unexplained.** Relative error *falls* as novelty rises, which is
  backwards. I ruled out the labels as the cause (≥ 79× the residual) and stopped there rather than
  inventing a mechanism.
- **The single-signed dispersion offset is measured, not understood.** Local dispersion is more
  negative than the label on 28 of 28 rows. One sign means it isn't noise, but I can't say whether
  it's an auxiliary basis, a frozen-core setting or a Psi4 version difference, because the original
  inputs aren't published.
- **The cost model underpredicted by 1.7×.** I forecast 0.90 h from an atom-count power law and it
  took 1.84. Uracil dimers have the same atom count as benzene dimers but more heavy atoms, hence
  more basis functions. The refitted law (n_bf^1.94) describes this run; it hasn't forecast anything.
- **One benchmark, one code, one version.** "Reproduces" means two SAPT0 runs agreeing with each
  other, which is weaker than agreeing with the exact answer.

## Commands

```bash
export PLE_RAW=<AP-Net download>   PLE_ENVS=<psi4 and apnet environments>
python scripts/run_m1_overlap.py --config configs/m1_overlap.yaml
python scripts/run_m1_curate.py  --config configs/m1_curate.yaml
python scripts/run_m1_convention.py
python scripts/run_m2.py
python scripts/run_m3_select.py && python scripts/run_m3_analyse.py
pytest -q                                   # 171 tests, no Psi4 or TensorFlow needed
```

The two heavyweight steps — AP-Net inference and the Psi4 reproduction — ran once each and their
outputs are committed, so everything above is reproducible without TensorFlow or Psi4.
