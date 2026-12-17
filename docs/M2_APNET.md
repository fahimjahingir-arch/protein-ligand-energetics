# M2: how well do the pretrained AP-Net models match SAPT0 on S66x8?

Inference ran once in a separate TensorFlow 2.15 environment through **AP-Net's own
`infer_sapt.py` and its own featuriser** — M0 had only exercised the graph on zero-filled inputs,
which proves the weights load but measures nothing. Its prediction arrays are committed under
`results/m2/raw/`; scoring reads those and needs no TensorFlow:

```
python scripts/run_m2.py
```

528 rows, 66 dimers, all eight ensemble members per component.

## The headline

| component | MAE | bias | floor | × its floor | predict-zero MAE |
|---|---|---|---|---|
| electrostatics | **0.997** | +0.871 | 0.017 | 58.6 | 5.292 |
| exchange | 0.271 | −0.031 | 0.034 | 8.0 | 5.873 |
| induction | 0.270 | +0.221 | 0.037 | 7.3 | 1.611 |
| dispersion | **0.067** | −0.016 | 0.017 | **3.9** | 2.931 |
| total | 1.172 | +1.045 | 0.017 | 68.9 | 3.955 |

AP-Net beats predicting zero by 3.4× on the total and 44× on dispersion, so the model is doing
real work. Two things stand out beyond that.

**Correction (2026-12-17): the dispersion claim below is withdrawn.** This document originally
reported that AP-Net's dispersion MAE of 0.067 "sits exactly on the systematic floor" of 0.064 and
so could not be distinguished from ambiguity in the labels. That was wrong, and the error was in
the floor rather than the measurement.

0.064 is the **exchange** residual on a single dimer (PentanePentane, in M0). The label
disagreement has two independent parts — a pure exchange↔induction partition, and a much smaller
single-signed dispersion offset — so one number cannot stand for all four components. M3
recomputed 28 rows and measured dispersion's own residual at a median of 0.0035 and a maximum of
0.017. Against that, AP-Net's dispersion error is about **4× its floor** (and a median 30× the
residual row by row), so the labels resolve it comfortably.

Dispersion is still by far AP-Net's best component — 44× better than predicting zero, and the only
one within a factor of five of the reference's own precision. It is simply not at the floor.
See `docs/M3_REPRODUCTION.md`.

**The error is a bias, not scatter.** The total's bias (+1.045) is 89% of its MAE (1.172), and
electrostatics is +0.871 of 0.997. A positive error means a weaker predicted interaction, so
AP-Net systematically **underbinds**. The eight ensemble members disagree by only 0.455 kcal/mol
on the total, against an actual error of 1.172 — the ensemble underestimates its own error by
2.6×, which is the usual way an ensemble spread misleads when every member shares a bias.

## Novelty, within interaction type

Novelty and interaction type are confounded in this benchmark — of 23 dispersion dimers 0 are
pair-seen and 11 unseen; of 23 hydrogen-bonded ones 8 are pair-seen and 3 unseen — so error is
reported inside each category. Absolute MAE is reported beside error **relative to interaction
strength**, because the strongest hydrogen bonds are ten times the size of the weakest dispersion
complexes and absolute error tracks that.

| category | novelty | dimers | MAE | MAE / strength |
|---|---|---|---|---|
| hbond | pair seen | 8 | 1.093 | 0.177 |
| hbond | both monomers seen | 11 | 1.037 | 0.219 |
| hbond | one monomer seen | *1* | 5.354 | 0.317 |
| hbond | **unseen** | *3* | **7.644** | **0.476** |
| dispersion | both monomers seen | 5 | 1.259 | **0.831** |
| dispersion | one monomer seen | 7 | 0.667 | 0.282 |
| dispersion | unseen | 11 | 0.438 | 0.222 |
| mixed | pair seen | *2* | 0.312 | 0.120 |
| mixed | both monomers seen | 9 | 0.521 | 0.210 |
| mixed | one monomer seen | 6 | 0.790 | 0.312 |
| mixed | **unseen** | *3* | 1.039 | 0.527 |

*Italic* dimer counts are below the four-dimer threshold for a claim. The count that matters is
**dimers, not rows**: each dimer contributes eight separations of the same chemistry, so a cell
with 24 rows may hold only 3 dimers. An earlier version of this analysis thresholded on rows and
called every cell adequate.

- **For hydrogen-bonded and mixed dimers the novelty effect survives normalisation.** Relative
  error roughly triples from pair-seen to unseen in both (0.177 → 0.476 and 0.120 → 0.527). On
  the three unseen hydrogen-bonded dimers — all built from uracil or acetic acid, the two
  monomers absent from training — AP-Net is off by **48% of the interaction energy**. That is a
  generalisation failure, not a magnitude artefact, but it rests on three dimers.
- **For dispersion the effect runs backwards.** Relative error *falls* with novelty, 0.831 →
  0.222. The worst relative error anywhere is dispersion with both monomers seen. These are the
  weakest interactions in the set (mean |label| 1.5 kcal/mol), and nothing here explains why
  seeing both monomers should hurt; it is reported as an anomaly, not as a finding.

## Distance

| separation | MAE | mean \|label\| | MAE / strength |
|---|---|---|---|
| 0.90× | 2.144 | 4.318 | 0.497 |
| 1.00× | 1.372 | 5.279 | 0.260 |
| 1.10× | 1.017 | 4.905 | **0.207** |
| 1.25× | 0.811 | 3.787 | 0.214 |
| 1.50× | 0.661 | 2.246 | 0.294 |
| 2.00× | **0.523** | 0.865 | **0.604** |

Absolute error falls monotonically with separation and would read as "AP-Net is most accurate far
apart". Relative error is **U-shaped**: best just past equilibrium at 1.10×, worst at the
*largest* separation, where a 0.523 kcal/mol error sits on a 0.865 kcal/mol interaction. The
absolute view inverts the conclusion.

## What was needed to get here

- **A one-line compatibility patch to AP-Net.** `util.py` uses `dtype=np.int`, removed from NumPy
  in 1.24. `np.int` was a pure alias for the builtin `int`, so `dtype=int` is exactly equivalent
  and changes no behaviour. Applied to a working copy outside this repository; AP-Net's source is
  never committed here.
- **Row order proved, not assumed.** AP-Net's arrays carry no dimer identity — only position. Its
  inference script also saves the labels it used, and those match the curated table row for row
  to 7 × 10⁻¹⁵ kcal/mol, which is what licenses the join. The scoring script refuses to run if
  that check fails, because a misaligned join would produce numbers that all look plausible.
- **Predicted components sum to the predicted total** to 7 × 10⁻¹⁵, a check on the loading code
  rather than the model: AP-Net predicts each component with a separate eight-model ensemble.

## Limits

One benchmark, 66 dimers, and the two cells that carry the strongest claim hold three dimers
each. The normalised numbers are the ones to quote; the absolute ones are reported beside them
only so the two can be compared. Nothing here measures AP-Net against its own published results —
that comparison needs the paper's test split, not S66x8.
