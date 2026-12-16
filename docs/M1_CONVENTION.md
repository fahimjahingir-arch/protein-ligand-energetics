# M1 step 3: which SAPT0 convention do the published labels use?

`python scripts/run_m1_convention.py` — under a second, no Psi4, no network, no AP-Net download.

## Why it had to be asked

M0 recomputed three S66x8 dimers with Psi4 and reproduced the published **total** to 0.012
kcal/mol, but its exchange and induction disagreed by equal and opposite amounts — −0.064 and
+0.061 on PentanePentane. That is the signature of a grouping-convention difference, and it
matters because SAPT0's four reported components are *sums of individual terms* whose
assignment is a convention, not a physical fact:

- `EXCH-IND20,R` may be reported inside **induction** or inside **exchange**
- `EXCH-DISP20` may be reported inside **dispersion** or inside **exchange**
- the `δHF` higher-order induction correction may be folded into induction or left out

The published labels do not say which. Comparing an AP-Net component prediction against them in
M2 is meaningless until it is known.

## How it was settled

Not by reading documentation — by discrimination. Each convention moves a specific, known amount
of energy between components, so recomputing one dimer with **every individual SAPT term**
captured and scoring all four conventions against the published labels identifies the one in use,
provided the runner-up is clearly worse.

S66x8 row 0 (WaterWater, separation 090), SAPT0/jun-cc-pVDZ, all 39 SAPT variables committed to
`results/m1/raw/psi4_allvars_s66x8_0.json`:

| convention | Δelst | Δexch | Δind | Δdisp | max\|Δ\| |
|---|---|---|---|---|---|
| **`psi4_sapt0`** | −0.0006 | −0.0150 | +0.0155 | −0.0010 | **0.0155** |
| `exch_disp_in_exch` | −0.0006 | +0.5262 | +0.0155 | −0.5422 | 0.5422 |
| `no_delta_hf` | −0.0006 | −0.0150 | +1.4298 | −0.0010 | 1.4298 |
| `exch_ind_in_exch` | −0.0006 | +2.6791 | −2.6786 | −0.0010 | 2.6791 |

**The published labels use Psi4's own SAPT0 convention**: exchange-induction inside induction,
exchange-dispersion inside dispersion, δHF inside induction. The runner-up is **35× worse**, so
this does not hinge on a close call.

## The residual is not a convention difference

This is the part that changes what M2 may do. The smallest term any of these conventions moves is
`EXCH-DISP20` at **0.54 kcal/mol**; `EXCH-IND20,R` is **2.69**. The best convention's residual is
**0.0155**. A disagreement an order of magnitude below the smallest possible regrouping cannot
itself be a regrouping.

A second, independent constraint says the same thing. Every convention here only shuffles energy
between electrostatics, exchange and induction, so their sum is convention-free — and the two
codes agree on it to **5 × 10⁻⁸ kcal/mol**:

```
elst + exch + ind    local −3.025063    published −3.025063
```

Both reproduce the same Hartree-Fock interaction energy exactly, then partition it slightly
differently. So the residual is numerical — basis-set fitting, SCF thresholds — not definitional.

## What M2 may therefore do

- **Compare components directly**, carrying a stated per-component systematic floor. The largest
  residual M0 measured is **0.064 kcal/mol** on PentanePentane, the 34-atom case; the floor grows
  with system size, so it should be quoted per dimer rather than as one number.
- **Compare `elst + exch + ind` exactly** when a component-level claim needs to be free of that
  floor altogether.
- Treat any component disagreement **below ~0.07 kcal/mol as not a finding**. AP-Net's own
  component errors are expected an order of magnitude above this, so the floor does not obstruct
  the measurement — but a claim resting on 0.02 kcal/mol would be resting on noise.

## Limits

One dimer, the smallest in the set. It is enough to *identify* the convention, because the
candidates are separated by 35× while the measurement is reproducible to 1e-7 — but it does not
establish the size of the numerical residual across the set. M0's three dimers suggest it scales
with atom count (0.015 at 6 atoms, 0.003 at 17, 0.064 at 34, so not cleanly); M3's Psi4
reproduction subset is where that gets measured properly.
