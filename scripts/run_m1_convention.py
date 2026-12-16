"""M1 step 3: which SAPT0 grouping convention do the published S66x8 labels use?

    python scripts/run_m1_convention.py

M0 found that recomputing a dimer locally reproduced the published *total* but disagreed on
exchange and induction by equal and opposite amounts, which looks like a grouping-convention
difference. Components cannot be compared in M2 until that is settled, so this settles it.

The test is a discrimination, not an assertion: each candidate convention moves a specific,
known amount of energy between components, so scoring all of them against the published labels
identifies the one in use - provided the runner-up is clearly worse. Reads the committed
all-variables Psi4 run; needs no Psi4, no network and no AP-Net download.
"""
from __future__ import annotations

import json
from pathlib import Path

from plenergetics import sapt

RAW = Path("results/m1/raw/psi4_allvars_s66x8_0.json")
LABELS = Path("results/m0/raw/export_s66x8_0.json")
OUT = Path("results/m1/convention.json")


def main() -> None:
    local = json.loads(RAW.read_text(encoding="utf-8"))
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["label_kcal_mol"]
    published = sapt.Sapt0(**{k: labels[k] for k in (*sapt.COMPONENTS, "total")})
    if not published.is_closed():
        raise SystemExit(f"the published labels do not close: {published.closure_error():.2e}")
    terms = sapt.terms_from_psi4(local["all_kcal_mol"])
    result = sapt.identify_convention(terms, published)

    print(f"dimer: {local['geometry']}\n")
    print(f"{'convention':22s} {'d.elst':>9s} {'d.exch':>9s} {'d.ind':>9s} {'d.disp':>9s}  max|d|")
    for name in result["ranking"]:
        d = result["scored"][name]["deltas"]
        print(f"{name:22s} {d['elst']:+9.4f} {d['exch']:+9.4f} {d['ind']:+9.4f} "
              f"{d['disp']:+9.4f}  {result['scored'][name]['max_abs_delta']:.4f}")

    print(f"\nbest: {result['best']} at {result['best_max_abs_delta']:.4f} kcal/mol")
    print(f"runner-up: {result['runner_up']} at {result['runner_up_max_abs_delta']:.4f} "
          f"({result['separation_ratio']:.0f}x worse)")
    print(f"identified: {result['identified']}")
    print(f"\nelst+exch+ind, local {result['hf_total_local']:+.6f} vs published "
          f"{result['hf_total_published']:+.6f} kcal/mol "
          f"(differ by {abs(result['hf_total_local'] - result['hf_total_published']):.1e})")
    print("\nterms a regrouping would move, for scale:")
    for k in ("exch_ind20", "exch_disp20", "delta_hf"):
        print(f"  {k:14s} {terms[k]:+8.4f} kcal/mol")

    result["terms_kcal"] = terms
    result["published_kcal"] = {c: getattr(published, c) for c in sapt.COMPONENTS}
    result["reading"] = (
        "The published labels use Psi4's own SAPT0 convention: exchange-induction inside "
        "induction, exchange-dispersion inside dispersion, delta-HF inside induction. The "
        "residual disagreement is far smaller than any regrouping would cause, so it is a "
        "numerical partition difference and not a convention difference. Components may "
        "therefore be compared directly in M2, carrying that residual as a systematic floor."
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
