"""Probe: run one SAPT0/jun-cc-pVDZ calculation and print the result as JSON.

Run by the gate inside the Psi4 environment, which is a different interpreter from the one
running the rest of this package - so this file imports nothing from it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

HARTREE_KCAL = 627.5094740631
VARIABLES = {"elst": "SAPT ELST ENERGY", "exch": "SAPT EXCH ENERGY",
             "ind": "SAPT IND ENERGY", "disp": "SAPT DISP ENERGY",
             "total": "SAPT0 TOTAL ENERGY"}

#: Geometries carried in-repo so the probe needs no network. The water dimer is the standard
#: smoke test; the methane dimer is a cheap dispersion-dominated contrast (its electrostatics
#: nearly vanish, so a sign or component mix-up shows up immediately).
GEOMETRIES = {
    "water_dimer": """
0 1
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
--
0 1
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561
units angstrom
""",
    "methane_dimer": """
0 1
C   0.000000   0.000000   0.000000
H   0.000000   0.000000   1.089000
H   1.026719   0.000000  -0.363000
H  -0.513360  -0.889165  -0.363000
H  -0.513360   0.889165  -0.363000
--
0 1
C   0.000000   0.000000   3.700000
H   0.000000   0.000000   4.789000
H   1.026719   0.000000   3.337000
H  -0.513360  -0.889165   3.337000
H  -0.513360   0.889165   3.337000
units angstrom
""",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geometry", default="water_dimer",
                    help="a built-in name (%s) or 'file:<path>' holding a Psi4 geometry block"
                         % ", ".join(sorted(GEOMETRIES)))
    ap.add_argument("--basis", default="jun-cc-pvdz")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--memory", default="4 GB")
    ap.add_argument("--output", default="/dev/null")
    ap.add_argument("--all-variables", action="store_true",
                    help="also dump every SAPT scalar Psi4 set, so a component grouping "
                         "convention can be tested rather than assumed")
    args = ap.parse_args()

    out: dict = {"geometry": args.geometry, "basis": args.basis, "threads": args.threads}
    try:
        import psi4
        out["psi4_version"] = psi4.__version__
        psi4.set_memory(args.memory)
        psi4.set_num_threads(args.threads)
        psi4.core.set_output_file(args.output, False)
        if args.geometry.startswith("file:"):
            from pathlib import Path as _P
            block = _P(args.geometry[5:]).read_text(encoding="utf-8")
        else:
            block = GEOMETRIES[args.geometry]
        psi4.geometry(block)
        out["n_atoms"] = sum(1 for line in block.splitlines()
                             if len(line.split()) == 4 and line.split()[0].isalpha())
        started = time.time()
        psi4.energy(f"sapt0/{args.basis}")
        out["seconds"] = round(time.time() - started, 2)
        v = psi4.core.variables()
        out["kcal_mol"] = {k: v[name] * HARTREE_KCAL for k, name in VARIABLES.items()}
        if args.all_variables:
            # Every SAPT scalar, so the four grouped components can be re-derived from the
            # individual terms instead of being taken on trust. Psi4 reports these in hartree.
            out["all_kcal_mol"] = {name: val * HARTREE_KCAL for name, val in sorted(v.items())
                                   if "SAPT" in name and isinstance(val, float)}
        out["ok"] = True
    except Exception as exc:  # the failure is the finding; report it, do not raise
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(out))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
