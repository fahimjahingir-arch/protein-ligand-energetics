"""Probe helper: write one dimer from an AP-Net dataset as a Psi4 geometry block.

The point of the exercise is the cross-check it enables: recompute a dimer whose SAPT0
label is already published in the dataset, and see whether the two agree. That tests the
local Psi4 setup and the dataset's labels at the same time, and it is the one measurement
that decides whether M1 can trust the published labels instead of recomputing 528 dimers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: Atomic number -> symbol, for the elements AP-Net's datasets contain.
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl"}


def geometry_block(za, ra, zb, rb) -> str:
    """A Psi4 dimer geometry: two neutral singlet monomers separated by '--'."""
    lines = ["", "0 1"]
    for z, r in zip(za, ra):
        lines.append(f"{SYMBOLS[int(z)]:2s} {r[0]: .8f} {r[1]: .8f} {r[2]: .8f}")
    lines.append("--")
    lines.append("0 1")
    for z, r in zip(zb, rb):
        lines.append(f"{SYMBOLS[int(z)]:2s} {r[0]: .8f} {r[1]: .8f} {r[2]: .8f}")
    lines.append("units angstrom")
    lines.append("no_reorient")
    lines.append("no_com")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pickle", required=True)
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out: dict = {"pickle": args.pickle, "row": args.row}
    try:
        import pandas as pd
        df = pd.read_pickle(args.pickle)
        row = df.iloc[args.row]
        folded = {str(c).lower(): c for c in df.columns}
        block = geometry_block(row["ZA"], row["RA"], row["ZB"], row["RB"])
        Path(args.out).write_text(block, encoding="utf-8")
        out["n_atoms"] = int(len(row["ZA"]) + len(row["ZB"]))
        out["label_kcal_mol"] = {w: float(row[folded[w]]) for w in
                                 ("total", "elst", "exch", "ind", "disp") if w in folded}
        for key in ("dimer_name", "separation", "file"):
            if key in df.columns:
                out[key] = str(row[key])
        out["ok"] = True
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(out))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
