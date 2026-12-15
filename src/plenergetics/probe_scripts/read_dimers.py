"""Probe: can AP-Net's 2020 pandas pickles still be read, and what is in them?

The datasets carry SAPT0/jun-cc-pVDZ labels for every dimer, including s66x8. If they load,
M1 has a reference set without computing anything; if they do not, every reference energy has
to be recomputed, which changes the project's cost by orders of magnitude.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pickle", required=True)
    ap.add_argument("--n-preview", type=int, default=3)
    args = ap.parse_args()

    out: dict = {"pickle": args.pickle}
    try:
        import pandas as pd
        out["pandas"] = pd.__version__
        df = pd.read_pickle(args.pickle)
        out["n_rows"] = int(len(df))
        out["columns"] = [str(c) for c in df.columns]
        # AP-Net's column names are capitalised in some datasets and lower-case in others
        # (the README writes them lower-case; s66x8 ships them capitalised). Match on the
        # folded name so one spelling does not silently skip the closure check.
        folded = {str(c).lower(): c for c in df.columns}
        wanted = ("total", "elst", "exch", "ind", "disp")
        label_cols = [folded[w] for w in wanted if w in folded]
        out["label_columns"] = [str(c) for c in label_cols]
        if label_cols:
            sub = df[label_cols].astype(float)
            out["label_stats"] = {str(c): {"min": float(sub[c].min()),
                                           "max": float(sub[c].max()),
                                           "mean": float(sub[c].mean())} for c in label_cols}
            if len(label_cols) == 5:
                parts = [folded[w] for w in ("elst", "exch", "ind", "disp")]
                closure = (sub[folded["total"]] - sub[parts].sum(axis=1)).abs()
                out["max_closure_error"] = float(closure.max())
                out["mean_closure_error"] = float(closure.mean())
        for col in ("ZA", "RA"):
            if col in df.columns:
                out[f"{col}_first_len"] = int(len(df.iloc[0][col]))
        out["preview"] = (df.head(args.n_preview)[label_cols].to_dict("records")
                          if label_cols else [])
        out["ok"] = True
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(out))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
