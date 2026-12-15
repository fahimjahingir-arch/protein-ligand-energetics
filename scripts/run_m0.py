"""Run the M0 feasibility gate.

    python scripts/run_m0.py --config configs/m0_gate.yaml [--reuse]

--reuse reads previously recorded probe payloads from results/m0/raw instead of rerunning
them, which is what you want when only the report has changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from plenergetics import pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m0_gate.yaml", type=Path)
    ap.add_argument("--out-dir", default="results/m0", type=Path)
    ap.add_argument("--reuse", action="store_true", help="reuse cached probe payloads")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg.setdefault("repo_root", str(Path.cwd()))
    summary = pipeline.run_m0(cfg, args.out_dir, reuse=args.reuse)
    for c in summary["checks"]:
        print(f"[{c['verdict']:>8}] {c['name']}: {c['detail']}")
    print(f"\nplan: {summary['decision']['plan']}\n{summary['decision']['summary']}")
    print(f"\nwrote {args.out_dir / 'gate.json'}")


if __name__ == "__main__":
    main()
