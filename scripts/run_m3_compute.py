"""M3 step 2: recompute every row in the frozen subset with Psi4 SAPT0/jun-cc-pVDZ.

    PLE_RAW=/path/to/protein-ligand-energetics/raw python scripts/run_m3_compute.py

For each row of results/m3/subset.csv: export the geometry from AP-Net's own S66x8 pickle
(results/m3/inputs/row<N>.psi4), run Psi4 with every SAPT scalar captured, keep Psi4's full
output file (results/m3/outputs/row<N>.out) and a JSON payload (results/m3/raw/row<N>.json).
A row whose payload already exists is skipped, so an interrupted run resumes; delete a payload
to recompute it. Needs WSL with the Psi4 and AP-Net environments described in configs/m0_gate.yaml.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from plenergetics import probes as P
from plenergetics import provenance as prov

OUT = Path("results/m3")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m3_reproduce.yaml", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="compute at most this many rows")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    repo_root = Path.cwd()
    pickle_wsl = P.to_wsl_path(
        f"{prov.expand_env(cfg['apnet_repo'])}/datasets/{cfg['benchmark']}/dimers.pkl")
    subset = pd.read_csv(OUT / "subset.csv", dtype={"separation_label": str})
    for d in ("inputs", "outputs", "raw"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    done = 0
    for rec in subset.itertuples():
        payload_path = OUT / "raw" / f"row{rec.row}.json"
        if payload_path.exists():
            continue
        if args.limit is not None and done >= args.limit:
            break
        geom = OUT / "inputs" / f"row{rec.row}.psi4"
        exported, _ = P.run_probe(expand_env(cfg["apnet_python"]), "export_dimer",
                                  ["--pickle", pickle_wsl, "--row", str(rec.row),
                                   "--out", P.to_wsl_path(repo_root / geom)], cwd=repo_root)
        if not exported.get("ok"):
            raise SystemExit(f"row {rec.row}: export failed: {exported.get('error')}")
        # The subset names the dimer it expects; the pickle must agree, or the row index is wrong.
        if exported.get("dimer_name") != rec.dimer_name:
            raise SystemExit(f"row {rec.row}: pickle holds {exported.get('dimer_name')}, "
                             f"subset expects {rec.dimer_name}")
        if str(exported.get("separation")).zfill(3) != rec.separation_label:
            raise SystemExit(f"row {rec.row}: separation {exported.get('separation')} != "
                             f"{rec.separation_label}")

        started = time.time()
        local, raw = P.run_probe(
            expand_env(cfg["psi4_python"]), "psi4_sapt0",
            ["--geometry", f"file:{P.to_wsl_path(repo_root / geom)}",
             "--threads", str(cfg["threads"]), "--memory", str(cfg["memory"]),
             "--output", P.to_wsl_path(repo_root / OUT / "outputs" / f"row{rec.row}.out"),
             "--all-variables"],
            cwd=repo_root, timeout=int(cfg["psi4_timeout"]))
        wall = round(time.time() - started, 1)
        if not local.get("ok"):
            raise SystemExit(f"row {rec.row}: Psi4 failed: {local.get('error')}\n"
                             f"{raw.get('stderr', '')[-2000:]}")
        payload = {"row": int(rec.row), "dimer_name": rec.dimer_name,
                   "separation_label": rec.separation_label, "stratum": rec.stratum,
                   "n_atoms": exported["n_atoms"], "label_kcal_mol": exported["label_kcal_mol"],
                   "psi4_version": local.get("psi4_version"), "basis": local.get("basis"),
                   "threads": local.get("threads"), "seconds": local["seconds"],
                   "wall_seconds_including_wsl": wall,
                   "kcal_mol": local["kcal_mol"], "all_kcal_mol": local["all_kcal_mol"]}
        payload_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        done += 1
        print(f"row {rec.row:3d} {rec.dimer_name:22s} {rec.separation_label} "
              f"{exported['n_atoms']:2d} atoms {local['seconds']:7.1f} s  "
              f"total local {local['kcal_mol']['total']:+.4f} "
              f"published {exported['label_kcal_mol']['total']:+.4f}", flush=True)
    left = sum(not (OUT / "raw" / f"row{r}.json").exists() for r in subset["row"])
    print(f"computed {done}; {left} rows still to compute")


if __name__ == "__main__":
    main()
