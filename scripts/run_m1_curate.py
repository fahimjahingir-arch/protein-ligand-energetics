"""M1 step 2: build the curated S66x8 evaluation table and record where it came from.

    python scripts/run_m1_curate.py --config configs/m1_curate.yaml

Writes to results/m1/:

* curated_s66x8.csv   - one row per dimer and separation: graph-derived monomer identity, S66
                        category, novelty class, and the five SAPT0 labels with units in the
                        column names. NOT committed: it carries AP-Net's labels, and that
                        tarball is download-at-run-time only
* curated_s66x8_structure.csv - the same table without the label columns; this one is committed
* curation_audit.json - what a reader can check about that table without the pickle
* provenance.json     - checksums of every input, the pinned commit, and the environment

Nothing downstream should read the AP-Net pickle directly: the decisions that are easy to get
wrong (which monomer is in slot A, what '090' means, which unit a label is in) are made here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import yaml

from plenergetics import curate as C
from plenergetics import overlap as ov
from plenergetics import provenance as prov


def novelty_from_overlap(path: Path) -> dict[str, str]:
    """Novelty class per dimer, read from M1 step 1's own output rather than recomputed."""
    df = pd.read_csv(path)
    for col in ("dimer_name", "novelty"):
        if col not in df.columns:
            raise KeyError(f"{path} has no {col!r} column; it is not an M1 overlap table")
    per_dimer = df.groupby("dimer_name")["novelty"].nunique()
    if (per_dimer != 1).any():
        bad = sorted(per_dimer[per_dimer != 1].index)
        raise ValueError(f"novelty differs between separations of the same dimer: {bad}")
    return df.drop_duplicates("dimer_name").set_index("dimer_name")["novelty"].to_dict()


def expand(value: str) -> str:
    """Substitute ${NAME} from the environment, failing loudly on an unset one.

    Config paths are written against an environment variable so that no machine's folder layout,
    or its user name, is committed. An unset variable must stop the run: silently expanding it to
    an empty string would send the read somewhere real and confusing, like /src/....
    """
    missing = [m for m in re.findall(r"\$\{(\w+)\}", str(value)) if m not in os.environ]
    if missing:
        raise SystemExit(f"config path {value!r} needs {missing} in the environment; "
                         f"set it to where the AP-Net download landed")
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ[m.group(1)], str(value))


def reversed_order_from_summary(path: Path) -> list[str]:
    """Dimers whose stored A/B order reverses their name, as the overlap step determined it.

    That step holds the monomer-name-to-graph-key map, so it can decide this properly. Guessing
    from the name alone here would be wrong seven times over.
    """
    sanity = json.loads(path.read_text(encoding="utf-8")).get("sanity", {})
    key = "dimers_whose_name_order_is_reverse_of_geometry_order"
    if key not in sanity:
        raise KeyError(f"{path} has no {key!r}; it is not an M1 overlap summary")
    return list(sanity[key])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_curate.yaml", type=Path)
    ap.add_argument("--out-dir", default="results/m1", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    repo = Path(expand(cfg["apnet_repo"]))
    pickle_path = repo / "datasets" / cfg["benchmark"] / "dimers.pkl"
    novelty_path = Path(cfg["novelty_from"])

    # --- provenance first, so a checksum mismatch is recorded even if curation then fails
    # Paths are recorded relative to a named root, never absolutely: an absolute path would
    # publish whoever ran this and their folder layout, and means nothing on another machine.
    tarball = Path(expand(cfg["apnet_tarball"]))
    here = Path.cwd()
    files = [prov.FileRecord.of("apnet_tarball", tarball, root=tarball.parent,
                                root_label="download_dir"),
             prov.FileRecord.of("s66x8_pickle", pickle_path, root=repo, root_label="apnet_repo"),
             prov.FileRecord.of("novelty_table", novelty_path, root=here, root_label="this_repo"),
             prov.FileRecord.of("overlap_summary", cfg["overlap_summary"], root=here,
                                root_label="this_repo")]
    glob = cfg.get("weights_glob", "models/*/model.h5")
    weights = sorted(repo.glob(glob))
    expected_weights = int(cfg.get("expected_weight_files", 0))
    if expected_weights and len(weights) != expected_weights:
        # A glob that quietly matches nothing is the failure mode a manifest exists to prevent:
        # it would record "every weight file" while fingerprinting none of them.
        raise SystemExit(f"weights glob {glob!r} under {repo} matched {len(weights)} files, "
                         f"expected {expected_weights}; refusing to write a manifest that "
                         f"looks complete but is not")
    files += [prov.FileRecord.of(f"weights/{w.parent.name}", w, root=repo,
                                root_label="apnet_repo") for w in weights]
    manifest = prov.manifest(files, pinned_commit=str(cfg.get("pinned_commit", "")),
                             expected=cfg.get("expected_sha256") or {},
                             notes=cfg.get("notes", "").strip())
    (out_dir / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                             encoding="utf-8")
    print(f"provenance: {len(files)} files, {len(weights)} weight files, "
          f"expected checksums met: {manifest['all_expected_met']}")
    for role, c in manifest["checksum_checks"].items():
        if c["status"] not in ("ok", "unverified"):
            print(f"  {c['status']}: {role}")

    # --- the table
    s66 = pd.read_pickle(pickle_path)
    s66 = s66.assign(keyA=[str(ov.monomer_key(z, r)) for z, r in zip(s66.ZA, s66.RA)],
                     keyB=[str(ov.monomer_key(z, r)) for z, r in zip(s66.ZB, s66.RB)])
    reversed_names = reversed_order_from_summary(Path(cfg["overlap_summary"]))
    table = C.curate(s66, novelty_from_overlap(novelty_path), tuple(reversed_names))
    table.to_csv(out_dir / "curated_s66x8.csv", index=False)

    # The full table carries AP-Net's SAPT0 labels, and this repository's rule for that tarball
    # is download-at-run-time, never redistribute. So the committed copy drops the five label
    # columns and keeps the structure: identity, category, novelty, separation. M2 regenerates
    # the labelled table locally in under two seconds.
    public = table.drop(columns=list(C.LABEL_COLUMNS.values()) + ["closure_error_kcal"])
    public.to_csv(out_dir / "curated_s66x8_structure.csv", index=False)

    audit = C.audit(table)
    audit["seconds"] = round(time.time() - t0, 1)
    audit["inputs"] = {"pickle": pickle_path.name, "novelty": novelty_path.as_posix()}
    (out_dir / "curation_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n",
                                                 encoding="utf-8")

    print(f"\ncurated {audit['n_rows']} rows over {audit['n_dimers']} dimers "
          f"({audit['separations_per_dimer']} separations each)")
    print(f"  category: {audit['dimers_per_category']}")
    print(f"  novelty:  {audit['dimers_per_novelty']}")
    print(f"  closure within {C.CLOSURE_TOL_KCAL} kcal/mol: "
          f"{audit['closure_within_tolerance']} (max {audit['max_abs_closure_error_kcal']:.2e})")
    print(f"  total range: {audit['total_kcal_range'][0]:.3f} to "
          f"{audit['total_kcal_range'][1]:.3f} kcal/mol")
    print(f"  stored A/B order reverses the name for: "
          f"{audit['dimers_with_name_order_reversed'] or 'no dimer'}")
    print(f"\nwrote {out_dir}/curated_s66x8.csv, curation_audit.json, provenance.json "
          f"in {audit['seconds']} s")


if __name__ == "__main__":
    main()
