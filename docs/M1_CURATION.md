# M1 step 2: the curated evaluation table, and where every input came from

```
PLE_RAW=<where the AP-Net download landed> python scripts/run_m1_curate.py --config configs/m1_curate.yaml
```

2.5 s, no network, no TensorFlow, no Psi4. The config addresses the download through
`${PLE_RAW}` rather than a literal path, and the run stops if it is unset: an empty expansion
would read from somewhere real and confusing like `/src/...`.

AP-Net states no licence upstream, so its source, its 32 pretrained weight files and its dimer
pickles are never committed here. Everything downstream therefore reads two things: a curated
table that makes the easy-to-get-wrong decisions once, and a manifest that lets a reader
establish they fetched the same bytes.

## The table — `results/m1/curated_s66x8.csv`

Two files are written. The labelled table is **not committed**: its five SAPT0 columns come
from AP-Net's dimer pickle, and the rule for that tarball is download-at-run-time, never
redistribute. `curated_s66x8_structure.csv` carries the same 528 rows without the label
columns and is committed, so the grouping can be audited without the labels. Regenerating
the labelled table takes under three seconds.

Where the line is drawn: an **analysis output** that quotes reference energies stays — that is
what a results file is, and `results/m1/overlap_per_dimer.csv` needs its `Total` column to show
the nearest-neighbour label gap. What does not get committed is a **re-export**: the labelled
curated table is all five label columns for all 528 rows, which is the dataset itself rather
than a finding about it. Both readings of the no-redistribution rule were live; this is the one
taken, and it is recorded here rather than left implicit.

528 rows: 66 dimers × 8 separations, no row missing a label.

| | |
|---|---|
| S66 category | 23 hydrogen-bonded, 23 dispersion, 20 mixed |
| novelty class | 10 pair-seen, 25 both-monomers-seen, 14 one-seen, 17 unseen |
| total interaction energy | −21.473 to +0.519 kcal/mol |
| component closure | max \|total − Σ components\| = **7.1 × 10⁻¹⁵ kcal/mol** |

Three decisions are made here and nowhere else:

- **Monomer identity comes from the bond graph, never the name.** `NeopentanePentane` stores
  pentane in slot A, so a reader who trusts the name mislabels which monomer is novel — and
  novelty is the axis this project reports against. The name is kept in its own columns beside
  the graph formula so a disagreement stays visible rather than being silently resolved.
- **Separation is stored twice**, as S66x8's zero-padded label (`'090'`) and as the multiple of
  equilibrium separation it denotes (0.90). The label sorts correctly only by accident, and an
  unrecognised one raises rather than resolving to a guessed distance.
- **Every label carries its unit in the column name** (`total_kcal`, `elst_kcal`, …). The pickle's
  columns are bare, Psi4 returns hartree, and a silent factor of 627 is the most likely way this
  project could publish a wrong number.

## Provenance — `results/m1/provenance.json`

Every path is stored **relative to a named root** (`apnet_repo`, `download_dir`, `this_repo`),
never absolutely. An absolute path would publish whoever ran it and their directory layout, and
would be useless to a reader reproducing elsewhere: what identifies an input is its root, its
path inside that root, and its digest. A file that turns out not to sit under the root it was
declared against is recorded as `<outside apnet_repo>/name` rather than falling back to an
absolute path.

36 files, 63.2 MB fingerprinted: the AP-Net tarball, the S66x8 pickle, this repository's own two
M1 outputs, and all 32 pretrained `models/*/model.h5` weight files.

- The tarball's SHA-256 is checked against the digest recorded when M0 first downloaded it, at
  pinned commit `e477fff`. A mismatch means the upstream tarball moved under its ref and every
  number here would need re-deriving.
- The 32 weight files are fingerprinted but **not** pinned to an expected digest, because
  upstream publishes none. The manifest reports them as `unverified` rather than as passing:
  silence is not a check.
- Whether these shipped weights are the ones the published paper reported is **not** claimed.
  That is the natural reading of the repository, not something established from the files.

The run refuses to write a manifest if the weights glob matches a different number of files than
expected. That guard exists because the first version of this config globbed `models/*.h5` and
matched **nothing** — the weights sit one directory deeper, at `models/*/model.h5`. The manifest
was written, reported 3 files, and looked complete. A provenance record that silently
fingerprints none of the artefacts it names is worse than no record at all.

## What this step does not do

It does not run AP-Net, and it does not touch the training pickles. Novelty classes and the
reversed-order flag are carried over from M1 step 1 rather than recomputed, so the two steps
cannot disagree — deciding reversal needs the monomer-name-to-graph-key map that only step 1
builds, and a cheaper guess from the name's spelling flags seven dimers where the truth is one.
