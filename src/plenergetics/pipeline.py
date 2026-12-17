"""The M0 run: execute every probe, interpret it, decide the plan, write the report."""
from __future__ import annotations

import json
from pathlib import Path

from .provenance import expand_env
from . import gate as G
from . import probes as P


def _cache(raw_dir: Path, name: str, fn, *, reuse: bool):
    """Run ``fn`` unless a previous payload is on disk and ``reuse`` is set.

    SAPT0 on a 34-atom dimer takes minutes; rerunning it to re-render a report is waste, and
    a cache that is explicit beats one that hides behind a flag nobody set.
    """
    path = raw_dir / f"{name}.json"
    if reuse and path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_from_cache"] = True
        return payload
    payload = fn()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_m0(cfg: dict, out_dir: str | Path, *, reuse: bool = False) -> dict:
    """Run the feasibility gate described by ``cfg`` and write ``results/m0``."""
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(cfg.get("repo_root", "."))
    use_wsl = bool(cfg.get("use_wsl", True))
    psi4_python = expand_env(cfg["psi4_python"])
    apnet_python = expand_env(cfg["apnet_python"])
    apnet_repo = cfg["apnet_repo"]
    dataset = cfg.get("dataset", "s66x8")
    pickle_path = f"{apnet_repo}/datasets/{dataset}/dimers.pkl"
    checks: list[G.Check] = []

    def probe(interpreter, name, args, timeout=3600):
        payload, result = P.run_probe(interpreter, name, args, cwd=repo_root,
                                      use_wsl=use_wsl, timeout=timeout)
        payload.setdefault("_seconds", result["seconds"])
        if not payload.get("ok"):
            payload.setdefault("_stderr", result.get("stderr", ""))
        return payload

    # 1. Psi4: does a SAPT0 calculation run at all, on a geometry carried in this repo?
    smoke = _cache(raw_dir, "psi4_water_dimer", lambda: probe(
        psi4_python, "psi4_sapt0",
        ["--geometry", "water_dimer", "--threads", str(cfg.get("threads", 6))]), reuse=reuse)
    checks.append(P.interpret_psi4(smoke, seconds=smoke.get("_seconds")))

    # 2. AP-Net: do the shipped weights load and run?
    apnet = _cache(raw_dir, "apnet_inference", lambda: probe(
        apnet_python, "apnet_infer", ["--repo", apnet_repo]), reuse=reuse)
    checks.append(P.interpret_apnet(apnet, seconds=apnet.get("_seconds")))

    # 3. The published labels: readable, complete, self-consistent?
    labels = _cache(raw_dir, "dataset_labels", lambda: probe(
        apnet_python, "read_dimers", ["--pickle", pickle_path]), reuse=reuse)
    checks.append(P.interpret_labels(labels))

    # 4. The cross-check: recompute published dimers locally and compare.
    rows, timings = [], []
    for row in cfg.get("crosscheck_rows", [0]):
        geom = f"{cfg['scratch_dir']}/dimer_{dataset}_{row}.psi4"
        exported = _cache(raw_dir, f"export_{dataset}_{row}", lambda: probe(
            apnet_python, "export_dimer",
            ["--pickle", pickle_path, "--row", str(row), "--out", geom]), reuse=reuse)
        if not exported.get("ok"):
            continue
        local = _cache(raw_dir, f"psi4_{dataset}_{row}", lambda: probe(
            psi4_python, "psi4_sapt0",
            ["--geometry", f"file:{geom}", "--threads", str(cfg.get("threads", 6))],
            timeout=cfg.get("psi4_timeout", 7200)), reuse=reuse)
        if not local.get("ok"):
            continue
        meta = {"row": row, "n_atoms": exported.get("n_atoms"),
                "dimer_name": exported.get("dimer_name"),
                "separation": exported.get("separation"), "seconds": local.get("seconds")}
        rows.append(P.crosscheck_row(local["kcal_mol"], exported["label_kcal_mol"], meta))
        timings.append({"row": row, "n_atoms": meta["n_atoms"],
                        "dimer_name": meta["dimer_name"], "seconds": local["seconds"]})
    checks.append(P.interpret_crosscheck(rows))

    # 5. What a run can afford, from the timings just measured.
    budget = P.estimate_budget(timings, int(labels.get("n_rows") or 0),
                               hours_per_run=float(cfg.get("hours_per_run", 2.0)))
    checks.append(P.interpret_budget(budget))

    decision = G.decide(checks)
    host = G.host_facts()
    host["dataset"] = dataset
    G.write_report(checks, decision, host, out_dir)
    (out_dir / "crosscheck.json").write_text(
        json.dumps({"tolerances": {"total": P.TOTAL_AGREEMENT_TOL,
                                   "component": P.COMPONENT_AGREEMENT_TOL},
                    "rows": rows, "budget": budget}, indent=2) + "\n", encoding="utf-8")
    return {"milestone": "M0", "decision": decision, "budget": budget,
            "checks": [c.as_dict() for c in checks], "crosscheck_rows": rows, "host": host}
