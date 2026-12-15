"""Running the M0 probes, and turning their output into verdicts.

Split deliberately in two. The *running* half shells out to interpreters that this package
cannot import - Psi4 and TensorFlow live in their own environments, and on Windows they live
inside WSL - so it is thin, and untestable without the machine. The *interpreting* half is
pure: it takes a probe's JSON payload and returns a :class:`~plenergetics.gate.Check`. Every
threshold that decides a verdict lives there, so the rules can be tested without a 3 GB
install, and a reader can see what "pass" meant without rerunning anything.
"""
from __future__ import annotations

import json
from pathlib import Path

from .gate import BLOCKED, DEGRADED, PASS, Check, run
from .sapt import COMPONENTS, Sapt0, compare, signs_are_physical

#: Agreement we require between a locally computed SAPT0 total and the dataset's published
#: label before treating the published labels as usable references (kcal/mol). Chosen against
#: the quantity being predicted: S66x8 interaction energies run to tens of kcal/mol and the
#: models under study are judged at ~0.1 kcal/mol, so 0.05 on the total is strict enough to
#: catch a wrong basis, a wrong geometry or a unit slip, and loose enough to tolerate the
#: SAPT0 implementation differences documented in the gate report.
TOTAL_AGREEMENT_TOL = 0.05
#: Components are allowed more room than the total: implementations differ in how they split
#: exchange-induction between the exchange and induction terms while leaving the sum intact.
COMPONENT_AGREEMENT_TOL = 0.10
#: Labels that do not sum to their own total are not labels.
CLOSURE_TOL = 1e-6


def probe_path(name: str) -> Path:
    """Absolute path of a bundled probe script."""
    p = Path(__file__).parent / "probe_scripts" / f"{name}.py"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def to_wsl_path(path: str | Path) -> str:
    """Translate a Windows path to the /mnt/<drive>/ form WSL sees.

    Left as a plain function rather than a platform check so the translation can be tested on
    any machine: it is the kind of thing that works until a drive letter is not C.
    """
    s = str(path).replace("\\", "/")
    if len(s) > 1 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def wsl_command(interpreter: str, script: Path, args: list[str], *, cwd: Path) -> list[str]:
    """The argv that runs one probe script inside WSL, from ``cwd``."""
    inner = " ".join(["cd", to_wsl_path(cwd), "&&", interpreter, to_wsl_path(script), *args])
    return ["wsl", "-e", "bash", "-lc", inner]


def parse_payload(result: dict) -> dict:
    """Last JSON line of a probe's stdout; probes print exactly one.

    Anything else - an empty stream, a traceback, a warning that is not JSON - returns a
    payload marked not-ok with the raw streams attached, so a failed probe still produces a
    readable record instead of an exception inside the gate.
    """
    for line in reversed((result.get("stdout") or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {"ok": False, "error": "no JSON on stdout",
            "stdout": result.get("stdout", ""), "stderr": result.get("stderr", "")}


def run_probe(interpreter: str, name: str, args: list[str], *, cwd: Path,
              use_wsl: bool = True, timeout: int = 3600) -> tuple[dict, dict]:
    """Run one probe script and return (payload, raw result)."""
    script = probe_path(name)
    cmd = (wsl_command(interpreter, script, args, cwd=cwd) if use_wsl
           else [interpreter, str(script), *args])
    result = run(cmd, timeout=timeout)
    return parse_payload(result), result


# --------------------------------------------------------------------------- interpreters

def interpret_psi4(payload: dict, *, seconds: float | None = None) -> Check:
    """Did a SAPT0 calculation run, and is its decomposition internally consistent?"""
    question = "Can this machine run SAPT0/jun-cc-pVDZ with Psi4?"
    if not payload.get("ok"):
        return Check("psi4_sapt0", question, BLOCKED,
                     f"Psi4 did not produce a SAPT0 energy: {payload.get('error', 'unknown')}",
                     evidence=payload, seconds=seconds)
    s = Sapt0(**{k: payload["kcal_mol"][k] for k in (*COMPONENTS, "total")})
    signs = signs_are_physical(s)
    evidence = {**payload, "closure_error": s.closure_error(), "signs": signs}
    if not s.is_closed():
        return Check("psi4_sapt0", question, DEGRADED,
                     f"SAPT0 ran but its components do not sum to the reported total "
                     f"(closure error {s.closure_error():+.2e} kcal/mol), so the numbers "
                     f"cannot be used component-wise.", evidence=evidence, seconds=seconds)
    if not all(signs.values()):
        failed = [k for k, v in signs.items() if not v]
        return Check("psi4_sapt0", question, DEGRADED,
                     f"SAPT0 ran and closes, but these components carry an unphysical sign "
                     f"for a bound dimer: {', '.join(failed)}.", evidence=evidence,
                     seconds=seconds)
    return Check("psi4_sapt0", question, PASS,
                 f"Psi4 {payload.get('psi4_version', '?')} computed SAPT0/"
                 f"{payload.get('basis', '?')} on a {payload.get('n_atoms', '?')}-atom dimer "
                 f"in {payload.get('seconds', '?')} s; components close to "
                 f"{abs(s.closure_error()):.1e} kcal/mol and all signs are physical.",
                 evidence=evidence, seconds=seconds)


def interpret_apnet(payload: dict, *, seconds: float | None = None) -> Check:
    """Do the 2020 pretrained weights load and run under a current TensorFlow?"""
    question = "Can AP-Net's pretrained models be loaded and evaluated here?"
    if not payload.get("ok"):
        return Check("apnet_inference", question, BLOCKED,
                     f"AP-Net's pretrained model could not be loaded or called: "
                     f"{payload.get('error', 'unknown')}", evidence=payload, seconds=seconds)
    if not payload.get("prediction_finite", False):
        return Check("apnet_inference", question, DEGRADED,
                     "The model loaded and ran but returned non-finite values.",
                     evidence=payload, seconds=seconds)
    return Check("apnet_inference", question, PASS,
                 f"TensorFlow {payload.get('tensorflow')} / Keras {payload.get('keras')} "
                 f"loaded {payload.get('loaded_model')} ({payload.get('n_parameters'):,} "
                 f"parameters) from {payload.get('n_model_files')} shipped weight files in "
                 f"{payload.get('load_seconds')} s and completed a forward pass.",
                 evidence=payload, seconds=seconds)


def interpret_labels(payload: dict) -> Check:
    """Are the published dataset labels readable, complete and self-consistent?"""
    question = "Can AP-Net's published SAPT0 labels be read and do they close?"
    if not payload.get("ok"):
        return Check("dataset_labels", question, BLOCKED,
                     f"The dataset could not be read: {payload.get('error', 'unknown')}",
                     evidence=payload)
    missing = [c for c in ("total", *COMPONENTS)
               if c not in [str(x).lower() for x in payload.get("label_columns", [])]]
    if missing:
        return Check("dataset_labels", question, DEGRADED,
                     f"Read {payload.get('n_rows')} rows, but these label columns are absent: "
                     f"{', '.join(missing)}.", evidence=payload)
    err = payload.get("max_closure_error")
    if err is None or err > CLOSURE_TOL:
        return Check("dataset_labels", question, DEGRADED,
                     f"Labels read, but the components do not sum to the published total "
                     f"(worst row {err}).", evidence=payload)
    return Check("dataset_labels", question, PASS,
                 f"{payload.get('n_rows')} dimers with all five SAPT0 labels; the worst row's "
                 f"components sum to its total within {err:.1e} kcal/mol.", evidence=payload)


def interpret_crosscheck(rows: list[dict]) -> Check:
    """Does a locally computed SAPT0 reproduce the dataset's published label?

    This is the check the project's cost depends on. If the published labels can be
    reproduced, M1 uses them as references and local calculation is reserved for a subset; if
    they cannot, every reference energy has to be computed here, which is a different project.
    """
    question = "Does a local SAPT0 calculation reproduce the published label?"
    if not rows:
        return Check("reference_crosscheck", question, BLOCKED,
                     "No dimer was both computed locally and read from the dataset.",
                     evidence={})
    worst_total = max(abs(r["total_error"]) for r in rows)
    worst_comp = max(r["max_abs_component_error"] for r in rows)
    evidence = {"n_dimers": len(rows), "rows": rows, "worst_total_error": worst_total,
                "worst_component_error": worst_comp,
                "total_tol": TOTAL_AGREEMENT_TOL, "component_tol": COMPONENT_AGREEMENT_TOL}
    if worst_total > TOTAL_AGREEMENT_TOL:
        return Check("reference_crosscheck", question, BLOCKED,
                     f"Local and published totals disagree by up to {worst_total:.3f} "
                     f"kcal/mol over {len(rows)} dimers, beyond the {TOTAL_AGREEMENT_TOL} "
                     f"tolerance: the published labels cannot be treated as reproduced.",
                     evidence=evidence)
    if worst_comp > COMPONENT_AGREEMENT_TOL:
        return Check("reference_crosscheck", question, DEGRADED,
                     f"Totals agree to {worst_total:.4f} kcal/mol, but individual components "
                     f"differ by up to {worst_comp:.3f} - usable for totals, not yet for a "
                     f"component-wise comparison.", evidence=evidence)
    return Check("reference_crosscheck", question, PASS,
                 f"Over {len(rows)} dimers the local SAPT0 total matches the published label "
                 f"to {worst_total:.4f} kcal/mol and every component to {worst_comp:.4f}.",
                 evidence=evidence)


def estimate_budget(timings: list[dict], n_dimers: int, *, hours_per_run: float = 2.0) -> dict:
    """How much of a dataset one run can afford, from measured per-dimer wall clock.

    Deliberately crude - a mean over measured dimers, scaled - because the gate needs an
    order of magnitude, not a model. The measured points are kept so the estimate can be
    checked against them.
    """
    if not timings:
        return {"n_measured": 0}
    secs = [t["seconds"] for t in timings]
    mean_s = sum(secs) / len(secs)
    return {"n_measured": len(secs), "measured": timings,
            "mean_seconds": round(mean_s, 1),
            "max_seconds": round(max(secs), 1),
            "full_dataset_hours": round(mean_s * n_dimers / 3600, 1),
            "dimers_per_run": int(hours_per_run * 3600 / mean_s) if mean_s else 0,
            "hours_per_run": hours_per_run}


def interpret_budget(budget: dict, *, min_dimers: int = 20) -> Check:
    """Is local calculation fast enough to be worth planning around?"""
    question = "How much local SAPT0 can one run afford?"
    if not budget.get("n_measured"):
        return Check("compute_budget", question, BLOCKED,
                     "No timing was measured.", evidence=budget)
    per_run = budget["dimers_per_run"]
    verdict = PASS if per_run >= min_dimers else DEGRADED
    return Check("compute_budget", question, verdict,
                 f"{budget['mean_seconds']} s per dimer on average over "
                 f"{budget['n_measured']} measured dimers (worst {budget['max_seconds']} s), "
                 f"so about {per_run} dimers fit in a {budget['hours_per_run']}-hour run and "
                 f"the full set would take ~{budget['full_dataset_hours']} h.",
                 evidence=budget)


def crosscheck_row(local: dict, label: dict, meta: dict) -> dict:
    """One computed-vs-published comparison, flattened for the report."""
    predicted = Sapt0(**{k: local[k] for k in (*COMPONENTS, "total")})
    reference = Sapt0(**{k: label[k] for k in (*COMPONENTS, "total")})
    return {**{k: meta.get(k) for k in ("dimer_name", "separation", "row", "n_atoms")},
            **compare(predicted, reference),
            "local_total": predicted.total, "published_total": reference.total,
            "seconds": meta.get("seconds")}
