"""The M0 feasibility gate: named checks, recorded verdicts, and one decision rule.

A feasibility gate is worth writing as code rather than as a paragraph for two reasons. It
reruns - on another machine, or on this one in six months when a dependency has moved - and
it forces the fallback to be decided by a rule rather than by whoever is looking at the
output. Each check records what was attempted, what came back and how long it took; the
decision rule reads only the verdicts.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

#: Verdicts a check can return. ``blocked`` means the capability is unavailable and the
#: project must route around it; ``degraded`` means it works, but not well enough to be used
#: the way the roadmap assumed.
PASS, DEGRADED, BLOCKED, SKIPPED = "pass", "degraded", "blocked", "skipped"
VERDICTS = (PASS, DEGRADED, BLOCKED, SKIPPED)


@dataclass
class Check:
    """One capability question, its answer, and the evidence for it."""

    name: str
    question: str
    verdict: str
    detail: str
    evidence: dict = field(default_factory=dict)
    seconds: float | None = None

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {self.verdict!r}")

    def as_dict(self) -> dict:
        return asdict(self)


def run(cmd: list[str], *, timeout: int = 1800, cwd: str | Path | None = None) -> dict:
    """Run a command, capturing what a reader of the gate report would want to see.

    Never raises on a non-zero exit: a failing command is a finding, not an accident, and the
    gate's whole purpose is to record it. Output is truncated at both ends - a traceback's
    first and last lines carry the information, the middle rarely does.
    """
    started = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=str(cwd) if cwd else None)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = None, "", f"timed out after {timeout}s"
    except FileNotFoundError as exc:
        rc, out, err = None, "", f"not found: {exc}"
    return {"cmd": cmd, "returncode": rc, "stdout": _clip(out), "stderr": _clip(err),
            "seconds": round(time.time() - started, 2)}


def _clip(text: str, head: int = 2000, tail: int = 2000) -> str:
    text = (text or "").strip()
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n...[{len(text) - head - tail} characters omitted]...\n{text[-tail:]}"


def host_facts() -> dict:
    """What the gate was run on. Part of the result: 'it works' is machine-relative."""
    import os
    return {"platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "cpu_count": os.cpu_count()}


#: The two capabilities the roadmap's full plan needs, by check name.
REQUIRED_FOR_FULL_PLAN = ("psi4_sapt0", "apnet_inference")


def decide(checks: list[Check]) -> dict:
    """Turn verdicts into the project plan, by a rule fixed before the checks were run.

    * both capabilities available -> the roadmap's plan stands (M1-M3 as written);
    * reference calculations only -> AP-Net is replaced by published predictions, clearly
      labelled, and the project's own numbers come from Psi4;
    * predictions only -> the project keeps the comparison but cannot generate references;
    * neither -> fall back to scoring published predictions against published references,
      with no calculation of our own, which is a weaker project and is labelled as such.
    """
    by_name = {c.name: c.verdict for c in checks}
    missing = [n for n in REQUIRED_FOR_FULL_PLAN if by_name.get(n) not in (PASS, DEGRADED)]
    psi4_ok = by_name.get("psi4_sapt0") in (PASS, DEGRADED)
    apnet_ok = by_name.get("apnet_inference") in (PASS, DEGRADED)
    if psi4_ok and apnet_ok:
        plan = "full"
        summary = ("Both capabilities are available on this machine: the roadmap's plan "
                   "(M1 dataset, M2 AP-Net inference, M3 Psi4 reproduction) stands.")
    elif psi4_ok:
        plan = "references_only"
        summary = ("Psi4 runs; AP-Net inference does not. The project computes its own SAPT0 "
                   "references and compares them against published predictions, labelled as "
                   "published rather than reproduced.")
    elif apnet_ok:
        plan = "predictions_only"
        summary = ("AP-Net runs; Psi4 does not. Predictions can be generated but every "
                   "reference energy must come from a published dataset.")
    else:
        plan = "published_only"
        summary = ("Neither capability is available. The project is reduced to scoring "
                   "published predictions against published references, which is a weaker "
                   "project and must be labelled as one.")
    return {"plan": plan, "summary": summary, "missing": missing,
            "verdicts": by_name,
            "n_pass": sum(v == PASS for v in by_name.values()),
            "n_blocked": sum(v == BLOCKED for v in by_name.values())}


def write_report(checks: list[Check], decision: dict, host: dict, out_dir: str | Path) -> Path:
    """Write the machine-readable gate result. The prose version is docs/M0_GATE.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"milestone": "M0", "host": host, "decision": decision,
               "checks": [c.as_dict() for c in checks]}
    path = out_dir / "gate.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
