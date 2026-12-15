"""The gate's own machinery: verdicts, the decision rule, and command construction."""
from __future__ import annotations

import json

import pytest

from plenergetics.gate import BLOCKED, DEGRADED, PASS, SKIPPED, Check, decide, write_report
from plenergetics import probes as P


def check(name, verdict):
    return Check(name, "q?", verdict, "detail")


class TestCheck:
    def test_unknown_verdict_is_rejected(self):
        with pytest.raises(ValueError):
            Check("x", "q?", "probably", "detail")

    def test_round_trips_to_dict(self):
        c = Check("x", "q?", PASS, "detail", evidence={"a": 1}, seconds=1.5)
        assert c.as_dict()["evidence"] == {"a": 1}


class TestDecision:
    def test_both_capabilities_give_the_full_plan(self):
        d = decide([check("psi4_sapt0", PASS), check("apnet_inference", PASS)])
        assert d["plan"] == "full" and d["missing"] == []

    def test_degraded_still_counts_as_available(self):
        # Degraded means "works, but not as assumed" - the roadmap's plan survives it, with
        # the caveat recorded; only blocked forces a different project.
        d = decide([check("psi4_sapt0", DEGRADED), check("apnet_inference", PASS)])
        assert d["plan"] == "full"

    def test_no_apnet_falls_back_to_references_only(self):
        d = decide([check("psi4_sapt0", PASS), check("apnet_inference", BLOCKED)])
        assert d["plan"] == "references_only"
        assert d["missing"] == ["apnet_inference"]

    def test_no_psi4_falls_back_to_predictions_only(self):
        d = decide([check("psi4_sapt0", BLOCKED), check("apnet_inference", PASS)])
        assert d["plan"] == "predictions_only"

    def test_neither_falls_back_to_published_only(self):
        d = decide([check("psi4_sapt0", BLOCKED), check("apnet_inference", SKIPPED)])
        assert d["plan"] == "published_only"
        assert d["n_blocked"] == 1

    def test_a_missing_check_is_not_a_pass(self):
        # An absent check must never read as available: silence is not success.
        d = decide([check("psi4_sapt0", PASS)])
        assert d["plan"] == "references_only"


class TestPaths:
    def test_windows_path_is_translated(self):
        assert P.to_wsl_path(r"C:\Users\x\repo") == "/mnt/c/Users/x/repo"

    def test_other_drive_letters_are_handled(self):
        assert P.to_wsl_path(r"D:\data") == "/mnt/d/data"

    def test_posix_path_is_unchanged(self):
        assert P.to_wsl_path("/home/u/env/bin/python") == "/home/u/env/bin/python"

    def test_wsl_command_runs_the_script_from_the_repo(self, tmp_path):
        cmd = P.wsl_command("/bin/python", P.probe_path("psi4_sapt0"), ["--x", "1"],
                            cwd=r"C:\repo")
        assert cmd[:3] == ["wsl", "-e", "bash"]
        assert "cd /mnt/c/repo &&" in cmd[-1] and cmd[-1].endswith("--x 1")

    def test_unknown_probe_is_an_error(self):
        with pytest.raises(FileNotFoundError):
            P.probe_path("no_such_probe")


class TestPayloadParsing:
    def test_last_json_line_wins(self):
        r = {"stdout": 'warning: something\n{"ok": true, "a": 1}\n'}
        assert P.parse_payload(r) == {"ok": True, "a": 1}

    def test_traceback_becomes_a_recorded_failure(self):
        r = {"stdout": "", "stderr": "Traceback...\nImportError: no psi4"}
        p = P.parse_payload(r)
        assert p["ok"] is False and "no JSON" in p["error"] and "ImportError" in p["stderr"]

    def test_malformed_json_does_not_raise(self):
        assert P.parse_payload({"stdout": "{not json}"})["ok"] is False


def test_report_is_written_and_readable(tmp_path):
    checks = [check("psi4_sapt0", PASS), check("apnet_inference", BLOCKED)]
    path = write_report(checks, decide(checks), {"python": "3.12"}, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["decision"]["plan"] == "references_only"
    assert [c["name"] for c in payload["checks"]] == ["psi4_sapt0", "apnet_inference"]
