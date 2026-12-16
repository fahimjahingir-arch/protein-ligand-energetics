"""Provenance manifests: checksums, and what the manifest may and may not claim."""
from __future__ import annotations

import json

import pytest

from plenergetics import provenance as P

TEXT = b"S66x8 reference geometries\n"


@pytest.fixture()
def sample(tmp_path):
    p = tmp_path / "input.txt"
    p.write_bytes(TEXT)
    return p


class TestChecksums:
    def test_matches_hashlib(self, sample):
        import hashlib
        assert P.sha256(sample) == hashlib.sha256(TEXT).hexdigest()

    def test_streaming_agrees_with_one_shot_on_a_file_past_one_block(self, tmp_path):
        import hashlib
        big = tmp_path / "big.bin"
        payload = bytes(range(256)) * 8192          # 2 MiB, so more than one read block
        big.write_bytes(payload)
        assert P.sha256(big) == hashlib.sha256(payload).hexdigest()

    def test_comparison_ignores_case(self, sample):
        digest = P.sha256(sample)
        assert P.sha256_matches(sample, digest.upper())
        assert P.sha256_matches(sample, f"  {digest}  ")

    def test_a_wrong_checksum_is_refused(self, sample):
        assert not P.sha256_matches(sample, "0" * 64)


class TestFileRecord:
    def test_records_size_and_digest(self, sample):
        r = P.FileRecord.of("reference", sample)
        assert r.exists and r.bytes == len(TEXT) and len(r.sha256) == 64

    def test_a_missing_file_is_recorded_not_raised(self, tmp_path):
        r = P.FileRecord.of("weights", tmp_path / "absent.h5")
        assert r.exists is False and r.sha256 == "" and r.bytes == 0


class TestManifest:
    def test_a_met_expectation_reads_ok(self, sample):
        f = P.FileRecord.of("tarball", sample)
        m = P.manifest([f], pinned_commit="e477fff", expected={"tarball": f.sha256})
        assert m["checksum_checks"]["tarball"]["status"] == "ok"
        assert m["all_expected_met"] is True
        assert m["pinned_commit"] == "e477fff"

    def test_a_mismatch_is_loud_and_fails_the_manifest(self, sample):
        f = P.FileRecord.of("tarball", sample)
        m = P.manifest([f], expected={"tarball": "1" * 64})
        assert m["checksum_checks"]["tarball"]["status"] == "MISMATCH"
        assert m["all_expected_met"] is False

    def test_a_missing_expected_file_is_not_silently_ok(self, tmp_path):
        f = P.FileRecord.of("weights", tmp_path / "gone.h5")
        m = P.manifest([f], expected={"weights": "2" * 64})
        assert m["checksum_checks"]["weights"]["status"] == "missing"
        assert m["all_expected_met"] is False

    def test_an_unchecked_file_is_unverified_rather_than_passing(self, sample):
        """Silence must not read as a pass: a file nobody pinned is listed as unverified."""
        m = P.manifest([P.FileRecord.of("pickle", sample)], expected={})
        assert m["checksum_checks"]["pickle"]["status"] == "unverified"
        assert m["unverified_roles"] == ["pickle"]
        assert m["all_expected_met"] is True      # nothing was promised, so nothing is broken

    def test_environment_names_the_libraries_that_can_change_a_number(self, sample):
        m = P.manifest([P.FileRecord.of("pickle", sample)])
        assert {"python", "platform", "numpy", "pandas"} <= set(m["environment"])

    def test_the_manifest_serialises(self, sample):
        m = P.manifest([P.FileRecord.of("pickle", sample)], notes="downloaded at run time")
        assert json.loads(json.dumps(m))["notes"] == "downloaded at run time"
