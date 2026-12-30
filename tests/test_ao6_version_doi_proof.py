"""AO6 regression tests: verifiable live-API proof for Concept DOI and Version v1.1.0 DOI.

Verifies:
- `docs/DOI_VERIFICATION_PROOF.md` and machine-readable `docs/doi_verification_snapshot.json`
  exist and document BOTH the Zenodo Concept DOI (`10.5281/zenodo.25316448`) and the Version
  `v1.1.0` DOI (`10.5281/zenodo.25318036`) with HTTP 200 Handle API + Zenodo Records API
  evidence, UTC verification date, exact title, `cc-by-4.0` license, `v1.1.0` GitHub tag URL,
  and reproducible CLI verification commands.
- `verify_dataset.verify_doi_metadata` and `verify_dataset.validate_zenodo_record_metadata`
  explicitly validate BOTH `10.5281/zenodo.25316448` and `10.5281/zenodo.25318036`, failing
  closed on wrong DOI, wrong conceptdoi, wrong repo, wrong license, or wrong version.
- `README.md` links cleanly to `docs/DOI_VERIFICATION_PROOF.md` and `DATASET_MANIFEST.json`
  tracks the proof artifacts with SHA-256 digests.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import sys

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_dataset as vd

CONCEPT_DOI = "10.5281/zenodo.25316448"
VERSION_DOI = "10.5281/zenodo.25318036"
EXPECTED_TITLE = (
    "AgentOps-10D: Ten-Day Production Telemetry of Multi-Agent Swarm Orchestration, "
    "Blind Adversarial Verification, and Zero-VRAM Guardrails"
)
EXPECTED_TAG_URL = "https://github.com/BlackBadHope/agentops-10d/tree/v1.1.0"
EXPECTED_LICENSE_ID = "cc-by-4.0"


def test_doi_verification_proof_markdown_documents_both_dois_and_live_evidence() -> None:
    """docs/DOI_VERIFICATION_PROOF.md MUST document both DOIs, all 4 HTTP 200 endpoints, and CLI repro."""
    proof_path = DATASET_ROOT / "docs" / "DOI_VERIFICATION_PROOF.md"
    assert proof_path.is_file(), "Missing docs/DOI_VERIFICATION_PROOF.md"
    raw = proof_path.read_bytes()
    assert b"\r\n" not in raw, "docs/DOI_VERIFICATION_PROOF.md must use LF line endings"
    txt = raw.decode("utf-8")

    for required in (
        CONCEPT_DOI,
        VERSION_DOI,
        "https://doi.org/api/handles/10.5281/zenodo.25318036",
        "https://zenodo.org/api/records/25318036",
        "https://doi.org/api/handles/10.5281/zenodo.25316448",
        "https://zenodo.org/api/records/25316448",
        "https://zenodo.org/records/25318036",
        EXPECTED_TITLE,
        EXPECTED_LICENSE_ID,
        EXPECTED_TAG_URL,
        "docs/doi_verification_snapshot.json",
        "verify_dataset.py --skip-ner-offline-only --check-doi-online",
    ):
        assert required in txt, f"docs/DOI_VERIFICATION_PROOF.md missing required token: {required!r}"

    assert re.search(r"2026-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", txt) is not None, (
        "docs/DOI_VERIFICATION_PROOF.md must include an ISO-8601 UTC verification timestamp"
    )
    assert re.search(r"\bHTTP\s+200\b|\b200\s+OK\b", txt) is not None, (
        "docs/DOI_VERIFICATION_PROOF.md must record HTTP 200 live API responses"
    )
    assert "curl" in txt, "docs/DOI_VERIFICATION_PROOF.md must provide reproducible curl CLI commands"


def test_doi_verification_snapshot_json_structure_and_metadata_validation() -> None:
    """docs/doi_verification_snapshot.json MUST capture verified HTTP 200 responses for both DOIs."""
    snap_path = DATASET_ROOT / "docs" / "doi_verification_snapshot.json"
    assert snap_path.is_file(), "Missing docs/doi_verification_snapshot.json"
    raw = snap_path.read_bytes()
    assert b"\r\n" not in raw, "docs/doi_verification_snapshot.json must use LF line endings"
    snap = json.loads(raw.decode("utf-8"))

    assert re.fullmatch(r"2026-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(snap.get("verified_utc") or ""))
    assert snap.get("expected_title") == EXPECTED_TITLE
    assert snap.get("expected_license_id") == EXPECTED_LICENSE_ID
    assert snap.get("expected_tag_url") == EXPECTED_TAG_URL

    c_blk = snap.get("concept_doi") or {}
    v_blk = snap.get("version_doi") or {}

    assert c_blk.get("doi") == CONCEPT_DOI
    assert c_blk.get("handle_api", {}).get("url") == f"https://doi.org/api/handles/{CONCEPT_DOI}"
    assert c_blk.get("handle_api", {}).get("http_status") == 200
    assert c_blk.get("handle_api", {}).get("responseCode") == 1
    assert c_blk.get("zenodo_api", {}).get("url") == "https://zenodo.org/api/records/25316448"
    assert c_blk.get("zenodo_api", {}).get("http_status") == 200

    assert v_blk.get("doi") == VERSION_DOI
    assert v_blk.get("version") == "v1.1.0"
    assert v_blk.get("handle_api", {}).get("url") == f"https://doi.org/api/handles/{VERSION_DOI}"
    assert v_blk.get("handle_api", {}).get("http_status") == 200
    assert v_blk.get("handle_api", {}).get("responseCode") == 1
    assert v_blk.get("zenodo_api", {}).get("url") == "https://zenodo.org/api/records/25318036"
    assert v_blk.get("zenodo_api", {}).get("http_status") == 200

    c_rec = c_blk.get("zenodo_api", {}).get("record")
    v_rec = v_blk.get("zenodo_api", {}).get("record")
    for label, rec in (("concept_doi", c_rec), ("version_doi", v_rec)):
        errs = vd.validate_zenodo_record_metadata(
            rec,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
            expected_license_id=EXPECTED_LICENSE_ID,
            expected_version="v1.1.0",
        )
        assert errs == [], f"Snapshot {label} Zenodo record failed validation: {errs}"
        rel_ids = (rec.get("metadata") or {}).get("related_identifiers") or []
        assert any(item.get("identifier") == EXPECTED_TAG_URL for item in rel_ids if isinstance(item, dict)), (
            f"Snapshot {label} missing expected v1.1.0 tag URL {EXPECTED_TAG_URL}"
        )

    cmds = snap.get("reproducible_commands") or []
    assert any("--check-doi-online" in str(c) for c in cmds)
    assert any("zenodo.25318036" in str(c) for c in cmds)


def test_verify_doi_metadata_validates_both_concept_and_version_dois_and_rejects_tampering(
    tmp_path: pathlib.Path,
) -> None:
    """verify_doi_metadata MUST validate both Concept DOI and Version DOI and fail closed on tampering."""
    res = vd.verify_doi_metadata(DATASET_ROOT)
    assert res["ok"] is True, f"verify_doi_metadata failed: {res}"
    assert res["errors"] == []
    assert res["concept_doi"] == CONCEPT_DOI
    assert res.get("version_doi") == VERSION_DOI
    assert "docs/doi_verification_snapshot.json" in res.get("sources", {})
    assert "docs/doi_verification_snapshot.json" in res.get("version_sources", {})

    def _copy_meta_with_docs(dst: pathlib.Path) -> None:
        (dst / "docs").mkdir(parents=True, exist_ok=True)
        for name in ("CITATION.cff", "pyproject.toml", "README.md"):
            shutil.copy2(DATASET_ROOT / name, dst / name)
        shutil.copy2(
            DATASET_ROOT / "docs" / "doi_verification_snapshot.json",
            dst / "docs" / "doi_verification_snapshot.json",
        )

    # Negative 1: wrong version DOI in README.md
    d1 = tmp_path / "tampered_readme_version_doi"
    _copy_meta_with_docs(d1)
    rm = (d1 / "README.md").read_text(encoding="utf-8").replace(VERSION_DOI, "10.5281/zenodo.99999999")
    (d1 / "README.md").write_text(rm, encoding="utf-8")
    r1 = vd.verify_doi_metadata(d1)
    assert r1["ok"] is False and len(r1["errors"]) >= 1

    # Negative 2: wrong version DOI in snapshot JSON
    d2 = tmp_path / "tampered_snapshot_version_doi"
    _copy_meta_with_docs(d2)
    s2 = json.loads((d2 / "docs" / "doi_verification_snapshot.json").read_text(encoding="utf-8"))
    s2["version_doi"]["doi"] = "10.5281/zenodo.99999999"
    s2["version_doi"]["zenodo_api"]["record"]["doi"] = "10.5281/zenodo.99999999"
    (d2 / "docs" / "doi_verification_snapshot.json").write_text(json.dumps(s2, indent=2) + "\n", encoding="utf-8")
    r2 = vd.verify_doi_metadata(d2)
    assert r2["ok"] is False and len(r2["errors"]) >= 1

    # Negative 3: wrong conceptdoi in snapshot JSON
    d3 = tmp_path / "tampered_snapshot_concept_doi"
    _copy_meta_with_docs(d3)
    s3 = json.loads((d3 / "docs" / "doi_verification_snapshot.json").read_text(encoding="utf-8"))
    s3["version_doi"]["zenodo_api"]["record"]["conceptdoi"] = "10.5281/zenodo.11111111"
    (d3 / "docs" / "doi_verification_snapshot.json").write_text(json.dumps(s3, indent=2) + "\n", encoding="utf-8")
    r3 = vd.verify_doi_metadata(d3)
    assert r3["ok"] is False and len(r3["errors"]) >= 1

    # Negative 4: wrong repository in snapshot JSON related_identifiers
    d4 = tmp_path / "tampered_snapshot_repo"
    _copy_meta_with_docs(d4)
    s4 = json.loads((d4 / "docs" / "doi_verification_snapshot.json").read_text(encoding="utf-8"))
    s4["version_doi"]["zenodo_api"]["record"]["metadata"]["related_identifiers"] = [
        {"identifier": "https://github.com/other/wrong-repo/tree/v1.1.0", "relation": "isSupplementTo"}
    ]
    (d4 / "docs" / "doi_verification_snapshot.json").write_text(json.dumps(s4, indent=2) + "\n", encoding="utf-8")
    r4 = vd.verify_doi_metadata(d4)
    assert r4["ok"] is False and len(r4["errors"]) >= 1


def test_validate_zenodo_record_metadata_strict_version_doi_negative_cases() -> None:
    """validate_zenodo_record_metadata MUST enforce exact version DOI, conceptdoi, repo, license, and version."""
    valid_record = {
        "id": 25318036,
        "doi": VERSION_DOI,
        "conceptdoi": CONCEPT_DOI,
        "metadata": {
            "title": EXPECTED_TITLE,
            "version": "v1.1.0",
            "license": {"id": EXPECTED_LICENSE_ID},
            "related_identifiers": [
                {"identifier": EXPECTED_TAG_URL, "relation": "isSupplementTo"}
            ],
        },
    }

    assert (
        vd.validate_zenodo_record_metadata(
            valid_record,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
            expected_license_id=EXPECTED_LICENSE_ID,
            expected_version="v1.1.0",
        )
        == []
    )

    # Wrong version DOI (even with valid conceptdoi)
    bad_vdoi = dict(valid_record, doi="10.5281/zenodo.99999999")
    assert len(
        vd.validate_zenodo_record_metadata(
            bad_vdoi,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
        )
    ) >= 1

    # Wrong conceptdoi (even with valid version DOI)
    bad_cdoi = dict(valid_record, conceptdoi="10.5281/zenodo.11111111")
    assert len(
        vd.validate_zenodo_record_metadata(
            bad_cdoi,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
        )
    ) >= 1

    # Wrong repository slug
    bad_repo = dict(
        valid_record,
        metadata=dict(
            valid_record["metadata"],
            related_identifiers=[{"identifier": "https://github.com/other/repo", "relation": "isSupplementTo"}],
        ),
    )
    assert len(
        vd.validate_zenodo_record_metadata(
            bad_repo,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
        )
    ) >= 1

    # Wrong license
    bad_lic = dict(valid_record, metadata=dict(valid_record["metadata"], license={"id": "mit"}))
    assert len(
        vd.validate_zenodo_record_metadata(
            bad_lic,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
            expected_license_id=EXPECTED_LICENSE_ID,
        )
    ) >= 1

    # Wrong version string
    bad_ver = dict(valid_record, metadata=dict(valid_record["metadata"], version="v0.9.0"))
    assert len(
        vd.validate_zenodo_record_metadata(
            bad_ver,
            expected_concept_doi=CONCEPT_DOI,
            expected_version_doi=VERSION_DOI,
            expected_version="v1.1.0",
        )
    ) >= 1


def test_readme_links_cleanly_to_doi_verification_proof_and_manifest_tracks_docs() -> None:
    """README.md MUST link to docs/DOI_VERIFICATION_PROOF.md and DATASET_MANIFEST.json MUST track docs/."""
    readme = (DATASET_ROOT / "README.md").read_text(encoding="utf-8")
    assert "(docs/DOI_VERIFICATION_PROOF.md)" in readme, (
        "README.md must link cleanly to docs/DOI_VERIFICATION_PROOF.md"
    )

    manifest = json.loads((DATASET_ROOT / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    for rel in ("docs/DOI_VERIFICATION_PROOF.md", "docs/doi_verification_snapshot.json"):
        assert rel in files, f"DATASET_MANIFEST.json must track {rel}"
        assert re.fullmatch(r"[0-9a-f]{64}", str(files[rel].get("sha256") or "")), (
            f"Invalid SHA-256 entry for {rel} in DATASET_MANIFEST.json"
        )
