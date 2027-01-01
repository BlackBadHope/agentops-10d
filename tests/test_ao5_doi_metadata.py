"""AO5 regression tests: DOI metadata consistency and Zenodo record validation.

Verifies:
- `verify_dataset.verify_doi_metadata` checks Concept DOI consistency across `CITATION.cff`,
  `pyproject.toml`, and `README.md` (prose + BibTeX).
- `verify_dataset.validate_zenodo_record_metadata` validates live Zenodo API responses fail-closed
  (rejecting wrong conceptdoi, wrong title, wrong/missing repository link, and malformed payloads).
- `README.md` documents both the Zenodo Concept DOI (`10.5281/zenodo.25316448`) and the resolved
  `v1.1.0` version DOI (`10.5281/zenodo.25318036`).
- Negative edge cases: mismatched DOIs across files, placeholder/malformed DOIs, and tampered
  metadata failing closed in `verify_dataset`.
"""
from __future__ import annotations

import pathlib
import shutil
import sys

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_dataset as vd


def test_doi_metadata_consistent_across_citation_pyproject_and_readme() -> None:
    """Concept DOI 10.5281/zenodo.25316448 MUST be consistent across CITATION.cff, pyproject.toml, and README.md."""
    assert hasattr(vd, "verify_doi_metadata"), "verify_dataset.verify_doi_metadata is missing"
    res = vd.verify_doi_metadata(DATASET_ROOT)
    assert res["ok"] is True, f"DOI metadata check failed: {res}"
    assert res["errors"] == []
    assert res["concept_doi"] == "10.5281/zenodo.25316448"
    assert set(res["sources"].keys()) >= {"CITATION.cff", "pyproject.toml", "README.md"}

    readme = (DATASET_ROOT / "README.md").read_text(encoding="utf-8")
    assert "10.5281/zenodo.25318036" in readme, (
        "README.md should document the verified v1.1.0 version DOI (10.5281/zenodo.25318036) alongside Concept DOI"
    )


def test_verify_doi_metadata_rejects_mismatched_and_malformed_dois(tmp_path: pathlib.Path) -> None:
    """verify_doi_metadata MUST fail closed on mismatched DOIs, missing DOIs, and malformed DOI strings."""
    assert hasattr(vd, "verify_doi_metadata"), "verify_dataset.verify_doi_metadata is missing"

    def _copy_meta(dst: pathlib.Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("CITATION.cff", "pyproject.toml", "README.md"):
            shutil.copy2(DATASET_ROOT / name, dst / name)

    # Edge case 1: mismatch between CITATION.cff and pyproject.toml
    d1 = tmp_path / "mismatch_cff"
    _copy_meta(d1)
    cff = (d1 / "CITATION.cff").read_text(encoding="utf-8").replace("25316448", "99999999")
    (d1 / "CITATION.cff").write_text(cff, encoding="utf-8")
    r1 = vd.verify_doi_metadata(d1)
    assert r1["ok"] is False and len(r1["errors"]) >= 1

    # Edge case 2: malformed / placeholder DOI in pyproject.toml
    d2 = tmp_path / "malformed_pyproject"
    _copy_meta(d2)
    pp = (d2 / "pyproject.toml").read_text(encoding="utf-8").replace("10.5281/zenodo.25316448", "10.5281/zenodo.TBD")
    (d2 / "pyproject.toml").write_text(pp, encoding="utf-8")
    r2 = vd.verify_doi_metadata(d2)
    assert r2["ok"] is False and len(r2["errors"]) >= 1

    # Edge case 3: mismatched DOI inside README.md BibTeX block
    d3 = tmp_path / "mismatch_readme_bibtex"
    _copy_meta(d3)
    rm = (d3 / "README.md").read_text(encoding="utf-8").replace(
        "doi          = {10.5281/zenodo.25316448}",
        "doi          = {10.5281/zenodo.11111111}",
    )
    (d3 / "README.md").write_text(rm, encoding="utf-8")
    r3 = vd.verify_doi_metadata(d3)
    assert r3["ok"] is False and len(r3["errors"]) >= 1


def test_validate_zenodo_record_metadata_accepts_valid_and_rejects_wrong_records() -> None:
    """validate_zenodo_record_metadata MUST accept matching Zenodo records and reject wrong/hijacked ones."""
    assert hasattr(vd, "validate_zenodo_record_metadata"), "verify_dataset.validate_zenodo_record_metadata is missing"

    valid_record = {
        "id": 25318036,
        "doi": "10.5281/zenodo.25318036",
        "conceptdoi": "10.5281/zenodo.25316448",
        "metadata": {
            "title": "AgentOps-10D: Ten-Day Production Telemetry of Multi-Agent Swarm Orchestration, Blind Adversarial Verification, and Zero-VRAM Guardrails",
            "version": "v1.1.0",
            "related_identifiers": [
                {"identifier": "https://github.com/BlackBadHope/agentops-10d/tree/v1.1.0", "relation": "isSupplementTo"}
            ],
        },
    }
    assert vd.validate_zenodo_record_metadata(valid_record, expected_concept_doi="10.5281/zenodo.25316448") == []

    # Edge case 1: wrong conceptdoi
    wrong_doi = dict(valid_record, conceptdoi="10.5281/zenodo.12345678")
    assert len(vd.validate_zenodo_record_metadata(wrong_doi, expected_concept_doi="10.5281/zenodo.25316448")) >= 1

    # Edge case 2: unrelated title
    wrong_title = dict(valid_record, metadata=dict(valid_record["metadata"], title="Unrelated Physics Dataset"))
    assert len(vd.validate_zenodo_record_metadata(wrong_title, expected_concept_doi="10.5281/zenodo.25316448")) >= 1

    # Edge case 3: missing or different repository link
    wrong_repo = dict(
        valid_record,
        metadata=dict(
            valid_record["metadata"],
            related_identifiers=[{"identifier": "https://github.com/other/repo", "relation": "isSupplementTo"}],
        ),
    )
    assert len(vd.validate_zenodo_record_metadata(wrong_repo, expected_concept_doi="10.5281/zenodo.25316448")) >= 1

    # Edge case 4: empty / non-dict record
    assert len(vd.validate_zenodo_record_metadata({}, expected_concept_doi="10.5281/zenodo.25316448")) >= 1


def test_verify_dataset_integrates_doi_metadata_check_and_exposes_online_helper() -> None:
    """verify_dataset MUST expose `verify_doi_online` and report `doi_metadata` during doc verification."""
    assert hasattr(vd, "verify_doi_online"), "verify_dataset.verify_doi_online is missing"
    rep = vd.verify_dataset(
        DATASET_ROOT,
        require_ner=False,
        check_manifest=False,
        check_docs=True,
        check_repo_files=False,
    )
    assert "doi_metadata" in rep, "verify_dataset report missing `doi_metadata`"
    assert rep["doi_metadata"]["ok"] is True
    assert rep["doi_metadata"]["concept_doi"] == "10.5281/zenodo.25316448"
