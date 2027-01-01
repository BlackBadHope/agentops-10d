"""AO4 regression tests: independent full-history secret scanning (gitleaks) in CI & expanded secret regexes.

Tests:
1. GitHub Actions CI defines a dedicated fail-closed `secret-scan` job with `fetch-depth: 0`
   running pinned checksum-verified `gitleaks git --redact` across full git history.
2. Deterministic scanner (`anonymizer.scan_text_deterministic`) catches expanded secret classes
   beyond basic `sk-`/`ghp_`: AWS access keys, GitHub fine-grained/OAuth/app tokens, HuggingFace
   tokens, project-scoped `sk-proj-`/`sk-ant-` keys, and PEM/OpenSSH private key headers.
3. Zero false positives on benign SHA-256 digests, HMAC tokens, DOIs, and manifest strings.
4. README documents independent full-history secret scanning.
"""
from __future__ import annotations

import pathlib
import re
import sys

import pytest

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from anonymizer import scan_text_deterministic


def test_ci_workflow_has_full_history_independent_secret_scan_job() -> None:
    """CI MUST run an independent secret scanner (gitleaks) across full git history (fetch-depth: 0)."""
    ci_txt = (DATASET_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "secret-scan:" in ci_txt, "CI workflow must define a dedicated `secret-scan:` job"
    assert "fetch-depth: 0" in ci_txt, "secret-scan job must checkout full git history (`fetch-depth: 0`)"
    assert "gitleaks" in ci_txt, "secret-scan job must invoke independent `gitleaks` scanner"
    assert "gitleaks git" in ci_txt and "--redact" in ci_txt, (
        "secret-scan job must scan full git history via `gitleaks git --redact`"
    )
    assert "sha256sum" in ci_txt, "CI must verify SHA-256 checksum of downloaded gitleaks binary"
    assert "continue-on-error: true" not in ci_txt, "CI secret-scan must be fail-closed (no continue-on-error)"


@pytest.mark.parametrize(
    "label,secret_value",
    [
        ("aws_access_key_id", "AK" + "IA" + "A" * 16),
        ("github_fine_grained_pat", "github" + "_pat_" + "a" * 22 + "_" + "b" * 36),
        ("github_oauth_token", "gho" + "_" + "a" * 36),
        ("github_server_token", "ghs" + "_" + "b" * 36),
        ("huggingface_token", "hf" + "_" + "c" * 34),
        ("scoped_sk_proj_key", "sk" + "-proj-" + "d" * 24),
        ("scoped_sk_ant_key", "sk" + "-ant-v3-" + "e" * 24),
        ("pem_rsa_private_key", "-" * 5 + "BEGIN RSA " + "PRIVATE KEY" + "-" * 5),
        ("pem_openssh_private_key", "-" * 5 + "BEGIN OPENSSH " + "PRIVATE KEY" + "-" * 5),
        ("pem_pkcs8_private_key", "-" * 5 + "BEGIN " + "PRIVATE KEY" + "-" * 5),
    ],
    ids=[
        "aws_access_key_id",
        "github_fine_grained_pat",
        "github_oauth_token",
        "github_server_token",
        "huggingface_token",
        "scoped_sk_proj_key",
        "scoped_sk_ant_key",
        "pem_rsa_private_key",
        "pem_openssh_private_key",
        "pem_pkcs8_private_key",
    ],
)
def test_deterministic_scanner_catches_expanded_secret_classes(label: str, secret_value: str) -> None:
    """scan_text_deterministic MUST catch all major cloud/git/HF/LLM secret formats and private key blocks."""
    hits = scan_text_deterministic(secret_value, allow_cyrillic=False)
    assert len(hits) >= 1, f"Deterministic scanner missed {label}"


def test_deterministic_scanner_zero_false_positives_on_benign_hashes_and_metadata() -> None:
    """Benign SHA-256 digests, HMAC pseudonym tokens, and DOIs MUST NOT trigger false secret alerts."""
    benign_samples = [
        "deb718374d3e3cd538bb0f8e46e2d14d5f5770925b905850c24cd08907ee4aa6",
        "run_0123456789abcdef",
        "wrk_fedcba9876543210",
        "10.5281/zenodo.25316448",
        "AgentOps-10D v1.1.0 public scientific dataset",
        "hf_dataset_card_notes",
    ]
    for sample in benign_samples:
        hits = scan_text_deterministic(sample, allow_cyrillic=False)
        assert hits == [], f"Unexpected false positive on benign string {sample!r}: {hits}"


def test_readme_documents_independent_secret_scanning() -> None:
    """README MUST document independent full-history secret scanning (gitleaks) alongside verify_dataset.py."""
    readme = (DATASET_ROOT / "README.md").read_text(encoding="utf-8")
    assert "gitleaks" in readme.lower(), "README must document independent full-history gitleaks scanning"
    assert re.search(r"full\s+git\s+history", readme, re.I) is not None, (
        "README must state that independent secret scanning covers full git history"
    )
