"""Round-2 boundary regression tests for scripts/anonymizer.py.

Covers:
1. Snake_case underscore-prefixed secrets bypassing `\\b` word-boundary anchors on
   `bearer_or_api_key` and `jwt_token` (e.g. `task_sk_live_...`, `tok_ghp_...`,
   `key_sk-proj-...`, `aws_AKIA...`, `tok_eyJ...`).
2. Base64url JWT signatures ending with `-` (trailing `\\b` failure on 10-char
   signatures or trailing hyphens).
3. TLS/SSH scheme variants in `url_credentials` (`rediss://`, `amqps://`,
   `sftp://`, `ftps://`).
4. End-to-end `verify_dataset()` rejection of an underscore-prefixed Stripe key
   injected into Split 04 (`04_mcp_ablation_and_kpn_protocols.jsonl`).
5. Zero false positives on benign underscore identifiers, credential-free TLS/SSH
   URLs, and alphanumeric-prefixed non-boundary tokens.

All synthetic fixtures are assembled at runtime from short literal fragments so
source files remain clean under both `verify_dataset.py` and `gitleaks`.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import pytest

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from anonymizer import scan_text_deterministic
from verify_dataset import SPLIT_PAIRS, verify_dataset


@pytest.mark.parametrize(
    "label,expected_rule,secret_value",
    [
        (
            "underscore_prefix_stripe_sk_live",
            "bearer_or_api_key",
            "".join(("task_", "sk", "_live_", "1234", "5678", "abcd", "efgh", "9012")),
        ),
        (
            "underscore_prefix_github_ghp",
            "bearer_or_api_key",
            "".join(("tok_", "ghp", "_", "1234", "5678", "abcd", "efgh", "9012", "ijkl")),
        ),
        (
            "underscore_prefix_openai_sk_proj",
            "bearer_or_api_key",
            "".join(("key_", "sk", "-proj-", "AbCd", "_", "EfGh", "-", "IjKl", "_", "MnOp", "1234")),
        ),
        (
            "underscore_prefix_aws_akia",
            "bearer_or_api_key",
            "".join(("aws_", "AK", "IA", "0123", "4567", "89AB", "CDEF")),
        ),
        (
            "underscore_prefix_jwt",
            "jwt_token",
            ".".join(
                (
                    "".join(("tok_", "eyJ", "hbGci", "OiJIUz", "I1NiJ9")),
                    "".join(("eyJ", "zdWIi", "OiIxMj", "M0NTY3")),
                    "".join(("SflK", "xwRJS", "MeKKF", "2QT4f")),
                )
            ),
        ),
        (
            "underscore_prefix_jwt_ending_in_hyphen",
            "jwt_token",
            ".".join(
                (
                    "".join(("tok_", "eyJ", "hbGci", "OiJIUz", "I1NiJ9")),
                    "".join(("eyJ", "zdWIi", "OiIxMj", "M0NTY3")),
                    "".join(("SflK", "xwRJ", "9-")),
                )
            ),
        ),
        (
            "standalone_jwt_ending_in_hyphen",
            "jwt_token",
            ".".join(
                (
                    "".join(("eyJ", "hbGci", "OiJIUz", "I1NiJ9")),
                    "".join(("eyJ", "zdWIi", "OiIxMj", "M0NTY3")),
                    "".join(("SflK", "xwRJ", "9-")),
                )
            ),
        ),
    ],
    ids=[
        "underscore_prefix_stripe_sk_live",
        "underscore_prefix_github_ghp",
        "underscore_prefix_openai_sk_proj",
        "underscore_prefix_aws_akia",
        "underscore_prefix_jwt",
        "underscore_prefix_jwt_ending_in_hyphen",
        "standalone_jwt_ending_in_hyphen",
    ],
)
def test_r2_underscore_prefixed_keys_and_hyphen_jwt_caught(
    label: str, expected_rule: str, secret_value: str
) -> None:
    """Underscore-prefixed secrets and hyphen-terminated JWTs MUST be caught."""
    hits = scan_text_deterministic(secret_value, allow_cyrillic=False)
    rules = {h["rule"] for h in hits}
    assert expected_rule in rules, (
        f"Deterministic scanner missed {label} (expected rule {expected_rule!r}, got {rules!r})"
    )


@pytest.mark.parametrize(
    "label,url_value",
    [
        ("rediss_creds", "".join(("rediss", "://", "default", ":", "s3cr!t", "@", "cache-host", "/0"))),
        ("amqps_creds", "".join(("amqps", "://", "mq_u", ":", "s3cr!t", "@", "broker-host", "/vhost"))),
        ("sftp_creds", "".join(("sftp", "://", "ftp_u", ":", "s3cr!t", "@", "files-host", "/pub"))),
        ("ftps_creds", "".join(("ftps", "://", "ftp_u", ":", "s3cr!t", "@", "files-host", "/pub"))),
    ],
    ids=[
        "rediss_creds",
        "amqps_creds",
        "sftp_creds",
        "ftps_creds",
    ],
)
def test_r2_url_credentials_tls_and_ssh_schemes(label: str, url_value: str) -> None:
    """TLS/SSH URL credential variants (`rediss`, `amqps`, `sftp`, `ftps`) MUST trigger `url_credentials`."""
    hits = scan_text_deterministic(url_value, allow_cyrillic=False)
    rules = {h["rule"] for h in hits}
    assert "url_credentials" in rules, f"`url_credentials` rule missed {label}; got rules={rules}"


def test_r2_verify_dataset_e2e_catches_underscore_prefixed_key_in_split04(
    tmp_path: pathlib.Path,
) -> None:
    """E2E: verify_dataset MUST fail closed when `task_sk_live_...` is injected into Split 04."""
    injected_token = "".join(("task_", "sk", "_live_", "1234", "5678", "abcd", "efgh", "9012"))

    (tmp_path / "data").mkdir()
    (tmp_path / "schemas").mkdir()
    for data_name, schema_name in SPLIT_PAIRS:
        shutil.copy2(DATASET_ROOT / "schemas" / schema_name, tmp_path / "schemas" / schema_name)
        first_line = (DATASET_ROOT / "data" / data_name).read_text(encoding="utf-8").splitlines()[0]
        rec = json.loads(first_line)
        if data_name == "04_mcp_ablation_and_kpn_protocols.jsonl":
            rec["task_or_item_hash"] = injected_token
        (tmp_path / "data" / data_name).write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(
        DATASET_ROOT / "data" / "01b_quota_boundary_observations.json",
        tmp_path / "data" / "01b_quota_boundary_observations.json",
    )

    rep = verify_dataset(
        tmp_path,
        require_ner=False,
        check_manifest=False,
        check_docs=False,
        check_repo_files=False,
    )
    assert rep["verdict"] == "FAIL", "verify_dataset failed to reject underscore-prefixed Stripe key in Split 04"
    assert rep["leaks_total"] >= 1, "verify_dataset reported LEAKS=0 for injected underscore-prefixed key"
    assert any(
        lk.get("file") == "04_mcp_ablation_and_kpn_protocols.jsonl"
        and lk.get("rule") == "bearer_or_api_key"
        for lk in rep["deterministic_leaks"]
    ), f"Expected bearer_or_api_key leak attributed to Split 04, got: {rep['deterministic_leaks']}"


def test_r2_boundary_zero_false_positives() -> None:
    """Relaxed non-alphanumeric prefix boundary MUST NOT create false positives on benign strings."""
    benign_samples = [
        "task_sk_short",
        "tok_ghp_label",
        "key_sk-proj-short",
        "tok_eyJ_not_a_jwt",
        "rediss://cache-host/0",
        "amqps://broker-host/vhost",
        "sftp://files-host/pub",
        "ftps://files-host/pub",
        "".join(("alpha", "sk", "_live_", "1234", "5678", "abcd", "efgh", "9012")),
    ]
    for sample in benign_samples:
        hits = scan_text_deterministic(sample, allow_cyrillic=False)
        assert hits == [], f"Unexpected false positive on benign string {sample!r}: {hits}"
