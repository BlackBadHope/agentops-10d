"""Verifier hardening regression tests (P1 #1, P1 #2, P2 #3) for scripts/anonymizer.py.

Covers:
- P1 #1: OpenAI/Anthropic/service-account scoped keys containing `-` or `_` characters.
- P1 #2: Stripe secret/restricted/webhook keys (unit + end-to-end verify_dataset rejection)
         and dedicated `url_credentials` rule across HTTP/DB/MQ/FTP schemes.
- P2 #3: AWS temporary STS keys (`ASIA...`), PGP private key blocks, Slack incoming
         webhooks, GitLab PATs, PyPI tokens, and raw JWTs.
- Zero false positives on benign URLs, public key headers, and non-secret tokens.

All synthetic secret fixtures are assembled at runtime via short literal concatenation so
source files stay free of high-entropy or literal secret strings.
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
    "label,secret_value",
    [
        (
            "openai_sk_proj_base64url",
            "".join(("sk", "-proj-", "AbCd", "_", "EfGh", "-", "IjKl", "_", "MnOp", "1234", "5678", "90")),
        ),
        (
            "anthropic_sk_ant_api03_base64url",
            "".join(("sk", "-ant-", "api03-", "AbCd", "_", "EfGh", "-", "IjKl", "1234", "5678", "90")),
        ),
        (
            "openai_sk_svcacct_base64url",
            "".join(("sk", "-svcacct-", "AbCd", "_", "EfGh", "-", "IjKl", "1234", "5678", "90")),
        ),
    ],
    ids=[
        "openai_sk_proj_base64url",
        "anthropic_sk_ant_api03_base64url",
        "openai_sk_svcacct_base64url",
    ],
)
def test_p1_scoped_openai_and_anthropic_keys_with_dash_or_underscore(
    label: str, secret_value: str
) -> None:
    """P1 #1: Scoped OpenAI/Anthropic keys with `-` or `_` MUST be caught."""
    hits = scan_text_deterministic(secret_value, allow_cyrillic=False)
    assert len(hits) >= 1, f"Deterministic scanner missed {label}"


@pytest.mark.parametrize(
    "label,secret_value",
    [
        ("stripe_sk_live", "".join(("sk", "_live_", "1234", "5678", "abcd", "efgh", "9012"))),
        ("stripe_sk_test", "".join(("sk", "_test_", "abcd", "efgh", "1234", "5678", "9012"))),
        ("stripe_rk_live", "".join(("rk", "_live_", "abcd", "efgh", "1234", "5678", "9012"))),
        ("stripe_rk_test", "".join(("rk", "_test_", "1234", "5678", "abcd", "efgh", "9012"))),
        ("stripe_whsec", "".join(("whsec", "_", "abcd", "efgh", "1234", "5678", "9012"))),
    ],
    ids=[
        "stripe_sk_live",
        "stripe_sk_test",
        "stripe_rk_live",
        "stripe_rk_test",
        "stripe_whsec",
    ],
)
def test_p1_stripe_keys_caught(label: str, secret_value: str) -> None:
    """P1 #2: Stripe secret, restricted, and webhook keys MUST be caught."""
    hits = scan_text_deterministic(secret_value, allow_cyrillic=False)
    assert len(hits) >= 1, f"Deterministic scanner missed {label}"


def test_p1_verify_dataset_end_to_end_rejects_injected_stripe_key(tmp_path: pathlib.Path) -> None:
    """P1 #2 E2E: verify_dataset MUST fail closed when a Stripe key is injected into a dataset split."""
    injected_stripe = "".join(("sk", "_live_", "1234", "5678", "abcd", "efgh", "9012"))

    (tmp_path / "data").mkdir()
    (tmp_path / "schemas").mkdir()
    for data_name, schema_name in SPLIT_PAIRS:
        shutil.copy2(DATASET_ROOT / "schemas" / schema_name, tmp_path / "schemas" / schema_name)
        first_line = (DATASET_ROOT / "data" / data_name).read_text(encoding="utf-8").splitlines()[0]
        rec = json.loads(first_line)
        if data_name == "03_airlock_llm_arenas.jsonl":
            rec["model"] = injected_stripe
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
    assert rep["verdict"] == "FAIL", "verify_dataset failed to reject injected Stripe key"
    assert rep["leaks_total"] >= 1, "verify_dataset reported LEAKS=0 for injected Stripe key"
    assert any(
        lk.get("file") == "03_airlock_llm_arenas.jsonl" for lk in rep["deterministic_leaks"]
    ), f"Expected leak attributed to split 03, got: {rep['deterministic_leaks']}"


@pytest.mark.parametrize(
    "label,url_value",
    [
        ("https_creds", "".join(("https", "://", "demo_u", ":", "p4ss!w", "@", "api-host", "/v1"))),
        ("http_creds", "".join(("http", "://", "demo_u", ":", "p4ss!w", "@", "api-host", "/v1"))),
        ("postgres_creds", "".join(("postgres", "://", "db_u", ":", "s3cr!t", "@", "db-host", "/app"))),
        ("postgresql_creds", "".join(("postgresql", "://", "db_u", ":", "s3cr!t", "@", "db-host", "/app"))),
        ("mysql_creds", "".join(("mysql", "://", "db_u", ":", "s3cr!t", "@", "db-host", "/app"))),
        ("redis_creds", "".join(("redis", "://", "default", ":", "s3cr!t", "@", "cache-host", "/0"))),
        ("mongodb_creds", "".join(("mongodb", "://", "db_u", ":", "s3cr!t", "@", "mongo-host", "/app"))),
        ("mongodb_srv_creds", "".join(("mongodb+srv", "://", "db_u", ":", "s3cr!t", "@", "cluster-host", "/app"))),
        ("amqp_creds", "".join(("amqp", "://", "mq_u", ":", "s3cr!t", "@", "broker-host", "/vhost"))),
        ("ftp_creds", "".join(("ftp", "://", "ftp_u", ":", "s3cr!t", "@", "files-host", "/pub"))),
    ],
    ids=[
        "https_creds",
        "http_creds",
        "postgres_creds",
        "postgresql_creds",
        "mysql_creds",
        "redis_creds",
        "mongodb_creds",
        "mongodb_srv_creds",
        "amqp_creds",
        "ftp_creds",
    ],
)
def test_p1_url_credentials_dedicated_rule(label: str, url_value: str) -> None:
    """P1 #2: Embedded URL credentials MUST trigger the dedicated `url_credentials` rule."""
    hits = scan_text_deterministic(url_value, allow_cyrillic=False)
    rules = {h["rule"] for h in hits}
    assert "url_credentials" in rules, f"Dedicated `url_credentials` rule missed {label}; got rules={rules}"


@pytest.mark.parametrize(
    "label,secret_value",
    [
        ("aws_sts_asia_key", "".join(("AS", "IA", "0123", "4567", "89AB", "CDEF"))),
        ("pgp_private_key_block", "".join(("-" * 5, "BEGIN PGP ", "PRIVATE KEY", " BLOCK", "-" * 5))),
        (
            "slack_incoming_webhook",
            "".join(
                (
                    "https://",
                    "hooks.",
                    "slack.com",
                    "/services/",
                    "T1234",
                    "5678/",
                    "B1234",
                    "5678/",
                    "abcd",
                    "efgh",
                    "1234",
                    "5678",
                )
            ),
        ),
        ("gitlab_pat", "".join(("glpat", "-", "AbCd", "_", "EfGh", "-", "IjKl", "1234"))),
        ("pypi_token", "".join(("pypi", "-", "AgEI", "cHlwa", "S5vcm", "cCJDE", "yMzQ1"))),
        (
            "raw_jwt",
            ".".join(
                (
                    "".join(("eyJ", "hbGci", "OiJIUz", "I1NiJ9")),
                    "".join(("eyJ", "zdWIi", "OiIxMj", "M0NTY3")),
                    "".join(("SflK", "xwRJS", "MeKKF", "2QT4f")),
                )
            ),
        ),
    ],
    ids=[
        "aws_sts_asia_key",
        "pgp_private_key_block",
        "slack_incoming_webhook",
        "gitlab_pat",
        "pypi_token",
        "raw_jwt",
    ],
)
def test_p2_additional_standard_secret_patterns(label: str, secret_value: str) -> None:
    """P2 #3: AWS STS ASIA keys, PGP private blocks, Slack webhooks, GitLab PAT, PyPI tokens, and JWTs MUST be caught."""
    hits = scan_text_deterministic(secret_value, allow_cyrillic=False)
    assert len(hits) >= 1, f"Deterministic scanner missed {label}"


def test_benign_strings_produce_zero_false_positives() -> None:
    """Hardened secret regexes MUST NOT trigger false positives on benign URLs, public keys, or labels."""
    benign_samples = [
        "https://example.org/docs/api",
        "https://doi.org/10.5281/zenodo.25316448",
        "postgresql://db-host/app",
        "ASIA_PACIFIC_REGION",
        "pypi-client",
        "sk-short",
        "eyJ_short.not_a_jwt",
        "".join(("-" * 5, "BEGIN PUBLIC KEY", "-" * 5)),
        "".join(("-" * 5, "BEGIN PGP PUBLIC KEY BLOCK", "-" * 5)),
    ]
    for sample in benign_samples:
        hits = scan_text_deterministic(sample, allow_cyrillic=False)
        assert hits == [], f"Unexpected false positive on benign string {sample!r}: {hits}"
