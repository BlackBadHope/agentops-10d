"""Zero-mock (#13052) end-to-end verification test suite for AgentOps-10D.

Tests run against real generated dataset files, real schemas, real subprocess CLI
entrypoints, and live Airlock NER v5 (http://127.0.0.1:18921/scan) — zero mocks.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from anonymizer import (
    Pseudonymizer,
    check_airlock_ner_health,
    generalize_safety_action,
    load_private_denylist,
    normalize_model_family,
    sanitize_model_name,
    sanitize_taxonomy_id,
    scan_strings_airlock_ner,
    scan_text_deterministic,
)
from build_dataset import _read_jsonl
from quickstart_analysis import run_analysis, wilson_ci95
from verify_dataset import SPLIT_PAIRS, validate_record_against_schema, verify_dataset


def _get_local_ner_url() -> str:
    return os.environ.get("AGENTOPS_AIRLOCK_NER_URL", "http://127.0.0.1:18921").strip() or "http://127.0.0.1:18921"


def _require_local_ner_or_skip() -> str:
    """Return configured local Airlock NER URL if healthy, else skip cleanly with an explicit reason."""
    ner_url = _get_local_ner_url()
    try:
        health = check_airlock_ner_health(ner_url, timeout_s=2.0)
    except Exception as exc:
        pytest.skip(f"Optional local Airlock NER v5 service unavailable at {ner_url} ({exc}); skipping local_ner test")
    if not (health.get("ok") is True and health.get("ready") is True):
        pytest.skip(f"Optional local Airlock NER v5 service not ready at {ner_url}: {health}; skipping local_ner test")
    return ner_url


def test_real_dataset_passes_offline_full_verification() -> None:
    """Full offline verification (schemas, parity, manifest SHA-256, full-repo OPSEC LEAKS=0) on any clean clone."""
    rep = verify_dataset(
        DATASET_ROOT,
        require_ner=False,
        check_manifest=True,
        check_docs=True,
        check_repo_files=True,
    )
    assert rep["schema_errors"] == [], f"Schema errors: {rep['schema_errors'][:5]}"
    assert rep["parity_errors"] == [], f"Parity errors: {rep['parity_errors'][:5]}"
    assert rep["manifest_errors"] == [], f"Manifest errors: {rep['manifest_errors'][:5]}"
    assert rep["deterministic_leaks"] == [], f"Deterministic leaks: {rep['deterministic_leaks'][:5]}"
    assert rep["leaks_total"] == 0
    assert rep["verdict"] == "PASS"

    assert rep["split_row_counts"]["01_kahn_swarm_dispatch_traces.jsonl"] >= 5000
    assert rep["split_row_counts"]["02_rsi_convergence_trajectories.jsonl"] >= 400
    assert rep["split_row_counts"]["03_airlock_llm_arenas.jsonl"] >= 500
    assert rep["split_row_counts"]["04_mcp_ablation_and_kpn_protocols.jsonl"] >= 2000
    assert rep["split_row_counts"]["05_zero_vram_guardrail_telemetry.jsonl"] >= 20000
    assert rep["split_row_counts"]["06_colab_ml_factory_and_daily_ops.jsonl"] >= 120


@pytest.mark.local_ner
def test_real_dataset_passes_full_verification_with_live_ner() -> None:
    """Full 5-gate verification on the built dataset including optional live :18921 Airlock NER."""
    ner_url = _require_local_ner_or_skip()

    rep = verify_dataset(DATASET_ROOT, ner_url=ner_url, require_ner=True, check_manifest=True)
    assert rep["schema_errors"] == [], f"Schema errors: {rep['schema_errors'][:5]}"
    assert rep["parity_errors"] == [], f"Parity errors: {rep['parity_errors'][:5]}"
    assert rep["manifest_errors"] == [], f"Manifest errors: {rep['manifest_errors'][:5]}"
    assert rep["deterministic_leaks"] == [], f"Deterministic leaks: {rep['deterministic_leaks'][:5]}"
    assert rep["ner_scan"]["findings_count"] == 0, f"Live NER findings: {rep['ner_scan']['findings'][:5]}"
    assert rep["leaks_total"] == 0
    assert rep["verdict"] == "PASS"

    # Verify all 6 splits are non-empty and match expected scale
    assert rep["split_row_counts"]["01_kahn_swarm_dispatch_traces.jsonl"] >= 5000
    assert rep["split_row_counts"]["02_rsi_convergence_trajectories.jsonl"] >= 400
    assert rep["split_row_counts"]["03_airlock_llm_arenas.jsonl"] >= 500
    assert rep["split_row_counts"]["04_mcp_ablation_and_kpn_protocols.jsonl"] >= 2000
    assert rep["split_row_counts"]["05_zero_vram_guardrail_telemetry.jsonl"] >= 20000
    assert rep["split_row_counts"]["06_colab_ml_factory_and_daily_ops.jsonl"] >= 120


@pytest.mark.parametrize(
    "label,injected_value",
    [
        ("private_ip_10", ".".join(("10", "99", "0", "1"))),
        ("private_ip_192", ".".join(("192", "168", "99", "5"))),
        ("private_ip_172", ".".join(("172", "16", "5", "9"))),
        ("public_ip", ".".join(("198", "51", "100", "42"))),
        ("win_path", "\\".join(("D:", "CorpOps", "internal", "secret.txt"))),
        ("user_path", "\\".join(("C:", "Users", "alice_dev", "workspace", "notes.txt"))),
        ("unix_home_path", "/".join(("", "home", "alice_dev", "ops.conf"))),
        ("telegram_url", "".join(("https://t", ".me/example_alert_feed"))),
        ("cyrillic_alert", "".join((chr(1058), chr(1088), chr(1077), chr(1074), chr(1086), chr(1075), chr(1072)))),
        ("api_key", "sk-" + "1234567890abcdef" + "123456"),
        ("email", "@".join(("alice_dev", "example-corp.invalid"))),
        ("phone_e164", "".join(("+1", "202", "555", "0199"))),
        ("ipv6_addr", ":".join(("2001", "0db8", "85a3", "0000", "0000", "8a2e", "0370", "7334"))),
        ("internal_url_port", ":".join(("https://host-alpha-01.invalid", "9443/api/status"))),
        ("unc_path", "\\".join(("", "", "nas-alpha-01", "backups", "db.sql"))),
        ("ssh_user_host", "@".join(("alice_dev", "host-alpha-01"))),
    ],
)
def test_negative_pii_injection_must_fail_closed(tmp_path: pathlib.Path, label: str, injected_value: str) -> None:
    """Injecting ANY synthetic PII/OPSEC string into a copied split MUST fail verify_dataset fail-closed."""
    det_hits = scan_text_deterministic(injected_value, allow_cyrillic=False)
    assert len(det_hits) >= 1, f"Deterministic scanner missed {label}: {injected_value!r}"

    (tmp_path / "data").mkdir()
    (tmp_path / "schemas").mkdir()
    for data_name, schema_name in SPLIT_PAIRS:
        shutil.copy2(DATASET_ROOT / "schemas" / schema_name, tmp_path / "schemas" / schema_name)
        first_line = (DATASET_ROOT / "data" / data_name).read_text(encoding="utf-8").splitlines()[0]
        rec = json.loads(first_line)
        if data_name == "03_airlock_llm_arenas.jsonl":
            rec["model"] = injected_value
        (tmp_path / "data" / data_name).write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(
        DATASET_ROOT / "data" / "01b_quota_boundary_observations.json",
        tmp_path / "data" / "01b_quota_boundary_observations.json",
    )

    rep = verify_dataset(tmp_path, require_ner=False, check_manifest=False, check_docs=False, check_repo_files=False)
    assert rep["verdict"] == "FAIL", f"Verifier failed to block injected {label}"
    assert rep["leaks_total"] >= 1, f"LEAKS stayed 0 for injected {label}"


def test_full_repo_scanner_catches_leaks_in_scripts_and_tests_and_external_denylist(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-repo OPSEC gate MUST scan scripts/ & tests/ and honor AGENTOPS_PRIVATE_DENYLIST_PATH."""
    (tmp_path / "data").mkdir()
    (tmp_path / "schemas").mkdir()
    (tmp_path / "scripts").mkdir()
    for data_name, schema_name in SPLIT_PAIRS:
        shutil.copy2(DATASET_ROOT / "schemas" / schema_name, tmp_path / "schemas" / schema_name)
        first_line = (DATASET_ROOT / "data" / data_name).read_text(encoding="utf-8").splitlines()[0]
        (tmp_path / "data" / data_name).write_text(first_line + "\n", encoding="utf-8")
    shutil.copy2(
        DATASET_ROOT / "data" / "01b_quota_boundary_observations.json",
        tmp_path / "data" / "01b_quota_boundary_observations.json",
    )

    # Create synthetic external private denylist outside tmp_path dataset
    deny_file = tmp_path.parent / f"{tmp_path.name}_synthetic_denylist.json"
    deny_file.write_text(
        json.dumps(
            {
                "forbidden_literals": ["host-alpha-01", "examplecity", "example_alert_feed"],
                "model_name_sanitize": {"local/CorpBilling-Qwen3-0.6B": "local/DomainBilling-Qwen3-0.6B"},
                "domain_token_replacements": [["DOM_CORP_ACCESS", "DOM_NETOPS_ACCESS"]],
                "safety_action_generalize": {"P2_REGION_INTERNAL": ["P2_REGIONAL_WATCH", "P2"]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENTOPS_PRIVATE_DENYLIST_PATH", str(deny_file))
    try:
        cfg = load_private_denylist()
        assert sanitize_model_name("local/CorpBilling-Qwen3-0.6B", private_config=cfg) == "local/DomainBilling-Qwen3-0.6B"
        assert sanitize_taxonomy_id("ARCH::DOM_CORP_ACCESS", private_config=cfg) == "ARCH::DOM_NETOPS_ACCESS"
        act, prio, imp = generalize_safety_action("P2_REGION_INTERNAL", None, private_config=cfg)
        assert act == "P2_REGIONAL_WATCH" and prio == "P2" and imp is True

        # Inject forbidden synthetic literal into scripts/ -> full-repo gate MUST fail
        (tmp_path / "scripts" / "leaky_script.py").write_text("TARGET = 'host-alpha-01 in ExampleCity'\n", encoding="utf-8")
        rep = verify_dataset(tmp_path, require_ner=False, check_manifest=False, check_docs=False, check_repo_files=True)
        assert rep["verdict"] == "FAIL"
        assert any(lk["file"] == "scripts/leaky_script.py" for lk in rep["deterministic_leaks"])
    finally:
        if deny_file.exists():
            deny_file.unlink()


def test_build_read_jsonl_fails_closed_on_missing_required_file(tmp_path: pathlib.Path) -> None:
    """build_dataset._read_jsonl MUST raise FileNotFoundError when required=True and source is absent."""
    with pytest.raises(FileNotFoundError):
        _read_jsonl(tmp_path / "does_not_exist.jsonl", required=True)


@pytest.mark.local_ner
def test_negative_live_airlock_ner_catches_person_name() -> None:
    """Optional live :18921 Airlock NER MUST flag synthetic PERSON and LOGIN strings that regex alone cannot catch."""
    ner_url = _require_local_ner_or_skip()
    ner_res = scan_strings_airlock_ner(
        [
            "Contact Alice Vance regarding account review",
            "login alice_dev_01",
        ],
        base_url=ner_url,
    )
    labels_hit = {f["label"] for f in ner_res["findings"]}
    assert "PERSON" in labels_hit, f"Live NER missed PERSON: {ner_res}"
    assert "LOGIN" in labels_hit, f"Live NER missed LOGIN: {ner_res}"


def test_negative_unreachable_ner_fails_closed() -> None:
    """When Airlock NER is unreachable and require_ner=True, verifier MUST fail-closed (never fail-open)."""
    rep = verify_dataset(
        DATASET_ROOT,
        ner_url="http://127.0.0.1:19999",
        require_ner=True,
        check_manifest=False,
        check_docs=False,
    )
    assert rep["verdict"] == "FAIL"
    assert any("unreachable" in e.lower() for e in rep["parity_errors"])


def test_schema_validator_rejects_bad_types_and_extra_fields() -> None:
    """Zero-dep schema validator must fail on missing keys, wrong types, and extra fields."""
    schema = json.loads((DATASET_ROOT / "schemas" / "01_kahn_swarm_dispatch_traces.schema.json").read_text(encoding="utf-8"))
    first_rec = json.loads((DATASET_ROOT / "data" / "01_kahn_swarm_dispatch_traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert validate_record_against_schema(first_rec, schema) == []

    bad_extra = dict(first_rec, raw_prompt="should not be allowed")
    assert any("additional properties" in e for e in validate_record_against_schema(bad_extra, schema))

    bad_type = dict(first_rec, elapsed_s="not_a_number")
    assert len(validate_record_against_schema(bad_type, schema)) >= 1

    bad_missing = dict(first_rec)
    del bad_missing["run_hash"]
    assert any("missing required key" in e for e in validate_record_against_schema(bad_missing, schema))


def test_pseudonymizer_domain_separation_and_sanitizers() -> None:
    """Verify HMAC domain separation, salt unlinkability, and safety/model/domain sanitizers."""
    salt_a = b"0123456789abcdef0123456789abcdef"
    salt_b = b"fedcba9876543210fedcba9876543210"
    p1 = Pseudonymizer(salt_bytes=salt_a)
    p1_clone = Pseudonymizer(salt_bytes=salt_a)
    p2 = Pseudonymizer(salt_bytes=salt_b)
    assert p1.token("run", "same_id") != p2.token("run", "same_id")
    assert p1.token("run", "same_id") != p1.token("wrk", "same_id")
    assert p1.token("run", "same_id") == p1_clone.token("run", "same_id")

    act, prio, imp = generalize_safety_action("P2_REGIONAL_WATCH", None)
    assert act == "P2_REGIONAL_WATCH" and prio == "P2" and imp is True
    assert scan_text_deterministic(act) == []

    assert normalize_model_family("OpenAI-GPT") == "openai-gpt"
    assert normalize_model_family("Alibaba-Qwen") == "alibaba-qwen"


def test_quickstart_analysis_and_cli_exit_zero() -> None:
    """Run quickstart_analysis.py both in-process and as a standalone subprocess."""
    summary = run_analysis(DATASET_ROOT)
    s01 = summary["splits"]["01_dispatch_traces"]
    assert s01["unique_runs"] >= 1200
    assert s01["by_backend"]["medor_bus"]["aggregate_non_gen_wait_matched_pct"] > 70.0

    s02 = summary["splits"]["02_rsi_convergence"]
    assert s02["defects_unique_run_peak_sum"]["P0"] < s02["defects_cumulative_wave_sum"]["P0"]
    fo = s02["final_run_outcomes"]
    assert fo["window_right_censored"] + fo["stopped_early_incomplete"] == fo["right_censored_continue_total"]

    s03 = summary["splits"]["03_airlock_arenas"]
    assert s03["zero_leak_verified_pct"] == 100.0
    assert s03["total_leak_violations"] == 0

    s05 = summary["splits"]["05_zero_vram_guardrails"]
    assert s05["safety_triage_agreement_mapped_wilson95"]["rate"] > 0.60

    s06 = summary["splits"]["06_colab_and_daily_ops"]
    assert s06["total_root_chats_10d"] == 192
    assert s06["total_subagent_chats_10d"] == 402

    ci = wilson_ci95(626, 1000)
    assert 0.59 < ci["ci95_low"] < ci["rate"] < ci["ci95_high"] < 0.66

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "quickstart_analysis.py"), "--dataset-root", str(DATASET_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"quickstart_analysis CLI failed: {proc.stderr}"
    assert "AgentOps-10D Quickstart Baseline Summary" in proc.stdout


def test_manifest_rejects_path_traversal_and_truncation(tmp_path: pathlib.Path) -> None:
    """Manifest gate MUST reject path traversal entries and missing required split entries."""
    (tmp_path / "data").mkdir()
    (tmp_path / "schemas").mkdir()
    for data_name, schema_name in SPLIT_PAIRS:
        shutil.copy2(DATASET_ROOT / "schemas" / schema_name, tmp_path / "schemas" / schema_name)
        first_line = (DATASET_ROOT / "data" / data_name).read_text(encoding="utf-8").splitlines()[0]
        (tmp_path / "data" / data_name).write_text(first_line + "\n", encoding="utf-8")
    shutil.copy2(
        DATASET_ROOT / "data" / "01b_quota_boundary_observations.json",
        tmp_path / "data" / "01b_quota_boundary_observations.json",
    )

    bad_manifest = {
        "schema": "agentops-10d.manifest.v1",
        "split_row_counts": {dn: 1 for dn, _ in SPLIT_PAIRS},
        "total_rows_across_6_splits": len(SPLIT_PAIRS),
        "files": {
            "../escape.txt": {"bytes": 1, "sha256": "0" * 64},
        },
    }
    (tmp_path / "DATASET_MANIFEST.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    rep = verify_dataset(tmp_path, require_ner=False, check_manifest=True, check_docs=False)
    assert rep["verdict"] == "FAIL"
    assert any("traversal" in e.lower() for e in rep["manifest_errors"])
    assert any("missing required file entry" in e.lower() for e in rep["manifest_errors"])
