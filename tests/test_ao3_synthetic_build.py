"""AO3 regression tests: end-to-end verifiability of build_dataset.py on synthetic raw fixtures.

Tests:
1. Committed zero-PII synthetic raw fixture tree builds end-to-end via CLI (`build_dataset.py`),
   passes `verify_dataset.py --skip-ner-offline-only` (LEAKS=0), and passes `quickstart_analysis.py`.
2. Deterministic rebuild parity (same salt -> byte-identical splits; different salt -> unlinkable hashes).
3. Edge case 1: malformed JSON rows, non-dict lines, out-of-window timestamps, excluded `gemini-*`
   artifact folders, and pre-window file mtimes (git checkout date independence).
4. Edge case 2: PII / secret / private-denylist scrubbing trigger (all raw PII/secrets stripped or
   HMAC-pseudonymized so built dataset passes verify_dataset with LEAKS=0).
5. Edge case 3: multi-split constant vs non-constant field extraction (proving Split 01 `role`,
   `singleflight_wait_s`, `captcha_paused`, `pacer_throttled` and Split 05 `is_test_record` preserve
   variance when raw inputs vary).
6. Edge case 4: fail-closed behavior when any required raw source file is absent.
7. CI workflow runs `build_dataset.py` end-to-end on the synthetic raw fixtures.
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
FIXTURE_ROOT = DATASET_ROOT / "tests" / "fixtures" / "synthetic_raw"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_dataset import build_all
from verify_dataset import SPLIT_PAIRS, detect_constant_columns, verify_dataset

FIXED_SALT_A = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
FIXED_SALT_B = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"


def _copy_fixture_tree(tmp_path: pathlib.Path) -> pathlib.Path:
    assert FIXTURE_ROOT.is_dir(), f"Missing synthetic raw fixture directory: {FIXTURE_ROOT}"
    dst = tmp_path / "synthetic_raw"
    shutil.copytree(FIXTURE_ROOT, dst)
    return dst


def test_synthetic_raw_fixtures_build_and_verify_end_to_end_via_cli(tmp_path: pathlib.Path) -> None:
    """Running build_dataset.py -> verify_dataset.py -> quickstart_analysis.py on synthetic fixtures MUST pass."""
    assert FIXTURE_ROOT.is_dir(), f"Missing synthetic raw fixture directory: {FIXTURE_ROOT}"
    out_dir = tmp_path / "built_dataset"

    build_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "build_dataset.py"),
            "--source-root",
            str(FIXTURE_ROOT),
            "--session-root",
            str(FIXTURE_ROOT / "sessions"),
            "--dataset-root",
            str(out_dir),
            "--salt-hex",
            FIXED_SALT_A,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, f"build_dataset.py failed:\n{build_proc.stdout}\n{build_proc.stderr}"
    assert "BUILT AgentOps-10D" in build_proc.stdout

    verify_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_dataset.py"),
            "--dataset-root",
            str(out_dir),
            "--skip-ner-offline-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, f"verify_dataset.py failed:\n{verify_proc.stdout}\n{verify_proc.stderr}"
    assert "VERDICT=PASS LEAKS=0" in verify_proc.stdout

    qs_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quickstart_analysis.py"),
            "--dataset-root",
            str(out_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert qs_proc.returncode == 0, f"quickstart_analysis.py failed:\n{qs_proc.stdout}\n{qs_proc.stderr}"
    summary = json.loads(qs_proc.stdout)
    assert len(summary["splits"]) == 6
    assert summary["splits"]["06_colab_and_daily_ops"]["total_root_chats_10d"] >= 1
    assert summary["splits"]["06_colab_and_daily_ops"]["total_subagent_chats_10d"] >= 1


def test_synthetic_build_deterministic_and_salt_unlinkable(tmp_path: pathlib.Path) -> None:
    """Same salt produces byte-identical splits; different salt produces unlinkable HMAC tokens."""
    src = _copy_fixture_tree(tmp_path)
    out_a1 = tmp_path / "out_a1"
    out_a2 = tmp_path / "out_a2"
    out_b = tmp_path / "out_b"

    m1 = build_all(src, out_a1, session_root=src / "sessions", salt_hex=FIXED_SALT_A)
    m2 = build_all(src, out_a2, session_root=src / "sessions", salt_hex=FIXED_SALT_A)
    mb = build_all(src, out_b, session_root=src / "sessions", salt_hex=FIXED_SALT_B)

    assert m1["pseudonymization"]["salt_commitment_sha256_16"] == m2["pseudonymization"]["salt_commitment_sha256_16"]
    assert m1["pseudonymization"]["salt_commitment_sha256_16"] != mb["pseudonymization"]["salt_commitment_sha256_16"]

    for data_name, _ in SPLIT_PAIRS:
        b1 = (out_a1 / "data" / data_name).read_bytes()
        b2 = (out_a2 / "data" / data_name).read_bytes()
        assert b1 == b2, f"Non-deterministic build output for {data_name}"

    r1 = json.loads((out_a1 / "data" / "01_kahn_swarm_dispatch_traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    rb = json.loads((out_b / "data" / "01_kahn_swarm_dispatch_traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert r1["run_hash"] != rb["run_hash"]
    assert r1["worker_hash"] != rb["worker_hash"]


def test_synthetic_build_edge_case_malformed_rows_out_of_window_and_old_mtimes(tmp_path: pathlib.Path) -> None:
    """Builder MUST tolerate malformed JSON, drop out-of-window/excluded rows, and ignore pre-window file mtimes."""
    src = _copy_fixture_tree(tmp_path)

    # Set ALL file mtimes to 2025-01-01 (earlier than WINDOW_START_TS) to simulate git checkout on earlier dates
    early_ts = 1735689600.0
    for fp in src.rglob("*"):
        if fp.is_file():
            os.utime(fp, (early_ts, early_ts))

    # Inject malformed JSON lines, non-dict lines, and out-of-window records
    bad_lines = (
        "\n"
        "{not valid json\n"
        "[1, 2, 3]\n"
        "\"bare string\"\n"
        '{"utc": "2026-11-01T00:00:00Z", "ts_utc": "2026-11-01T00:00:00Z", "run_id": "too_early", "verdict": "SATURATED_PASS"}\n'
        '{"utc": "2026-12-25T00:00:00Z", "ts_utc": "2026-12-25T00:00:00Z", "run_id": "too_late", "verdict": "SATURATED_PASS"}\n'
    )
    for rel in (
        "operator-tools/rsi-convergence-gate/state/convergence_ledger.jsonl",
        "artifacts/llm-arena/wave3_opencode_airlock_raw.jsonl",
        "lab/results/safety_triage_shadow.jsonl",
        "lab/results/cu_ledger.jsonl",
    ):
        with (src / rel).open("a", encoding="utf-8") as f:
            f.write(bad_lines)

    # Malformed manifest + excluded gemini-* artifact directory manifest
    (src / "scratch" / "corrupt.manifest.json").write_text("{broken manifest", encoding="utf-8")
    excl_dir = src / "artifacts" / "gemini-excluded-test"
    excl_dir.mkdir(parents=True, exist_ok=True)
    (excl_dir / "excluded.manifest.json").write_text(
        json.dumps(
            {
                "schema": "ns.dispatch.manifest.v1",
                "run_tag": "should_never_be_included",
                "utc": "2026-12-10T10:00:00Z",
                "workers": [{"id": "w_excl", "ok": True, "elapsed_s": 5.0}],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_malformed"
    build_all(src, out_dir, session_root=src / "sessions", salt_hex=FIXED_SALT_A)
    rep = verify_dataset(out_dir, require_ner=False, check_manifest=True, check_docs=False, check_repo_files=False)
    assert rep["verdict"] == "PASS", f"Verification failed on malformed-row edge case: {rep}"
    assert rep["leaks_total"] == 0
    assert rep["split_row_counts"]["01_kahn_swarm_dispatch_traces.jsonl"] >= 2

    # Ensure daily_ops_rollup still captured root & subagent chats despite early file mtimes
    s06_rows = [
        json.loads(line)
        for line in (out_dir / "data" / "06_colab_ml_factory_and_daily_ops.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rollups = [r for r in s06_rows if r["record_kind"] == "daily_ops_rollup"]
    assert sum(r["daily_root_chats"] for r in rollups) >= 1
    assert sum(r["daily_subagent_chats"] for r in rollups) >= 1


def test_synthetic_build_edge_case_pii_and_denylist_scrubbing(tmp_path: pathlib.Path) -> None:
    """Raw PII/secrets and private-denylist tokens in raw inputs MUST be scrubbed/hashed to LEAKS=0."""
    src = _copy_fixture_tree(tmp_path)

    # Assemble synthetic PII/secrets dynamically so repo static OPSEC scan stays clean
    raw_win_path = "\\".join(("C:", "Users", "alice_dev", "private_repo", "module.py"))
    raw_email = "@".join(("alice_dev", "corp-example.invalid"))
    raw_secret = "sk-" + "9876543210abcdef" + "fedcba"
    raw_ip = ".".join(("10", "44", "55", "66"))
    raw_cyrillic = "".join((chr(1058), chr(1088), chr(1077), chr(1074), chr(1086), chr(1075), chr(1072)))

    denylist = tmp_path / "synthetic_private_denylist.json"
    denylist.write_text(
        json.dumps(
            {
                "forbidden_literals": ["corpsecretmodel", "dom_private_isp", "p2_private_city"],
                "model_name_sanitize": {"local/CorpSecretModel-1B": "local/SanitizedDomain-1B"},
                "domain_token_replacements": [["DOM_PRIVATE_ISP", "DOM_NETOPS_GENERIC"]],
                "safety_action_generalize": {"P2_PRIVATE_CITY": ["P2_REGIONAL_WATCH", "P2"]},
                "host_pool_tokens": {"web_slot_pool_b": [raw_ip]},
            }
        ),
        encoding="utf-8",
    )

    # Inject raw PII into Split 01 host, Split 02 defect_fingerprints, Split 03 model, Split 05 raw alert text & action
    (src / "scratch" / "pii_host.manifest.json").write_text(
        json.dumps(
            {
                "schema": "ns.dispatch.manifest.v1",
                "run_tag": f"run_with_{raw_email}",
                "utc": "2026-12-12T12:00:00Z",
                "role": "arbiter",
                "output_mode": "audit",
                "workers": [
                    {
                        "id": f"wrk_{raw_secret}",
                        "backend": "web_browser",
                        "host": raw_ip,
                        "model": "gemini-neon",
                        "ok": True,
                        "elapsed_s": 12.0,
                        "gen_s": 4.0,
                        "pacer_wait_s": 1.0,
                        "reply_chars": 200,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with (src / "operator-tools/rsi-convergence-gate/state/convergence_ledger.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "run_id": f"rsi_{raw_email}",
                    "ts_utc": "2026-12-12T13:00:00Z",
                    "wave_n": 1,
                    "verdict": "SATURATED_PASS",
                    "counts": {"p0": 0, "p1": 0, "p2": 0},
                    "defect_fingerprints": [f"{raw_win_path}:L42:{raw_secret}"],
                    "duration_s": 10.0,
                }
            )
            + "\n"
        )
    with (src / "artifacts/llm-arena/wave3_opencode_airlock_raw.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "utc": "2026-12-12T14:00:00Z",
                    "model": "local/CorpSecretModel-1B",
                    "family": "alibaba-qwen",
                    "condition": "ARCH::DOM_PRIVATE_ISP",
                    "task": "task_pii_scrub",
                    "ok": True,
                    "elapsed_s": 3.2,
                    "score_100": 88.5,
                    "reply_chars": 400,
                    "prompt_chars": 150,
                    "airlock": {"zero_leak_verified": True, "pii_replaced": 3, "secrets_dropped": 1, "leak_violations": 0},
                }
            )
            + "\n"
        )
    with (src / "lab/results/safety_triage_shadow.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "utc": "2026-12-12T15:23:45Z",
                    "msg_id": f"msg_{raw_email}",
                    "raw_text": f"{raw_cyrillic} {raw_email} {raw_secret} {raw_win_path}",
                    "onnx_action": "P2_PRIVATE_CITY",
                    "onnx_prio": None,
                    "rule_prio": "P2",
                    "p0_prob": 0.05,
                    "urgency": 0.2,
                    "ms": 4.5,
                }
            )
            + "\n"
        )

    out_dir = tmp_path / "out_scrubbed"
    build_all(src, out_dir, session_root=src / "sessions", salt_hex=FIXED_SALT_A, denylist_path=denylist)
    rep = verify_dataset(
        out_dir,
        require_ner=False,
        check_manifest=True,
        check_docs=False,
        check_repo_files=False,
        denylist_path=denylist,
    )
    assert rep["verdict"] == "PASS", f"Scrubbed synthetic build failed verification: {rep}"
    assert rep["leaks_total"] == 0

    all_output_text = "\n".join((out_dir / "data" / dn).read_text(encoding="utf-8") for dn, _ in SPLIT_PAIRS)
    for forbidden in (raw_win_path, raw_email, raw_secret, raw_ip, raw_cyrillic, "CorpSecretModel", "DOM_PRIVATE_ISP", "P2_PRIVATE_CITY"):
        assert forbidden not in all_output_text, f"Raw sensitive value leaked into built output: {forbidden!r}"


def test_synthetic_build_edge_case_multi_split_constant_vs_varying_fields(tmp_path: pathlib.Path) -> None:
    """Builder MUST preserve non-constant values across splits when raw inputs contain variance."""
    src = _copy_fixture_tree(tmp_path)

    # Add a manifest exercising role=executor, singleflight_wait_s>0, captcha_paused=True, pacer_throttled=True
    (src / "scratch" / "varying_flags.manifest.json").write_text(
        json.dumps(
            {
                "schema": "ns.dispatch.manifest.v1",
                "run_tag": "run_varying_flags",
                "utc": "2026-12-15T09:00:00Z",
                "role": "executor",
                "output_mode": "codegen",
                "paused_captcha": {"paused": True, "count": 1},
                "account_pacer": {"throttled": True, "waited_s": 7.5},
                "workers": [
                    {
                        "id": "w_exec_1",
                        "backend": "medor_bus",
                        "host": "medor_slot",
                        "model": "gemini-neon",
                        "role": "executor",
                        "output_mode": "codegen",
                        "ok": True,
                        "elapsed_s": 25.0,
                        "gen_s": 6.0,
                        "pacer_wait_s": 7.5,
                        "singleflight_wait_s": 1.75,
                        "reply_chars": 800,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with (src / "lab/results/swarm_supervisor_prod_audit.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "utc": "2026-12-15T09:05:00Z",
                    "ms": 3.1,
                    "action": "PASS",
                    "severity": "NONE",
                    "flags": [],
                    "mode": "QA_AUDIT",
                    "tier_used": "tier0_fast",
                    "escalate_opus": False,
                    "board_cid_prefix": "synth_test_cid",
                    "seq": 99,
                    "is_test": True,
                }
            )
            + "\n"
        )

    out_dir = tmp_path / "out_varying"
    build_all(src, out_dir, session_root=src / "sessions", salt_hex=FIXED_SALT_A)
    rep = verify_dataset(out_dir, require_ner=False, check_manifest=True, check_docs=False, check_repo_files=False)
    assert rep["verdict"] == "PASS", f"Verification failed: {rep}"

    audit = detect_constant_columns(out_dir)
    s01_consts = audit["01_kahn_swarm_dispatch_traces.jsonl"]["constant_columns"]
    for col in ("role", "singleflight_wait_s", "captcha_paused", "pacer_throttled"):
        assert col not in s01_consts, f"Expected {col} to vary in multi-flag synthetic build"
    s05_consts = audit["05_zero_vram_guardrail_telemetry.jsonl"]["constant_columns"]
    assert "is_test_record" not in s05_consts, "Expected is_test_record to vary when is_test=True row is present"


def test_synthetic_build_fails_closed_when_required_source_missing(tmp_path: pathlib.Path) -> None:
    """Deleting a required raw telemetry source MUST raise FileNotFoundError (fail-closed)."""
    src = _copy_fixture_tree(tmp_path)
    (src / "operator-tools/professions-bank/evolution/utility_ledger.sql").unlink()
    with pytest.raises(FileNotFoundError):
        build_all(src, tmp_path / "out_missing_ledger", session_root=src / "sessions", salt_hex=FIXED_SALT_A)


def test_ci_workflow_runs_build_dataset_on_synthetic_fixtures() -> None:
    """GitHub Actions CI MUST execute build_dataset.py end-to-end on tests/fixtures/synthetic_raw."""
    ci_txt = (DATASET_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "build_dataset.py" in ci_txt, "CI workflow must run scripts/build_dataset.py on synthetic fixtures"
    assert "synthetic_raw" in ci_txt, "CI workflow must point build_dataset.py at tests/fixtures/synthetic_raw"
