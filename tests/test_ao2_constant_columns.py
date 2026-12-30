"""AO2 regression tests: programmatic constant-column detection and schema/README consistency.

Covers:
- Programmatic detection of ALL strictly-constant and non-null-constant columns across all 6 splits.
- Schema + README documentation consistency for every detected constant column (no hardcoded allowlist).
- Synthetic edge cases (unhashable list/dict values, all-null columns, bool-vs-int distinction,
  non-null-constant mixed with nulls, and non-constant variance with zero false positives).
"""
from __future__ import annotations

import json
import pathlib
import sys

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_dataset as vd


def test_detect_constant_columns_exported_and_covers_all_real_splits() -> None:
    """verify_dataset.detect_constant_columns MUST exist and detect all constant columns across all 6 splits."""
    assert hasattr(vd, "detect_constant_columns"), "verify_dataset.detect_constant_columns is missing"
    audit = vd.detect_constant_columns(DATASET_ROOT)

    assert set(audit.keys()) == {dn for dn, _ in vd.SPLIT_PAIRS}

    s01 = audit["01_kahn_swarm_dispatch_traces.jsonl"]
    assert set(s01["constant_columns"].keys()) == {
        "role",
        "singleflight_wait_s",
        "captcha_paused",
        "pacer_throttled",
    }
    assert s01["constant_columns"]["role"]["value"] == "arbiter"
    assert s01["constant_columns"]["singleflight_wait_s"]["value"] == 0.0
    assert s01["constant_columns"]["captcha_paused"]["value"] is False
    assert s01["constant_columns"]["pacer_throttled"]["value"] is False

    s05 = audit["05_zero_vram_guardrail_telemetry.jsonl"]
    assert set(s05["constant_columns"].keys()) == {"is_test_record"}
    assert s05["constant_columns"]["is_test_record"]["value"] is False

    for split_no_strict in (
        "02_rsi_convergence_trajectories.jsonl",
        "03_airlock_llm_arenas.jsonl",
        "04_mcp_ablation_and_kpn_protocols.jsonl",
        "06_colab_ml_factory_and_daily_ops.jsonl",
    ):
        assert audit[split_no_strict]["constant_columns"] == {}, (
            f"Unexpected strictly constant columns in {split_no_strict}: {audit[split_no_strict]['constant_columns']}"
        )

    s03_nn = audit["03_airlock_llm_arenas.jsonl"]["non_null_constant_columns"]
    assert "airlock_leak_violations" in s03_nn
    assert s03_nn["airlock_leak_violations"]["non_null_value"] == 0

    s06_nn = audit["06_colab_ml_factory_and_daily_ops.jsonl"]["non_null_constant_columns"]
    assert "subscription_tier" in s06_nn
    assert s06_nn["subscription_tier"]["non_null_value"] == "SUBSCRIPTION_TIER_PRO_PLUS"
    assert "active_compiled_routes_snapshot" in s06_nn
    assert s06_nn["active_compiled_routes_snapshot"]["non_null_value"] == 775


def test_every_detected_constant_column_documented_in_schema_and_readme() -> None:
    """Every programmatically detected constant/non-null-constant column MUST be explained in its schema & README."""
    audit = vd.detect_constant_columns(DATASET_ROOT)
    readme = (DATASET_ROOT / "README.md").read_text(encoding="utf-8")
    readme_low = readme.lower()

    assert "constant" in readme_low or "zero-variance" in readme_low, (
        "README.md must include an explicit section documenting constant/zero-variance columns"
    )

    schema_by_data = dict(vd.SPLIT_PAIRS)
    for data_name, info in audit.items():
        schema = json.loads((DATASET_ROOT / "schemas" / schema_by_data[data_name]).read_text(encoding="utf-8"))
        props = schema.get("properties") or {}

        for col in info["constant_columns"]:
            desc = str((props.get(col) or {}).get("description") or "")
            assert len(desc) >= 20, f"Schema {schema_by_data[data_name]} missing explanation for constant column {col!r}"
            assert any(kw in desc.lower() for kw in ("constant", "single value", "all rows", "zero-variance", "invariant")), (
                f"Schema description for {data_name}.{col} must explicitly note constancy: {desc!r}"
            )
            assert col in readme, f"README.md must document strictly constant column {col!r} from {data_name}"

        for col in info["non_null_constant_columns"]:
            desc = str((props.get(col) or {}).get("description") or "")
            assert len(desc) >= 20, (
                f"Schema {schema_by_data[data_name]} missing explanation for non-null-constant column {col!r}"
            )
            assert col in readme, f"README.md must document non-null-constant column {col!r} from {data_name}"


def test_verify_dataset_report_includes_constant_columns_audit() -> None:
    """verify_dataset report MUST expose programmatic `constant_columns_audit` metadata."""
    rep = vd.verify_dataset(
        DATASET_ROOT,
        require_ner=False,
        check_manifest=False,
        check_docs=False,
        check_repo_files=False,
    )
    assert "constant_columns_audit" in rep, "verify_dataset report missing `constant_columns_audit`"
    assert "role" in rep["constant_columns_audit"]["01_kahn_swarm_dispatch_traces.jsonl"]["constant_columns"]
    assert "is_test_record" in rep["constant_columns_audit"]["05_zero_vram_guardrail_telemetry.jsonl"]["constant_columns"]


def test_detect_constant_columns_synthetic_edge_cases(tmp_path: pathlib.Path) -> None:
    """Detector MUST handle unhashable types, all-null columns, bool-vs-int, non-null constants, and varying columns."""
    assert hasattr(vd, "detect_constant_columns"), "verify_dataset.detect_constant_columns is missing"
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Edge case 1: constant string, bool, float, list, dict + all-null + non-null constant + varying + bool-vs-int
    rows = [
        {
            "const_str": "only",
            "const_bool": False,
            "const_list": ["a", "b"],
            "const_dict": {"k": 1},
            "all_null": None,
            "nn_const": "pro",
            "varying_num": 1.0,
            "bool_vs_int": False,
        },
        {
            "const_str": "only",
            "const_bool": False,
            "const_list": ["a", "b"],
            "const_dict": {"k": 1},
            "all_null": None,
            "nn_const": None,
            "varying_num": 2.5,
            "bool_vs_int": 0,
        },
        {
            "const_str": "only",
            "const_bool": False,
            "const_list": ["a", "b"],
            "const_dict": {"k": 1},
            "all_null": None,
            "nn_const": "pro",
            "varying_num": 1.0,
            "bool_vs_int": False,
        },
    ]
    split_name = vd.SPLIT_PAIRS[0][0]
    (data_dir / split_name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Edge case 2: another split with zero constant columns
    split_2 = vd.SPLIT_PAIRS[1][0]
    (data_dir / split_2).write_text(
        json.dumps({"a": 1, "b": "x"}) + "\n" + json.dumps({"a": 2, "b": "y"}) + "\n",
        encoding="utf-8",
    )

    audit = vd.detect_constant_columns(tmp_path)
    s1 = audit[split_name]
    assert set(s1["constant_columns"].keys()) == {"const_str", "const_bool", "const_list", "const_dict", "all_null"}
    assert s1["constant_columns"]["all_null"]["value"] is None
    assert s1["constant_columns"]["const_list"]["value"] == ["a", "b"]
    assert "bool_vs_int" not in s1["constant_columns"], "False and 0 must not be conflated as a single constant value"
    assert "varying_num" not in s1["constant_columns"]
    assert set(s1["non_null_constant_columns"].keys()) == {"nn_const"}
    assert s1["non_null_constant_columns"]["nn_const"] == {
        "non_null_value": "pro",
        "non_null_count": 2,
        "null_count": 1,
    }

    s2 = audit[split_2]
    assert s2["constant_columns"] == {}
    assert s2["non_null_constant_columns"] == {}


def test_readme_clarifies_pacer_throttled_vs_pacer_wait_s_and_role_constant() -> None:
    """README must explain that pacer_throttled=False coexists with non-zero per-worker pacer_wait_s and role is constant."""
    readme = (DATASET_ROOT / "README.md").read_text(encoding="utf-8")
    assert "pacer_throttled" in readme and "pacer_wait_s" in readme
    assert "singleflight_wait_s" in readme and "captcha_paused" in readme
    assert "is_test_record" in readme
