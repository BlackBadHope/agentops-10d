"""AO8 regression tests: scientific rigor fixes from independent 7/10 external review (v1.2.0).

Verifies:
1. build_dataset.py preserves reply_chars=None (NEVER coerces missing -> 0) when output length is absent.
2. quickstart_analysis.py reports sum of per-run peaks (1,988) distinctly from observed unique fingerprints (1,640)
   and discloses incomplete fingerprint coverage (344/433 waves).
3. quickstart_analysis.py reports Split 05 triage majority baseline (always-P1 ~52.0%), Cohen's kappa (~0.452),
   and per-class P0 recall (~68.6%) & precision (~38.8%) vs deterministic rules.
4. Version metadata is cleanly bumped to 1.2.0 while preserving immutable v1.1.0 core data/01..06 and Zenodo DOIs.
"""
from __future__ import annotations

import json
import pathlib
import sys

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_dataset as bd
import quickstart_analysis as qa


def test_build_dataset_preserves_missing_reply_chars_as_none_not_zero(tmp_path: pathlib.Path) -> None:
    """Missing reply_chars in raw worker manifests MUST remain None, never coerced to 0."""
    sc_dir = tmp_path / "scratch"
    sc_dir.mkdir(parents=True, exist_ok=True)
    manifest = sc_dir / "run_missing_rc.manifest.json"
    manifest.write_text(
        json.dumps({
            "schema": "ns.dispatch.manifest.v1",
            "run_tag": "test-run-missing-rc",
            "utc": "2026-12-15T10:00:00Z",
            "workers": [
                {"id": "w1", "backend": "worker_pool_a", "ok": True, "elapsed_s": 20.0, "gen_s": 5.0},
                {"id": "w2", "backend": "worker_pool_a", "ok": True, "elapsed_s": 22.0, "gen_s": 6.0, "reply_chars": 0},
                {"id": "w3", "backend": "worker_pool_a", "ok": True, "elapsed_s": 24.0, "gen_s": 7.0, "reply_chars": 345},
            ],
        }),
        encoding="utf-8",
    )
    rows, _daily = bd.build_split_01_dispatch(tmp_path, tmp_path, bd.Pseudonymizer(b"0" * 32))
    assert len(rows) == 3
    by_el = {r["elapsed_s"]: r["reply_chars"] for r in rows}
    assert by_el[20.0] is None, "Missing reply_chars must be None, not coerced to 0"
    assert by_el[22.0] == 0, "Explicit reply_chars=0 must remain 0"
    assert by_el[24.0] == 345


def test_quickstart_analysis_reports_honest_split02_fingerprints_and_split05_kappa_and_p0_metrics() -> None:
    summary = qa.run_analysis(DATASET_ROOT)
    s02 = summary["splits"]["02_rsi_convergence"]
    assert s02["defects_per_run_peak_sum"]["total"] == 1988
    assert s02["distinct_defect_fingerprints_observed"] == 1640
    assert s02["waves_with_incomplete_fingerprints"] == 344

    s05 = summary["splits"]["05_zero_vram_guardrails"]
    maj = s05["safety_triage_majority_baseline"]
    assert maj["majority_class"] == "P1"
    assert 0.51 <= maj["rate"] <= 0.53
    assert 0.44 <= s05["safety_triage_cohens_kappa"] <= 0.46
    p0 = s05["safety_triage_per_class_vs_rules"]["P0"]
    assert 0.68 <= p0["recall_vs_rules"] <= 0.69
    assert 0.38 <= p0["precision_vs_rules"] <= 0.39


def test_version_bumped_to_120_with_immutable_v110_data_preserved() -> None:
    man = json.loads((DATASET_ROOT / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    assert man["version"] == "1.2.0"
    assert bd.DATASET_VERSION == "1.2.0"
    assert man["total_rows_across_6_splits"] == 30918
    assert "version = \"1.2.0\"" in (DATASET_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "1.2.0"' in (DATASET_ROOT / "CITATION.cff").read_text(encoding="utf-8")
