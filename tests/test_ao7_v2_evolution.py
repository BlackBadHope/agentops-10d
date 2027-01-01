"""AO7 regression tests: additive Post-Dec-17 v2 Evolution Extension (Splits 07-09 + 3 SVG charts).

Ensures:
1. All 3 v2 JSONL splits pass strict JSON Schema, mathematical parity, SVG XML, and LEAKS=0 checks.
2. Tampered SHA-256 or broken XML entity in an SVG fails closed.
3. Immutable v1.1.0 Zenodo core splits (01..06, 30,918 rows) remain completely untouched.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_v2_evolution as vv2


def test_v2_evolution_extension_passes_full_verification() -> None:
    rep = vv2.verify_v2_extension(DATASET_ROOT)
    assert rep["ok"] is True, f"v2 extension verification failed: {rep}"
    assert rep["deterministic_leaks"] == []
    assert rep["schema_errors"] == []
    assert rep["parity_errors"] == []
    assert rep["svg_errors"] == []
    assert rep["manifest_errors"] == []
    assert rep["split_row_counts"]["09_honest_telemetry_ablation_144.jsonl"] == 144


def test_v2_evolution_verifier_fails_closed_on_tampered_svg_xml_and_sha(tmp_path: pathlib.Path) -> None:
    clone_ext = tmp_path / "extensions" / "v2_evolution"
    shutil.copytree(DATASET_ROOT / "extensions" / "v2_evolution", clone_ext)
    # Tamper one SVG with an invalid HTML entity (&times;) -> must fail both XML and SHA checks!
    bad_svg = clone_ext / "charts" / "chart-409-cliff-collapse.svg"
    bad_svg.write_text(bad_svg.read_text(encoding="utf-8").replace("18×", "18&times;"), encoding="utf-8")
    rep = vv2.verify_v2_extension(tmp_path)
    assert rep["ok"] is False
    assert any("XML parse error" in e for e in rep["svg_errors"])
    assert any("SHA-256 mismatch" in e for e in rep["manifest_errors"])
