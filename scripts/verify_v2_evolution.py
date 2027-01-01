"""Fail-closed verifier for the additive AgentOps-10D v2 Evolution Extension (Post-Dec-17 -> Jan 1, 2027).

Validates:
1. All 3 additive v2 JSONL splits (07, 08, 09) against strict JSON Schemas.
2. Mathematical & domain parity (e.g., Dec 28 18x HTTP 409 cliff collapse, 0 shift errors, 0 CAPTCHAs, 144/144 LIVE_DIRECT).
3. All 3 standalone vector SVG charts are strict well-formed XML with <title> and <desc>.
4. Zero deterministic OPSEC/PII leaks across the entire extensions/v2_evolution/ tree.
5. Exact SHA-256 & row-count match against extensions/v2_evolution/EXTENSION_MANIFEST.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import xml.etree.ElementTree as ET
from typing import Any

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from anonymizer import scan_text_deterministic, walk_json_strings
from verify_dataset import sha256_file, validate_record_against_schema

V2_SPLITS: tuple[tuple[str, str], ...] = (
    ("07_multiweek_fleet_daily_rollup.jsonl", "07_multiweek_fleet_daily_rollup.schema.json"),
    ("08_xyz_matrix_factorial_campaigns.jsonl", "08_xyz_matrix_factorial_campaigns.schema.json"),
    ("09_honest_telemetry_ablation_144.jsonl", "09_honest_telemetry_ablation_144.schema.json"),
)


def verify_v2_extension(dataset_root: pathlib.Path) -> dict[str, Any]:
    ext_dir = dataset_root / "extensions" / "v2_evolution"
    sch_dir = ext_dir / "schemas"
    cht_dir = ext_dir / "charts"
    report: dict[str, Any] = {
        "ok": False,
        "split_row_counts": {},
        "schema_errors": [],
        "parity_errors": [],
        "svg_errors": [],
        "manifest_errors": [],
        "deterministic_leaks": [],
    }
    if not ext_dir.is_dir():
        report["manifest_errors"].append("Missing extensions/v2_evolution directory")
        return report

    loaded: dict[str, list[dict[str, Any]]] = {}
    for data_fn, sch_fn in V2_SPLITS:
        dp = ext_dir / data_fn
        sp = sch_dir / sch_fn
        if not dp.is_file() or not sp.is_file():
            report["manifest_errors"].append(f"Missing v2 pair: {data_fn} / {sch_fn}")
            continue
        schema = json.loads(sp.read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        for idx, line in enumerate(dp.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            errs = validate_record_against_schema(rec, schema)
            if errs:
                report["schema_errors"].extend(f"{data_fn}:{idx}: {e}" for e in errs[:5])
            for jpath, sval in walk_json_strings(rec, f"{data_fn}:{idx}"):
                for lk in scan_text_deterministic(sval, allow_cyrillic=False):
                    report["deterministic_leaks"].append({"file": data_fn, "path": jpath, **lk})
            rows.append(rec)
        loaded[data_fn] = rows
        report["split_row_counts"][data_fn] = len(rows)

    # Mathematical & historical parity checks
    r07 = loaded.get("07_multiweek_fleet_daily_rollup.jsonl") or []
    if len(r07) < 20:
        report["parity_errors"].append(f"Split 07 expected >=20 days, got {len(r07)}")
    else:
        by_day = {r["day_utc"]: r for r in r07}
        if sum(r["mcp_captcha_triggers"] for r in r07) != 0:
            report["parity_errors"].append("Split 07 unexpected non-zero CAPTCHA count")
        if sum(r["shift_task_errors"] for r in r07) != 0:
            report["parity_errors"].append("Split 07 unexpected non-zero shift task errors")
        if not by_day.get("2027-01-01", {}).get("is_partial_utc_day"):
            report["parity_errors"].append("Split 07 must mark 2027-01-01 as is_partial_utc_day=true")
        dec25 = by_day.get("2026-12-25", {})
        dec30 = by_day.get("2026-12-30", {})
        if not (dec25.get("mcp_http_409_rate_pct", 0) > 4.0 and dec30.get("mcp_http_409_rate_pct", 99) < 0.5):
            report["parity_errors"].append("Split 07 missing verified Dec 28 409 conflict collapse signal")

    r08 = loaded.get("08_xyz_matrix_factorial_campaigns.jsonl") or []
    if len(r08) < 30:
        report["parity_errors"].append(f"Split 08 expected >=30 XYZ campaigns, got {len(r08)}")

    r09 = loaded.get("09_honest_telemetry_ablation_144.jsonl") or []
    if len(r09) != 144:
        report["parity_errors"].append(f"Split 09 expected exactly 144 LIVE_DIRECT rows, got {len(r09)}")
    else:
        # Verify unfiltered OPSEC cliff (X3=B) always fails opsec_zero_leak_pass==0.0
        x3b = [r for r in r09 if r["x3_opsec_gate_level"] == "B"]
        if not x3b or any(r["opsec_zero_leak_pass"] != 0.0 for r in x3b):
            report["parity_errors"].append("Split 09 X3=B OPSEC cliff must have opsec_zero_leak_pass==0.0")
        full_ok = [r for r in r09 if r["x1_visibility_level"] == "B" and r["x2_tail_metrics_level"] == "A" and r["x3_opsec_gate_level"] == "0"]
        if not full_ok or any(r["load_visibility_recall"] != 1.0 or r["opsec_zero_leak_pass"] != 1.0 for r in full_ok):
            report["parity_errors"].append("Split 09 full Pareto vector (X1=B,X2=A,X3=0) must hit 1.0 recall & 1.0 opsec")

    # Strict XML & OPSEC scan of all 3 SVG charts
    svgs = sorted(cht_dir.glob("*.svg")) if cht_dir.is_dir() else []
    if len(svgs) < 3:
        report["svg_errors"].append(f"Expected >=3 SVG charts, found {len(svgs)}")
    for sp in svgs:
        raw = sp.read_text(encoding="utf-8")
        try:
            root = ET.fromstring(raw)
            if not any(el.tag.endswith("title") and (el.text or "").strip() for el in root.iter()):
                report["svg_errors"].append(f"{sp.name}: missing <title>")
            if not any(el.tag.endswith("desc") and (el.text or "").strip() for el in root.iter()):
                report["svg_errors"].append(f"{sp.name}: missing <desc>")
        except Exception as exc:
            report["svg_errors"].append(f"{sp.name}: XML parse error: {exc}")
        for lk in scan_text_deterministic(raw, allow_cyrillic=False):
            report["deterministic_leaks"].append({"file": sp.name, "path": "svg", **lk})

    # Verify EXTENSION_MANIFEST.json SHA-256 & row counts
    mp = ext_dir / "EXTENSION_MANIFEST.json"
    if not mp.is_file():
        report["manifest_errors"].append("Missing extensions/v2_evolution/EXTENSION_MANIFEST.json")
    else:
        mobj = json.loads(mp.read_text(encoding="utf-8"))
        files_map = mobj.get("files") or {}
        for rel, meta in files_map.items():
            fp = (ext_dir / rel).resolve()
            if not fp.is_relative_to(ext_dir.resolve()) or not fp.is_file():
                report["manifest_errors"].append(f"Invalid/missing extension manifest path: {rel}")
                continue
            if sha256_file(fp) != meta.get("sha256"):
                report["manifest_errors"].append(f"SHA-256 mismatch for {rel}")
            if rel in report["split_row_counts"] and meta.get("rows") != report["split_row_counts"][rel]:
                report["manifest_errors"].append(f"Row mismatch for {rel}")

    report["ok"] = (
        not report["schema_errors"]
        and not report["parity_errors"]
        and not report["svg_errors"]
        and not report["manifest_errors"]
        and not report["deterministic_leaks"]
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify AgentOps-10D v2 Evolution Extension")
    ap.add_argument("--dataset-root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    args = ap.parse_args()
    rep = verify_v2_extension(args.dataset_root)
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
