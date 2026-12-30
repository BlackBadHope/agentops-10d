"""Fail-closed verifier for the AgentOps-10D public scientific dataset.

Checks:
1. JSON Schema structural & type validation for all 6 JSONL splits (zero-dep validator).
2. Mathematical & domain parity invariants across all 6 splits + quota companion table.
3. Deterministic OPSEC/PII regex & literal denylist scan (must yield LEAKS=0).
4. Live Airlock NER v5 (http://127.0.0.1:18921/scan) verification over exported strings (must yield LEAKS=0).
5. SHA-256 & row-count verification against DATASET_MANIFEST.json.

Exit code 0 = PASS (LEAKS=0). Non-zero = FAIL (fail-closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any

# Ensure scripts/ is importable regardless of CWD
_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from anonymizer import (
    PUBLIC_AI_VENDOR_EXACT_ALLOWLIST,
    PUBLIC_PROSE_SPAN_ALLOWLIST,
    check_airlock_ner_health,
    load_private_denylist,
    scan_strings_airlock_ner,
    scan_text_deterministic,
    walk_json_strings,
)

SPLIT_PAIRS: tuple[tuple[str, str], ...] = (
    ("01_kahn_swarm_dispatch_traces.jsonl", "01_kahn_swarm_dispatch_traces.schema.json"),
    ("02_rsi_convergence_trajectories.jsonl", "02_rsi_convergence_trajectories.schema.json"),
    ("03_airlock_llm_arenas.jsonl", "03_airlock_llm_arenas.schema.json"),
    ("04_mcp_ablation_and_kpn_protocols.jsonl", "04_mcp_ablation_and_kpn_protocols.schema.json"),
    ("05_zero_vram_guardrail_telemetry.jsonl", "05_zero_vram_guardrail_telemetry.schema.json"),
    ("06_colab_ml_factory_and_daily_ops.jsonl", "06_colab_ml_factory_and_daily_ops.schema.json"),
)

WINDOW_START_UTC = "2026-12-07T00:00:00Z"
WINDOW_END_UTC = "2026-12-17T02:10:00Z"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _matches_json_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "boolean":
        return type(val) is bool
    if expected == "integer":
        return type(val) is int
    if expected == "number":
        return type(val) in (int, float)
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return False


def validate_record_against_schema(rec: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Strict zero-dependency JSON Schema validator for object records."""
    errs: list[str] = []
    expected_types = schema.get("type")
    if expected_types is not None:
        tlist = [expected_types] if isinstance(expected_types, str) else list(expected_types)
        if not any(_matches_json_type(rec, t) for t in tlist):
            errs.append(f"{path}: type {type(rec).__name__} not in {tlist}")
            return errs

    if rec is None:
        return errs

    if "enum" in schema and rec not in schema["enum"]:
        errs.append(f"{path}: value {rec!r} not in enum {schema['enum']!r}")

    if isinstance(rec, str):
        if "minLength" in schema and len(rec) < int(schema["minLength"]):
            errs.append(f"{path}: len {len(rec)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.search(schema["pattern"], rec) is None:
            errs.append(f"{path}: {rec!r} does not match pattern {schema['pattern']!r}")

    if type(rec) in (int, float):
        if "minimum" in schema and rec < schema["minimum"]:
            errs.append(f"{path}: {rec} < minimum {schema['minimum']}")
        if "maximum" in schema and rec > schema["maximum"]:
            errs.append(f"{path}: {rec} > maximum {schema['maximum']}")

    if isinstance(rec, list) and "items" in schema:
        item_schema = schema["items"]
        for i, item in enumerate(rec):
            errs.extend(validate_record_against_schema(item, item_schema, f"{path}[{i}]"))

    if isinstance(rec, dict):
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for k in req:
            if k not in rec:
                errs.append(f"{path}: missing required key {k!r}")
        if schema.get("additionalProperties") is False:
            extra = set(rec.keys()) - set(props.keys())
            if extra:
                errs.append(f"{path}: unexpected additional properties {sorted(extra)}")
        for k, v in rec.items():
            if k in props:
                errs.extend(validate_record_against_schema(v, props[k], f"{path}.{k}"))

    return errs


def _canonical_value_key(val: Any) -> tuple[str, Any]:
    """Return a hashable, type-preserving key so bool False and int 0 are never conflated."""
    if val is None:
        return ("null", None)
    if type(val) is bool:
        return ("bool", val)
    if type(val) in (int, float):
        return ("number", float(val))
    if isinstance(val, str):
        return ("string", val)
    return ("json", json.dumps(val, sort_keys=True, ensure_ascii=True))


def detect_constant_columns_in_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Programmatically detect strictly-constant and non-null-constant columns in a list of records."""
    cols = sorted({k for r in rows for k in r.keys()})
    constant_columns: dict[str, dict[str, Any]] = {}
    non_null_constant_columns: dict[str, dict[str, Any]] = {}
    for col in cols:
        counts: dict[tuple[str, Any], int] = defaultdict(int)
        samples: dict[tuple[str, Any], Any] = {}
        for r in rows:
            val = r.get(col)
            key = _canonical_value_key(val)
            counts[key] += 1
            if key not in samples:
                samples[key] = val
        if len(counts) <= 1:
            only_key = next(iter(counts.keys())) if counts else ("null", None)
            constant_columns[col] = {
                "value": samples.get(only_key),
                "count": len(rows),
            }
        else:
            null_key = ("null", None)
            null_count = counts.get(null_key, 0)
            non_null_keys = [k for k in counts if k != null_key]
            if len(non_null_keys) == 1 and null_count > 0:
                nn_key = non_null_keys[0]
                non_null_constant_columns[col] = {
                    "non_null_value": samples[nn_key],
                    "non_null_count": counts[nn_key],
                    "null_count": null_count,
                }
    return {
        "rows": len(rows),
        "constant_columns": constant_columns,
        "non_null_constant_columns": non_null_constant_columns,
    }


def detect_constant_columns(dataset_root: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Programmatically audit all present JSONL splits for strictly-constant and non-null-constant columns."""
    data_dir = dataset_root.resolve() / "data"
    audit: dict[str, dict[str, Any]] = {}
    for data_name, _ in SPLIT_PAIRS:
        dp = data_dir / data_name
        if not dp.exists():
            continue
        rows: list[dict[str, Any]] = []
        with dp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict):
                    rows.append(rec)
        audit[data_name] = detect_constant_columns_in_rows(rows)
    return audit


ZENODO_DOI_RE = re.compile(r"^10\.5281/zenodo\.(\d+)$")


def verify_doi_metadata(dataset_root: pathlib.Path) -> dict[str, Any]:
    """Verify Concept DOI and Version DOI syntax and cross-file consistency across metadata and proof snapshot."""
    root = dataset_root.resolve()
    sources: dict[str, list[str]] = {}
    version_sources: dict[str, list[str]] = {}
    errors: list[str] = []

    cff_path = root / "CITATION.cff"
    if cff_path.is_file():
        cff_txt = cff_path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'^\s*doi\s*:\s*["\']?([^"\'\s]+)["\']?', cff_txt, re.M)
        if not m:
            errors.append("CITATION.cff: missing `doi:` field")
            sources["CITATION.cff"] = []
        else:
            doi_val = m.group(1).strip()
            sources["CITATION.cff"] = [doi_val]
            if not ZENODO_DOI_RE.fullmatch(doi_val):
                errors.append(f"CITATION.cff: invalid Zenodo DOI format {doi_val!r}")
    else:
        errors.append("Missing CITATION.cff")

    pp_path = root / "pyproject.toml"
    if pp_path.is_file():
        pp_txt = pp_path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'^\s*DOI\s*=\s*["\']([^"\']+)["\']', pp_txt, re.M)
        if not m:
            errors.append("pyproject.toml: missing `DOI = ...` URL entry")
            sources["pyproject.toml"] = []
        else:
            raw_url = m.group(1).strip()
            doi_val = re.sub(r"^https?://doi\.org/", "", raw_url, flags=re.I)
            sources["pyproject.toml"] = [doi_val]
            if not ZENODO_DOI_RE.fullmatch(doi_val):
                errors.append(f"pyproject.toml: invalid Zenodo DOI format {raw_url!r}")
    else:
        errors.append("Missing pyproject.toml")

    rm_path = root / "README.md"
    if rm_path.is_file():
        rm_txt = rm_path.read_text(encoding="utf-8", errors="replace")
        rm_concept_dois: list[str] = []
        for m in re.finditer(r"Concept DOI(?:\*\*|\s)*:?\s*`?(?:https?://doi\.org/)?([^`\s),]+)`?", rm_txt, re.I):
            rm_concept_dois.append(m.group(1).strip())
        for m in re.finditer(r"^\s*doi\s*=\s*\{([^}]+)\}", rm_txt, re.M):
            rm_concept_dois.append(m.group(1).strip())
        sources["README.md"] = rm_concept_dois
        if not rm_concept_dois:
            errors.append("README.md: missing Concept DOI / BibTeX doi entry")
        for dv in rm_concept_dois:
            if not ZENODO_DOI_RE.fullmatch(dv):
                errors.append(f"README.md: invalid Zenodo DOI format {dv!r}")

        rm_version_dois: list[str] = []
        for m in re.finditer(r"version DOI(?:\*\*|\s)*:?\s*`?(?:https?://doi\.org/)?([^`\s),]+)`?", rm_txt, re.I):
            rm_version_dois.append(m.group(1).strip())
        version_sources["README.md"] = rm_version_dois
        if not rm_version_dois:
            errors.append("README.md: missing version DOI entry")
        for vdv in rm_version_dois:
            if not ZENODO_DOI_RE.fullmatch(vdv):
                errors.append(f"README.md: invalid Zenodo version DOI format {vdv!r}")
    else:
        errors.append("Missing README.md")

    snap_rel = "docs/doi_verification_snapshot.json"
    snap_path = root / snap_rel
    snap_obj: dict[str, Any] | None = None
    if snap_path.is_file():
        try:
            parsed = json.loads(snap_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                errors.append(f"{snap_rel}: root must be a JSON object")
            else:
                snap_obj = parsed
                snap_c = str((parsed.get("concept_doi") or {}).get("doi") or "").strip()
                snap_v = str((parsed.get("version_doi") or {}).get("doi") or "").strip()
                sources[snap_rel] = [snap_c] if snap_c else []
                version_sources[snap_rel] = [snap_v] if snap_v else []
                if not ZENODO_DOI_RE.fullmatch(snap_c):
                    errors.append(f"{snap_rel}: invalid concept_doi.doi {snap_c!r}")
                if not ZENODO_DOI_RE.fullmatch(snap_v):
                    errors.append(f"{snap_rel}: invalid version_doi.doi {snap_v!r}")
        except Exception as exc:
            errors.append(f"{snap_rel}: failed to parse JSON ({exc})")

    all_dois = {d for vals in sources.values() for d in vals if d}
    if len(all_dois) > 1:
        errors.append(f"Mismatched Concept DOIs across metadata files: {sources}")
    concept_doi = next(iter(all_dois)) if len(all_dois) == 1 else None

    all_version_dois = {d for vals in version_sources.values() for d in vals if d}
    if len(all_version_dois) > 1:
        errors.append(f"Mismatched Version DOIs across metadata files: {version_sources}")
    version_doi = next(iter(all_version_dois)) if len(all_version_dois) == 1 else None

    if concept_doi and version_doi and concept_doi == version_doi:
        errors.append(f"Concept DOI and Version DOI must be distinct: {concept_doi!r}")

    if snap_obj is not None and concept_doi and version_doi:
        expected_lic = str(snap_obj.get("expected_license_id") or "cc-by-4.0").strip() or "cc-by-4.0"
        expected_ver = str((snap_obj.get("version_doi") or {}).get("version") or "v1.1.0").strip() or "v1.1.0"
        for blk_key in ("concept_doi", "version_doi"):
            blk = snap_obj.get(blk_key) or {}
            h_api = blk.get("handle_api") or {}
            z_api = blk.get("zenodo_api") or {}
            if h_api.get("http_status") != 200 or h_api.get("responseCode") != 1:
                errors.append(f"{snap_rel}: {blk_key}.handle_api must record http_status=200 and responseCode=1")
            if z_api.get("http_status") != 200:
                errors.append(f"{snap_rel}: {blk_key}.zenodo_api must record http_status=200")
            rec_errs = validate_zenodo_record_metadata(
                z_api.get("record"),
                expected_concept_doi=concept_doi,
                expected_version_doi=version_doi,
                expected_license_id=expected_lic,
                expected_version=expected_ver,
            )
            for re_err in rec_errs:
                errors.append(f"{snap_rel} ({blk_key}): {re_err}")

    return {
        "ok": len(errors) == 0 and concept_doi is not None and version_doi is not None,
        "concept_doi": concept_doi if len(errors) == 0 else None,
        "version_doi": version_doi if len(errors) == 0 else None,
        "sources": sources,
        "version_sources": version_sources,
        "errors": errors,
    }


def validate_zenodo_record_metadata(
    record: Any,
    *,
    expected_concept_doi: str,
    expected_version_doi: str | None = None,
    expected_title_substring: str = "AgentOps-10D",
    expected_repo_slug: str = "BlackBadHope/agentops-10d",
    expected_license_id: str | None = None,
    expected_version: str | None = None,
) -> list[str]:
    """Validate a Zenodo API record JSON payload fail-closed against expected DOIs, title, repo, license, and version."""
    errs: list[str] = []
    if not isinstance(record, dict) or not record:
        return ["Zenodo record payload is empty or not a JSON object"]
    conceptdoi = str(record.get("conceptdoi") or "").strip()
    version_doi = str(record.get("doi") or "").strip()
    if expected_version_doi is not None:
        if conceptdoi != expected_concept_doi:
            errs.append(
                f"Zenodo record conceptdoi mismatch: expected {expected_concept_doi!r}, got {conceptdoi!r}"
            )
        if version_doi != expected_version_doi:
            errs.append(
                f"Zenodo record version doi mismatch: expected {expected_version_doi!r}, got {version_doi!r}"
            )
    else:
        if conceptdoi != expected_concept_doi and version_doi != expected_concept_doi:
            errs.append(
                f"Zenodo record conceptdoi/doi mismatch: expected {expected_concept_doi!r}, "
                f"got conceptdoi={conceptdoi!r}, doi={version_doi!r}"
            )
    meta = record.get("metadata")
    if not isinstance(meta, dict):
        errs.append("Zenodo record missing `metadata` object")
        return errs
    title = str(meta.get("title") or "")
    if expected_title_substring.lower() not in title.lower():
        errs.append(f"Zenodo record title {title!r} does not contain {expected_title_substring!r}")
    rel_ids = meta.get("related_identifiers") or []
    rel_match = any(
        isinstance(item, dict) and expected_repo_slug.lower() in str(item.get("identifier") or "").lower()
        for item in rel_ids
    )
    if not rel_match:
        errs.append(f"Zenodo record related_identifiers do not reference {expected_repo_slug!r}")
    if expected_license_id is not None:
        lic_obj = meta.get("license")
        lic_id = str(lic_obj.get("id") if isinstance(lic_obj, dict) else lic_obj or "").strip()
        if lic_id.lower() != expected_license_id.strip().lower():
            errs.append(f"Zenodo record license mismatch: expected {expected_license_id!r}, got {lic_id!r}")
    if expected_version is not None:
        rec_ver = str(meta.get("version") or "").strip()
        if rec_ver != expected_version.strip():
            errs.append(f"Zenodo record version mismatch: expected {expected_version!r}, got {rec_ver!r}")
    return errs


def verify_doi_online(
    concept_doi: str,
    *,
    version_doi: str | None = None,
    expected_title_substring: str = "AgentOps-10D",
    expected_repo_slug: str = "BlackBadHope/agentops-10d",
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Live online check of Zenodo Concept DOI (and optional Version DOI) via doi.org Handle API and Zenodo Records API."""
    m = ZENODO_DOI_RE.fullmatch(concept_doi.strip())
    if not m:
        return {"ok": False, "concept_doi": concept_doi, "version_doi": version_doi, "errors": [f"Invalid Zenodo DOI: {concept_doi!r}"]}
    rec_id = m.group(1)
    headers = {"User-Agent": "agentops-10d-verifier/1.1", "Accept": "application/json"}
    errors: list[str] = []
    handle_status: int | None = None
    zenodo_status: int | None = None
    resolved_doi: str | None = None
    resolved_version: str | None = None
    final_url: str | None = None

    try:
        hreq = urllib.request.Request(f"https://doi.org/api/handles/{concept_doi}", headers=headers)
        with urllib.request.urlopen(hreq, timeout=timeout_s) as resp:
            handle_status = resp.status
            hdata = json.loads(resp.read().decode("utf-8", errors="replace"))
            if hdata.get("responseCode") != 1:
                errors.append(f"Concept DOI Handle API responseCode != 1: {hdata.get('responseCode')!r}")
    except Exception as exc:
        errors.append(f"Concept DOI Handle API lookup failed: {exc}")

    try:
        zreq = urllib.request.Request(f"https://zenodo.org/api/records/{rec_id}", headers=headers)
        with urllib.request.urlopen(zreq, timeout=timeout_s) as resp:
            zenodo_status = resp.status
            final_url = resp.geturl()
            zdata = json.loads(resp.read().decode("utf-8", errors="replace"))
            resolved_doi = str(zdata.get("doi") or "") or None
            resolved_version = str((zdata.get("metadata") or {}).get("version") or "") or None
            errors.extend(
                validate_zenodo_record_metadata(
                    zdata,
                    expected_concept_doi=concept_doi,
                    expected_version_doi=version_doi,
                    expected_title_substring=expected_title_substring,
                    expected_repo_slug=expected_repo_slug,
                )
            )
    except Exception as exc:
        errors.append(f"Concept Zenodo API lookup failed: {exc}")

    version_handle_status: int | None = None
    version_zenodo_status: int | None = None
    version_final_url: str | None = None
    if version_doi is not None:
        vm = ZENODO_DOI_RE.fullmatch(version_doi.strip())
        if not vm:
            errors.append(f"Invalid Zenodo Version DOI: {version_doi!r}")
        else:
            v_rec_id = vm.group(1)
            try:
                vhreq = urllib.request.Request(f"https://doi.org/api/handles/{version_doi}", headers=headers)
                with urllib.request.urlopen(vhreq, timeout=timeout_s) as resp:
                    version_handle_status = resp.status
                    vhdata = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if vhdata.get("responseCode") != 1:
                        errors.append(f"Version DOI Handle API responseCode != 1: {vhdata.get('responseCode')!r}")
            except Exception as exc:
                errors.append(f"Version DOI Handle API lookup failed: {exc}")

            try:
                vzreq = urllib.request.Request(f"https://zenodo.org/api/records/{v_rec_id}", headers=headers)
                with urllib.request.urlopen(vzreq, timeout=timeout_s) as resp:
                    version_zenodo_status = resp.status
                    version_final_url = resp.geturl()
                    vzdata = json.loads(resp.read().decode("utf-8", errors="replace"))
                    errors.extend(
                        validate_zenodo_record_metadata(
                            vzdata,
                            expected_concept_doi=concept_doi,
                            expected_version_doi=version_doi,
                            expected_title_substring=expected_title_substring,
                            expected_repo_slug=expected_repo_slug,
                        )
                    )
            except Exception as exc:
                errors.append(f"Version Zenodo API lookup failed: {exc}")

    return {
        "ok": len(errors) == 0,
        "concept_doi": concept_doi,
        "version_doi": version_doi,
        "resolved_version_doi": resolved_doi,
        "resolved_version": resolved_version,
        "final_url": final_url,
        "handle_status": handle_status,
        "zenodo_status": zenodo_status,
        "version_handle_status": version_handle_status,
        "version_zenodo_status": version_zenodo_status,
        "version_final_url": version_final_url,
        "errors": errors,
    }


def verify_dataset(
    dataset_root: pathlib.Path,
    *,
    ner_url: str = "http://127.0.0.1:18921",
    require_ner: bool = True,
    check_manifest: bool = True,
    check_docs: bool = True,
    check_repo_files: bool = True,
    denylist_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run all verification gates on dataset_root and return structured audit report."""
    dataset_root = dataset_root.resolve()
    data_dir = dataset_root / "data"
    schemas_dir = dataset_root / "schemas"
    private_config = load_private_denylist(denylist_path)

    report: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "schema_errors": [],
        "parity_errors": [],
        "deterministic_leaks": [],
        "repo_files_scanned": 0,
        "ner_scan": None,
        "manifest_errors": [],
        "split_row_counts": {},
        "constant_columns_audit": {},
        "doi_metadata": None,
        "leaks_total": 0,
        "verdict": "FAIL",
    }

    all_exported_strings: set[str] = set()
    doc_exported_strings: set[str] = set()
    schema_vocab: set[str] = set()
    dirty_splits: set[str] = set()
    split_records: dict[str, list[dict[str, Any]]] = {}

    # 1. Validate all 6 splits against their JSON schemas + collect strings + deterministic leak scan
    for data_name, schema_name in SPLIT_PAIRS:
        schema_vocab.add(data_name)
        schema_vocab.add(schema_name)
        dp = data_dir / data_name
        sp = schemas_dir / schema_name
        if not dp.exists():
            report["schema_errors"].append(f"Missing data split: {data_name}")
            continue
        if not sp.exists():
            report["schema_errors"].append(f"Missing schema: {schema_name}")
            continue

        schema = json.loads(sp.read_text(encoding="utf-8"))
        for prop_name, prop_def in (schema.get("properties") or {}).items():
            schema_vocab.add(str(prop_name))
            if isinstance(prop_def, dict):
                for ev in prop_def.get("enum") or []:
                    if isinstance(ev, str):
                        schema_vocab.add(ev)
        # Scan schema text deterministically AND include human-readable title/description in live NER
        for jpath, sval in walk_json_strings(schema, schema_name):
            if jpath.endswith((".title", ".description")):
                doc_exported_strings.add(sval)
            for lk in scan_text_deterministic(sval, allow_cyrillic=False, private_config=private_config):
                report["deterministic_leaks"].append({"file": schema_name, "path": jpath, **lk})

        rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        with dp.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    dirty_splits.add(data_name)
                    if len(report["schema_errors"]) < 50:
                        report["schema_errors"].append(f"{data_name}:{lineno}: invalid JSON ({exc})")
                    continue
                if not isinstance(rec, dict):
                    dirty_splits.add(data_name)
                    if len(report["schema_errors"]) < 50:
                        report["schema_errors"].append(f"{data_name}:{lineno}: row is not a JSON object")
                    continue
                rows.append(rec)
                rid = str(rec.get("record_id") or "")
                if rid in seen_ids:
                    report["parity_errors"].append(f"{data_name}:{lineno}: duplicate record_id {rid!r}")
                seen_ids.add(rid)

                serrs = validate_record_against_schema(rec, schema)
                if serrs:
                    dirty_splits.add(data_name)
                    if len(report["schema_errors"]) < 50:
                        for e in serrs[:5]:
                            report["schema_errors"].append(f"{data_name}:{lineno}: {e}")

                for jpath, sval in walk_json_strings(rec, f"{data_name}:{lineno}"):
                    if not jpath.endswith("@key"):
                        all_exported_strings.add(sval)
                    for lk in scan_text_deterministic(sval, allow_cyrillic=False, private_config=private_config):
                        if len(report["deterministic_leaks"]) < 100:
                            report["deterministic_leaks"].append({"file": data_name, "line": lineno, "path": jpath, **lk})

        report["split_row_counts"][data_name] = len(rows)
        report["constant_columns_audit"][data_name] = detect_constant_columns_in_rows(rows)
        split_records[data_name] = rows
        if len(rows) == 0:
            report["parity_errors"].append(f"{data_name}: split has 0 rows")

    # Scan companion quota JSON if present
    quota_path = data_dir / "01b_quota_boundary_observations.json"
    if quota_path.exists():
        try:
            qobj = json.loads(quota_path.read_text(encoding="utf-8"))
            for jpath, sval in walk_json_strings(qobj, quota_path.name):
                if not jpath.endswith("@key"):
                    all_exported_strings.add(sval)
                for lk in scan_text_deterministic(sval, allow_cyrillic=False, private_config=private_config):
                    report["deterministic_leaks"].append({"file": quota_path.name, "path": jpath, **lk})
        except Exception as exc:
            report["schema_errors"].append(f"01b_quota_boundary_observations.json: invalid JSON ({exc})")
    else:
        report["parity_errors"].append("Missing companion table: data/01b_quota_boundary_observations.json")

    # 2. Mathematical & Domain Parity Invariants (guarded against malformed rows so doc/manifest/NER gates always run)
    def _split_schema_clean(split_file: str) -> bool:
        return split_file not in dirty_splits

    # Split 01
    s01 = split_records.get("01_kahn_swarm_dispatch_traces.jsonl", [])
    if s01 and _split_schema_clean("01_kahn_swarm_dispatch_traces.jsonl"):
        for r in s01:
            utc_v = r.get("utc")
            if not isinstance(utc_v, str) or not (WINDOW_START_UTC <= utc_v <= WINDOW_END_UTC):
                report["parity_errors"].append(f"s01 out of window: {r.get('record_id')} utc={utc_v}")
                break
            if r.get("day_utc") != utc_v[:10]:
                report["parity_errors"].append(f"s01 day_utc mismatch: {r.get('record_id')}")
                break
            if r.get("run_ok_workers", 0) > r.get("run_total_workers", 0):
                report["parity_errors"].append(f"s01 run_ok_workers > run_total_workers: {r.get('record_id')}")
                break
            ng_s = r.get("non_gen_wait_s")
            res_s = r.get("residual_wait_s")
            if ng_s is not None and res_s is not None and res_s > ng_s + 1e-3:
                report["parity_errors"].append(f"s01 residual_wait_s > non_gen_wait_s: {r.get('record_id')}")
                break

    # Split 02
    s02 = split_records.get("02_rsi_convergence_trajectories.jsonl", [])
    if s02 and _split_schema_clean("02_rsi_convergence_trajectories.jsonl"):
        cum_p0 = sum(int(r.get("open_p0", 0)) for r in s02)
        peaks_by_run: dict[str, int] = {}
        for r in s02:
            if r["run_peak_p0"] < r["open_p0"] or r["run_peak_p1"] < r["open_p1"] or r["run_peak_p2"] < r["open_p2"]:
                report["parity_errors"].append(f"s02 peak < open: {r.get('record_id')}")
                break
            if r["defect_fingerprint_count"] != len(r["defect_fingerprint_hashes"]):
                report["parity_errors"].append(f"s02 defect_fingerprint_count mismatch: {r.get('record_id')}")
                break
            if r["is_final_observed_wave"] and r.get("censoring_kind") is None:
                report["parity_errors"].append(f"s02 final wave missing censoring_kind: {r.get('record_id')}")
                break
            if (not r["is_final_observed_wave"]) and r.get("censoring_kind") is not None:
                report["parity_errors"].append(f"s02 non-final wave has censoring_kind: {r.get('record_id')}")
                break
            peaks_by_run[r["run_hash"]] = max(peaks_by_run.get(r["run_hash"], 0), r["run_peak_p0"])
        if sum(peaks_by_run.values()) > cum_p0:
            report["parity_errors"].append("s02 sum(unique run peak P0) exceeds cumulative wave P0")

    # Split 03
    s03 = split_records.get("03_airlock_llm_arenas.jsonl", [])
    if s03 and _split_schema_clean("03_airlock_llm_arenas.jsonl"):
        seen_fams_lower: dict[str, str] = {}
        for r in s03:
            if r.get("airlock_zero_leak_verified") and r.get("airlock_leak_violations") != 0:
                report["parity_errors"].append(f"s03 certified row has leak_violations != 0: {r.get('record_id')}")
                break
            fam = str(r.get("model_family") or "")
            fl = fam.lower()
            if fl in seen_fams_lower and seen_fams_lower[fl] != fam:
                report["parity_errors"].append(f"s03 case-duplicate model_family: {seen_fams_lower[fl]!r} vs {fam!r}")
                break
            seen_fams_lower[fl] = fam

    # Split 04
    s04 = split_records.get("04_mcp_ablation_and_kpn_protocols.jsonl", [])
    if s04 and _split_schema_clean("04_mcp_ablation_and_kpn_protocols.jsonl"):
        exps = Counter(r.get("experiment") for r in s04)
        for req_exp in ("mcp_ablation_2x2", "kpn_protocol_a_live", "kpn_protocol_b_live", "dual_ks_50w_loadtest", "integrity_x1000_api"):
            if exps[req_exp] == 0:
                report["parity_errors"].append(f"s04 missing experiment rows: {req_exp}")

    # Split 05
    s05 = split_records.get("05_zero_vram_guardrail_telemetry.jsonl", [])
    if s05 and _split_schema_clean("05_zero_vram_guardrail_telemetry.jsonl"):
        svcs = Counter(r.get("guardrail_service") for r in s05)
        for req_svc in ("safety_alert_triage_onnx", "swarm_supervisor_audit", "admission_tier2_shadow", "pantheon_bayesian_feedback"):
            if svcs[req_svc] == 0:
                report["parity_errors"].append(f"s05 missing guardrail_service rows: {req_svc}")
        for r in s05:
            if not (WINDOW_START_UTC <= r["utc"] <= WINDOW_END_UTC):
                report["parity_errors"].append(f"s05 out of 10d window: {r.get('record_id')} utc={r['utc']}")
                break
            if r["guardrail_service"] == "safety_alert_triage_onnx":
                pred_p = r["predicted_priority"]
                rule_p = r["rule_priority"]
                expected_agree = None if (pred_p == "UNKNOWN" or rule_p == "UNKNOWN") else (pred_p == rule_p)
                if r["rule_agreement"] is not expected_agree:
                    report["parity_errors"].append(f"s05 rule_agreement mismatch: {r.get('record_id')}")
                    break

    # Check Split 05 temporal coarsening invariant for safety_alert_triage_onnx
    if s05 and _split_schema_clean("05_zero_vram_guardrail_telemetry.jsonl"):
        for r in s05:
            if r["guardrail_service"] == "safety_alert_triage_onnx":
                if r.get("timestamp_resolution") != "hour_bucket_anonymized" or not r["utc"].endswith(":00:00Z"):
                    report["parity_errors"].append(f"s05 safety triage timestamp not hour-coarsened: {r.get('record_id')}")
                    break

    # Split 06
    s06 = split_records.get("06_colab_ml_factory_and_daily_ops.jsonl", [])
    if s06 and _split_schema_clean("06_colab_ml_factory_and_daily_ops.jsonl"):
        kinds = Counter(r.get("record_kind") for r in s06)
        if kinds["colab_gpu_job"] == 0 or kinds["daily_ops_rollup"] == 0:
            report["parity_errors"].append(f"s06 missing record_kind: {dict(kinds)}")

    # 3. Scan docs deterministically AND include ALL English public doc lines (including code spans/blocks)
    # in live NER scan, masking ONLY exact closed-vocab schema/filename tokens inside backticks.
    if check_docs:
        safe_code_tokens = (
            schema_vocab
            | PUBLIC_AI_VENDOR_EXACT_ALLOWLIST
            | {f"data/{dn}" for dn, _ in SPLIT_PAIRS}
            | {f"schemas/{sn}" for _, sn in SPLIT_PAIRS}
            | {
                "data/*.jsonl",
                "data/*.json",
                "schemas/*.schema.json",
                "scripts/*.py",
                "tests/*.py",
                "scripts/anonymizer.py",
                "scripts/build_dataset.py",
                "scripts/verify_dataset.py",
                "scripts/quickstart_analysis.py",
                "tests/test_dataset_suite.py",
                "DATASET_MANIFEST.json",
                "README.md",
                "LICENSE",
                "LICENSE-DATA",
                "LICENSE-CODE",
                "CITATION.cff",
                "pyproject.toml",
                "data/01b_quota_boundary_observations.json",
                "01b_quota_boundary_observations.json",
                "verdict_or_mode=\"shadow_v3\"",
                "timestamp_resolution=\"hour_bucket_anonymized\"",
                "onnx_prio=null",
                "onnx_action",
                "open_p0/p1/p2",
                "run_peak_p0/p1/p2",
                "is_right_censored: true",
                "prio_imputed_from_action: true",
                "extra_usage=false",
                "SATURATED_PASS / total_runs",
                "dfp_*",
                "msg_*",
                "job_*",
                "rt_*",
                "20x",
                "192",
                "402",
                "kahn_swarm_dispatch_traces",
                "rsi_convergence_trajectories",
                "airlock_llm_arenas",
                "mcp_ablation_and_kpn_protocols",
                "zero_vram_guardrail_telemetry",
                "colab_ml_factory_and_daily_ops",
                "BlackHope/agentops-10d",
                "BlackBadHope/agentops-10d",
                "BlackHope",
                "BlackBadHope",
                "pytest>=8.0",
                "10.5281/zenodo.25316448",
                "https://doi.org/10.5281/zenodo.25316448",
                "10.5281/zenodo.25318036",
                "https://doi.org/10.5281/zenodo.25318036",
                "non_gen_wait_s = elapsed_s - gen_s",
                "non_gen_wait_frac = (elapsed_s - gen_s) / elapsed_s",
                "residual_wait_s = max(0, elapsed_s - gen_s - pacer_wait_s)",
                "airlock_leak_violations == 0",
                "len(flags)",
                "PANTHEON",
                "local_ner",
                "@pytest.mark.local_ner",
                "AGENTOPS_AIRLOCK_NER_URL",
                "pytest",
                "pytest -m \"not local_ner\"",
                "pacer_wait_s > 0",
                "SUBSCRIPTION_TIER_PRO_PLUS",
                "pacer_throttled=False",
                "is_test_record=False",
                "captcha_paused=False",
                "singleflight_wait_s=0.0",
                "role=\"arbiter\"",
                "account_pacer",
                "tests/fixtures/synthetic_raw",
                "gitleaks",
                "gitleaks git --redact",
                "gitleaks dir --redact",
                "fetch-depth: 0",
            }
        )

        def _mask_safe_backtick(m: re.Match[str]) -> str:
            inner = m.group(1)
            if inner in safe_code_tokens:
                return "CODE_TOKEN"
            return inner

        for doc_name in ("README.md", "LICENSE", "LICENSE-DATA", "LICENSE-CODE", "CITATION.cff", "pyproject.toml"):
            doc_p = dataset_root / doc_name
            if doc_p.exists():
                txt = doc_p.read_text(encoding="utf-8", errors="replace")
                for lk in scan_text_deterministic(
                    txt,
                    allow_cyrillic=False,
                    allow_loopback_url=True,
                    private_config=private_config,
                ):
                    report["deterministic_leaks"].append({"file": doc_name, "path": "doc", **lk})
                if doc_name in ("README.md", "LICENSE"):
                    masked = re.sub(r"`([^`\n]+)`", _mask_safe_backtick, txt)
                    for line_str in masked.splitlines():
                        stripped = line_str.strip()
                        if not stripped or stripped.startswith(
                            ("```", "---", "path:", "config_name:", "data_files:", "- config_name:", "- split:")
                        ):
                            continue
                        if stripped.startswith(("python scripts/", "@dataset{", "}", "from datasets import", "ds = load_dataset", "doi          =")):
                            continue
                        doc_exported_strings.add(stripped)
        playbook = dataset_root / "PUBLICATION_PLAYBOOK_RU.md"
        if playbook.exists():
            txt = playbook.read_text(encoding="utf-8", errors="replace")
            for lk in scan_text_deterministic(
                txt,
                allow_cyrillic=True,
                allow_loopback_url=True,
                private_config=private_config,
            ):
                report["deterministic_leaks"].append({"file": "PUBLICATION_PLAYBOOK_RU.md", "path": "markdown", **lk})
        if all((dataset_root / fn).is_file() for fn in ("CITATION.cff", "pyproject.toml", "README.md")):
            doi_res = verify_doi_metadata(dataset_root)
            report["doi_metadata"] = doi_res
            for derr in doi_res["errors"]:
                report["parity_errors"].append(f"DOI metadata: {derr}")

    # 3B. Full-repo deterministic OPSEC/PII scan across EVERY text file in scripts/, tests/, .github/**, and root
    if check_repo_files:
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
        already_scanned = {
            *(f"data/{dn}" for dn, _ in SPLIT_PAIRS),
            "data/01b_quota_boundary_observations.json",
            *(f"schemas/{sn}" for _, sn in SPLIT_PAIRS),
            "DATASET_MANIFEST.json",
            "README.md",
            "LICENSE",
            "LICENSE-DATA",
            "LICENSE-CODE",
            "CITATION.cff",
            "pyproject.toml",
            "PUBLICATION_PLAYBOOK_RU.md",
        }
        for fp in sorted(dataset_root.rglob("*")):
            if not fp.is_file():
                continue
            if any(part in skip_dirs or part.endswith(".egg-info") for part in fp.relative_to(dataset_root).parts):
                continue
            if fp.suffix.lower() in {".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gz", ".tar", ".zip", ".onnx", ".db"}:
                continue
            rel = str(fp.relative_to(dataset_root)).replace("\\", "/")
            report["repo_files_scanned"] += 1
            if rel in already_scanned:
                continue
            txt = fp.read_text(encoding="utf-8", errors="replace")
            is_ci = rel.startswith(".github/")
            for lineno, line_txt in enumerate(txt.splitlines(), 1):
                for lk in scan_text_deterministic(
                    line_txt,
                    allow_cyrillic=False,
                    allow_loopback_url=True,
                    allow_ci_action_ref=is_ci,
                    private_config=private_config,
                ):
                    if len(report["deterministic_leaks"]) < 100:
                        report["deterministic_leaks"].append({"file": rel, "line": lineno, "path": "repo_text", **lk})

    # 4. Manifest verification (with path-traversal containment + completeness enforcement)
    if check_manifest:
        mpath = dataset_root / "DATASET_MANIFEST.json"
        if not mpath.exists():
            report["manifest_errors"].append("Missing DATASET_MANIFEST.json")
        else:
            try:
                mobj = json.loads(mpath.read_text(encoding="utf-8"))
                files_map = mobj.get("files") or {}
                if isinstance(files_map, dict):
                    for rel_k in files_map:
                        schema_vocab.add(str(rel_k))
                for jpath, sval in walk_json_strings(mobj, "DATASET_MANIFEST.json"):
                    if not jpath.endswith("@key"):
                        all_exported_strings.add(sval)
                    for lk in scan_text_deterministic(sval, allow_cyrillic=False, private_config=private_config):
                        report["deterministic_leaks"].append({"file": "DATASET_MANIFEST.json", "path": jpath, **lk})
                if not isinstance(files_map, dict) or not files_map:
                    report["manifest_errors"].append("DATASET_MANIFEST.json has empty or invalid 'files' map")
                else:
                    # Enforce completeness: all required splits, companion quota table, and schemas MUST be listed
                    required_manifest_keys = (
                        [f"data/{dn}" for dn, _ in SPLIT_PAIRS]
                        + ["data/01b_quota_boundary_observations.json"]
                        + [f"schemas/{sn}" for _, sn in SPLIT_PAIRS]
                    )
                    if check_docs and (dataset_root / "README.md").exists():
                        required_manifest_keys.append("README.md")
                    for req_k in required_manifest_keys:
                        if req_k not in files_map:
                            report["manifest_errors"].append(f"Manifest missing required file entry: {req_k}")

                    # Verify manifest split_row_counts & total_rows_across_6_splits match disk exactly
                    m_counts = mobj.get("split_row_counts")
                    if not isinstance(m_counts, dict) or m_counts != report["split_row_counts"]:
                        report["manifest_errors"].append(
                            f"Manifest split_row_counts mismatch: manifest={m_counts} actual={report['split_row_counts']}"
                        )
                    if mobj.get("total_rows_across_6_splits") != sum(report["split_row_counts"].values()):
                        report["manifest_errors"].append(
                            f"Manifest total_rows_across_6_splits mismatch: manifest={mobj.get('total_rows_across_6_splits')} actual={sum(report['split_row_counts'].values())}"
                        )

                    for rel, meta in files_map.items():
                        rel_str = str(rel)
                        rel_path = pathlib.Path(rel_str)
                        if rel_path.is_absolute() or ".." in rel_path.parts or rel_str.startswith(("/", "\\")):
                            report["manifest_errors"].append(f"Manifest path traversal rejected: {rel_str!r}")
                            continue
                        fp = (dataset_root / rel_path).resolve()
                        if not fp.is_relative_to(dataset_root):
                            report["manifest_errors"].append(f"Manifest path escapes dataset_root: {rel_str!r}")
                            continue
                        if not fp.is_file():
                            report["manifest_errors"].append(f"Manifest file missing on disk: {rel_str}")
                            continue
                        actual_sha = sha256_file(fp)
                        if actual_sha != meta.get("sha256"):
                            report["manifest_errors"].append(f"SHA-256 mismatch for {rel_str}: expected {meta.get('sha256')} got {actual_sha}")
                        if rel_str.startswith("data/") and rel_str.endswith(".jsonl"):
                            expected_rows = meta.get("rows")
                            actual_rows = report["split_row_counts"].get(pathlib.Path(rel_str).name)
                            if expected_rows != actual_rows:
                                report["manifest_errors"].append(f"Row count mismatch for {rel_str}: manifest={expected_rows} actual={actual_rows}")
            except Exception as exc:
                report["manifest_errors"].append(f"Manifest parse error: {exc}")

    # 5. Live Airlock NER v5 verification (:18921/scan)
    if require_ner:
        try:
            health = check_airlock_ner_health(ner_url)
            if not (health.get("ok") and health.get("ready")):
                report["parity_errors"].append(f"Airlock NER not ready at {ner_url}: {health}")
            else:
                data_ner = scan_strings_airlock_ner(
                    sorted(all_exported_strings),
                    base_url=ner_url,
                    schema_vocab=frozenset(schema_vocab),
                    prose_span_allowlist=frozenset(),
                )
                doc_only = sorted(doc_exported_strings - all_exported_strings)
                if doc_only:
                    doc_ner = scan_strings_airlock_ner(
                        doc_only,
                        base_url=ner_url,
                        schema_vocab=frozenset(schema_vocab),
                        prose_span_allowlist=PUBLIC_PROSE_SPAN_ALLOWLIST,
                    )
                    combined_findings = list(data_ner["findings"]) + list(doc_ner["findings"])
                    ner_res = {
                        "base_url": ner_url,
                        "unique_candidates_total": data_ner["unique_candidates_total"] + doc_ner["unique_candidates_total"],
                        "strings_scanned_non_trivial": data_ner["strings_scanned_non_trivial"] + doc_ner["strings_scanned_non_trivial"],
                        "batches_scanned": data_ner["batches_scanned"] + doc_ner["batches_scanned"],
                        "findings_count": data_ner["findings_count"] + doc_ner["findings_count"],
                        "findings": combined_findings[:50],
                    }
                else:
                    ner_res = data_ner
                ner_res["model_version"] = health.get("model_version")
                report["ner_scan"] = ner_res
        except Exception as exc:
            report["parity_errors"].append(f"Airlock NER unreachable at {ner_url} (fail-closed): {exc}")
    else:
        report["ner_scan"] = {"skipped": True, "reason": "require_ner=False (offline test mode)"}

    ner_leaks = int((report.get("ner_scan") or {}).get("findings_count") or 0)
    det_leaks = len(report["deterministic_leaks"])
    report["leaks_total"] = det_leaks + ner_leaks

    all_clean = (
        len(report["schema_errors"]) == 0
        and len(report["parity_errors"]) == 0
        and len(report["manifest_errors"]) == 0
        and report["leaks_total"] == 0
    )
    report["verdict"] = "PASS" if all_clean else "FAIL"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify AgentOps-10D public scientific dataset (fail-closed).")
    parser.add_argument(
        "--dataset-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Root directory of the AgentOps-10D dataset package.",
    )
    parser.add_argument(
        "--ner-url",
        default=os.environ.get("AGENTOPS_AIRLOCK_NER_URL", "http://127.0.0.1:18921"),
        help="Airlock NER v5 base URL (or set AGENTOPS_AIRLOCK_NER_URL).",
    )
    parser.add_argument(
        "--denylist",
        type=pathlib.Path,
        default=None,
        help="Optional local-only private denylist JSON (or set AGENTOPS_PRIVATE_DENYLIST_PATH).",
    )
    parser.add_argument(
        "--skip-ner-offline-only",
        action="store_true",
        help="Skip live Airlock NER call (ONLY for offline synthetic negative unit tests).",
    )
    parser.add_argument("--skip-manifest", action="store_true", help="Skip DATASET_MANIFEST.json check.")
    parser.add_argument("--skip-repo-files", action="store_true", help="Skip full-repo code/test/CI deterministic OPSEC scan.")
    parser.add_argument("--check-doi-online", action="store_true", help="Also verify the Concept DOI live via doi.org and Zenodo API.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args(argv)

    rep = verify_dataset(
        args.dataset_root,
        ner_url=args.ner_url,
        require_ner=not args.skip_ner_offline_only,
        check_manifest=not args.skip_manifest,
        check_repo_files=not args.skip_repo_files,
        denylist_path=args.denylist,
    )
    if args.check_doi_online:
        doi_meta = rep.get("doi_metadata") or {}
        concept_doi = doi_meta.get("concept_doi") or ""
        version_doi = doi_meta.get("version_doi") or None
        online_res = verify_doi_online(concept_doi, version_doi=version_doi)
        rep["doi_online"] = online_res
        if not online_res.get("ok"):
            rep["parity_errors"].extend(f"DOI online: {e}" for e in online_res.get("errors") or [])
            rep["verdict"] = "FAIL"
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(
            f"VERDICT={rep['verdict']} LEAKS={rep['leaks_total']} "
            f"(det={len(rep['deterministic_leaks'])}, ner={(rep.get('ner_scan') or {}).get('findings_count', 'skipped')}) "
            f"schema_errs={len(rep['schema_errors'])} parity_errs={len(rep['parity_errors'])} "
            f"manifest_errs={len(rep['manifest_errors'])}"
        )
        for k, v in sorted(rep["split_row_counts"].items()):
            print(f"  {k}: {v} rows")
        if rep["verdict"] != "PASS":
            for sec in ("schema_errors", "parity_errors", "manifest_errors", "deterministic_leaks"):
                if rep[sec]:
                    print(f"  [{sec}] {rep[sec][:5]}")
            if (rep.get("ner_scan") or {}).get("findings"):
                print(f"  [ner_findings] {rep['ner_scan']['findings'][:5]}")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
