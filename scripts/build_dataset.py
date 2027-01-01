"""Deterministic, reproducible extractor & anonymizer for the AgentOps-10D public dataset.

Extracts 6 anonymized, schema-validated JSONL splits covering the frozen 10-day window
[2026-12-07T00:00:00Z, 2026-12-17T02:10:00Z] plus empirical quota boundary observations
and SHA-256 DATASET_MANIFEST.json.

Strict P0-3 safety: reads ONLY non-sensitive telemetry, benchmark, and ledger artifacts.
Never touches credential/secret directories or private chat summary databases.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import pathlib
import re
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from typing import Any

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from anonymizer import (
    Pseudonymizer,
    generalize_safety_action,
    load_private_denylist,
    normalize_model_family,
    sanitize_model_name,
    sanitize_taxonomy_id,
)

WINDOW_START_UTC = "2026-12-07T00:00:00Z"
WINDOW_END_UTC = "2026-12-17T02:10:00Z"
WINDOW_START_TS = datetime.datetime(2026, 12, 7, 0, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
WINDOW_END_TS = datetime.datetime(2026, 12, 17, 2, 10, 0, tzinfo=datetime.timezone.utc).timestamp()
WINDOW_RIGHT_CENSOR_CUTOFF_UTC = "2026-12-16T02:10:00Z"
DEC14_REGIME_CUTOFF = "2026-12-14T00:00:00Z"

DATASET_VERSION = "1.2.0"

# Non-sensitive artifact directory prefixes to skip without ever opening
_EXCLUDED_ARTIFACT_PREFIXES: tuple[str, ...] = ("gemini-",)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: pathlib.Path, *, required: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required raw telemetry source file not found (fail-closed): {path}")
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n")


_STRICT_ISO_UTC_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d{1,9})?(Z|[+-]\d{2}:\d{2})?$"
)
_STRICT_CANONICAL_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _norm_utc(raw: Any, fallback_ts: float | None = None) -> str:
    s = str(raw or "").strip()
    m = _STRICT_ISO_UTC_RE.fullmatch(s)
    if m:
        base, tz = m.group(1), m.group(2)
        try:
            iso_s = base + ("+00:00" if (not tz or tz == "Z") else tz)
            dt = datetime.datetime.fromisoformat(iso_s).astimezone(datetime.timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    if fallback_ts is not None:
        return datetime.datetime.fromtimestamp(fallback_ts, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ""


def _in_window(utc_str: str) -> bool:
    return bool(_STRICT_CANONICAL_UTC_RE.fullmatch(utc_str)) and (WINDOW_START_UTC <= utc_str <= WINDOW_END_UTC)


def _classify_backend(raw_backend: str) -> tuple[str, str]:
    b = (raw_backend or "").strip().lower()
    if not b or b == "unknown":
        return "web_playwright_legacy", "legacy_web"
    if "medor" in b:
        return "medor_bus", "medor_scheduled" if "sched" in b else "medor_bus"
    if "web" in b or "playwright" in b or "browser" in b:
        return "web_playwright_legacy", "web_browser"
    if "api" in b:
        return "api_direct", "api_direct"
    if "notebook" in b:
        return "notebook_offload", "notebook_offload"
    return "other", "other"


def _classify_host_pool(
    raw_host: str,
    backend_group: str,
    private_config: dict[str, Any] | None = None,
) -> str:
    h = (raw_host or "").strip().lower()
    cfg = private_config or {}
    hp = cfg.get("host_pool_tokens") or {}
    pool_a_toks = tuple(hp.get("web_slot_pool_a") or ("127.0.0.1", "localhost"))
    pool_b_toks = tuple(hp.get("web_slot_pool_b") or ("secondary", "peer"))
    if backend_group == "medor_bus" or "medor" in h:
        return "medor_slot_pool"
    if backend_group == "api_direct" or "api" in h:
        return "api_cloud"
    if any(tok in h for tok in pool_a_toks):
        return "web_slot_pool_a"
    if any(tok in h for tok in pool_b_toks):
        return "web_slot_pool_b"
    if backend_group == "web_playwright_legacy":
        return "web_slot_pool_a"
    return "other_pool"


def _classify_model_family(raw_model: str) -> str:
    m = (raw_model or "").strip().lower()
    if not m or m == "unknown":
        return "unspecified_default"
    if "neon" in m:
        return "gemini-4-neon"
    if "argon" in m:
        return "gemini-4-argon"
    if "hydrogen" in m:
        return "gemini-4-hydrogen"
    if "gemini" in m:
        return "gemini-other"
    if "claude" in m or "sonnet" in m or "opus" in m or "haiku" in m:
        return "anthropic-claude"
    if "gpt" in m:
        return "openai-gpt"
    if "qwen" in m:
        return "alibaba-qwen"
    if "glm" in m:
        return "zhipu-glm"
    if "kimi" in m:
        return "moonshot-kimi"
    if "grok" in m:
        return "xai-grok"
    if "deepseek" in m:
        return "deepseek"
    if "minimax" in m:
        return "minimax"
    if "mimo" in m:
        return "xiaomi-mimo"
    return "other_family"


_ALLOWED_ACCELERATORS: tuple[str, ...] = ("A100", "H100", "L4", "T4", "V100", "P100", "TPU", "GPU", "CPU", "NONE")


def _normalize_accelerator_token(raw_val: Any) -> str:
    u = str(raw_val or "").strip().upper()
    if u in _ALLOWED_ACCELERATORS:
        return u
    for tok in _ALLOWED_ACCELERATORS:
        if re.search(rf"(?<![A-Z0-9_]){tok}(?![A-Z0-9_])", u):
            return tok
    return "UNKNOWN"


def _parse_accelerator(spec_val: Any) -> str:
    if isinstance(spec_val, dict):
        acc = spec_val.get("accelerator") or spec_val.get("variant")
        if acc:
            return _normalize_accelerator_token(acc)
    s = str(spec_val or "")
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, dict):
            acc = parsed.get("accelerator") or parsed.get("variant")
            if acc:
                return _normalize_accelerator_token(acc)
    except Exception:
        pass
    m = re.search(r"['\"]accelerator['\"]\s*:\s*['\"]([^'\"]+)['\"]", s)
    if m:
        return _normalize_accelerator_token(m.group(1))
    return _normalize_accelerator_token(s)


def _generalize_lane(raw_lane: str) -> str:
    s = (raw_lane or "").strip().lower()
    if not s:
        return "unspecified_lane"
    if "voice" in s or "whisper" in s or "audio" in s:
        return "speech_audio_lane"
    if "airlock" in s or "ner" in s or "pii" in s or "ocr" in s:
        return "privacy_ner_lane"
    if "safety" in s or "job24" in s:
        return "safety_triage_lane"
    if "supervisor" in s or "job25" in s or "router" in s:
        return "routing_supervisor_lane"
    if "decision" in s or "job23" in s or "admission" in s:
        return "admission_gate_lane"
    if "ablation" in s or "mcp" in s:
        return "mcp_ablation_lane"
    if "a100" in s:
        return "high_mem_a100_lane"
    if "l4" in s:
        return "mid_tier_l4_lane"
    if "tpu" in s:
        return "tpu_lane"
    return "general_ml_lane"


def _resolve_session_root(
    home_dir: pathlib.Path,
    private_config: dict[str, Any] | None = None,
    session_root: pathlib.Path | None = None,
) -> pathlib.Path:
    if session_root is not None:
        return session_root
    rel = ((private_config or {}).get("source_paths") or {}).get("session_brain_rel")
    if rel:
        return home_dir / pathlib.Path(rel)
    return home_dir / ".agent_runtime" / "sessions"


def _discover_safe_manifests(
    repo_root: pathlib.Path,
    home_dir: pathlib.Path,
    private_config: dict[str, Any] | None = None,
    session_root: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    safe_roots = [
        repo_root / "scratch",
        repo_root / "operator-tools" / "rsi-convergence-gate" / "state" / "runs",
    ]
    for base in safe_roots:
        if base.exists():
            for p in base.rglob("*.manifest.json"):
                if p.is_file():
                    found.append(p)
    art_root = repo_root / "artifacts"
    if art_root.exists():
        for sub in sorted(art_root.iterdir()):
            if not sub.is_dir():
                continue
            if any(sub.name.lower().startswith(pref) for pref in _EXCLUDED_ARTIFACT_PREFIXES):
                continue
            for p in sub.rglob("*.manifest.json"):
                if p.is_file():
                    found.append(p)
    brain_root = _resolve_session_root(home_dir, private_config=private_config, session_root=session_root)
    if brain_root.exists():
        for bdir in sorted(brain_root.iterdir()):
            sc = bdir / "scratch"
            if sc.is_dir():
                for p in sc.rglob("*.manifest.json"):
                    if p.is_file():
                        found.append(p)
    return sorted(found, key=lambda x: str(x).lower())


def build_split_01_dispatch(
    repo_root: pathlib.Path,
    home_dir: pathlib.Path,
    pseudo: Pseudonymizer,
    *,
    private_config: dict[str, Any] | None = None,
    session_root: pathlib.Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Build Split 01 (Kahn Swarm multi-agent dispatch traces) and return daily counts."""
    mfiles = _discover_safe_manifests(repo_root, home_dir, private_config=private_config, session_root=session_root)
    seen_runs: set[str] = set()
    records: list[dict[str, Any]] = []
    daily_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"runs": 0, "workers_ok": 0})

    for mf in mfiles:
        try:
            m = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(m, dict) or m.get("schema") != "ns.dispatch.manifest.v1":
            continue
        utc = _norm_utc(m.get("utc") or m.get("ts_utc"), mf.stat().st_mtime)
        if not _in_window(utc):
            continue
        run_key = str(m.get("run_tag") or mf.name)
        if run_key in seen_runs:
            continue
        seen_runs.add(run_key)

        workers = [w for w in (m.get("workers") or []) if isinstance(w, dict)]
        if not workers:
            continue

        day_utc = utc[:10]
        regime_era = "pre_dec14_web_primary" if utc < DEC14_REGIME_CUTOFF else "post_dec14_medor_primary"
        run_hash = pseudo.token("run", run_key)
        run_total_workers = len(workers)
        run_ok_workers = sum(
            1 for w in workers if bool(w.get("ok")) or str(w.get("status", "")).lower() in {"ok", "done", "success"}
        )
        run_wall_s = round(max(float(w.get("elapsed_s") or w.get("wall_ttc_s") or w.get("duration_s") or 0.0) for w in workers), 3)

        pc = m.get("paused_captcha")
        captcha_paused = bool(isinstance(pc, dict) and (pc.get("paused") or pc.get("triggered") or int(pc.get("count") or 0) > 0))
        ap = m.get("account_pacer")
        pacer_throttled = bool(isinstance(ap, dict) and (ap.get("throttled") or float(ap.get("waited_s") or 0.0) > 0.0))

        daily_counts[day_utc]["runs"] += 1
        daily_counts[day_utc]["workers_ok"] += run_ok_workers

        manifest_role = str(m.get("role") or "unknown").lower()
        if manifest_role not in {"arbiter", "executor"}:
            manifest_role = "unknown"
        manifest_omode = str(m.get("output_mode") or "unknown").lower()
        if manifest_omode not in {"audit", "codegen", "freeform"}:
            manifest_omode = "unknown"

        for idx, w in enumerate(workers):
            raw_wid = f"{run_key}#{idx}:{w.get('id') or idx}"
            worker_hash = pseudo.token("wrk", raw_wid)
            be_group, be_raw = _classify_backend(str(w.get("backend") or w.get("transport") or ""))
            host_pool = _classify_host_pool(str(w.get("host") or ""), be_group, private_config=private_config)
            raw_model = str(w.get("actual_model") or w.get("model") or m.get("model") or "")
            model_family = _classify_model_family(raw_model)

            w_role = str(w.get("role") or manifest_role).lower()
            if w_role not in {"arbiter", "executor"}:
                w_role = "unknown"
            w_omode = str(w.get("output_mode") or manifest_omode).lower()
            if w_omode not in {"audit", "codegen", "freeform"}:
                w_omode = "unknown"

            ok = bool(w.get("ok")) or str(w.get("status", "")).lower() in {"ok", "done", "success"}
            schema_ok_val = w.get("schema_ok")
            schema_ok = bool(schema_ok_val) if isinstance(schema_ok_val, bool) else None

            elapsed_s = max(0.0, round(float(w.get("elapsed_s") or w.get("wall_ttc_s") or w.get("duration_s") or 0.0), 3))
            pacer_wait_s = max(0.0, round(float(w.get("pacer_wait_s") or 0.0), 3))
            sf_wait_s = max(0.0, round(float(w.get("singleflight_wait_s") or 0.0), 3))

            raw_gen = w.get("gen_s")
            if isinstance(raw_gen, (int, float)) and raw_gen >= 0:
                gen_s: float | None = round(float(raw_gen), 3)
            else:
                gen_s = None

            raw_ov = w.get("overhead_s")
            overhead_s: float | None = max(0.0, round(float(raw_ov), 3)) if isinstance(raw_ov, (int, float)) and raw_ov >= 0 else None

            if gen_s is not None and elapsed_s > 0.0:
                non_gen_wait_s: float | None = max(0.0, round(elapsed_s - gen_s, 3))
                non_gen_wait_frac: float | None = round(min(1.0, max(0.0, (elapsed_s - gen_s) / elapsed_s)), 4)
                residual_wait_s: float | None = max(0.0, round(elapsed_s - gen_s - pacer_wait_s, 3))
            elif gen_s is not None:
                non_gen_wait_s = 0.0
                non_gen_wait_frac = 0.0
                residual_wait_s = 0.0
            else:
                non_gen_wait_s = None
                non_gen_wait_frac = None
                residual_wait_s = None

            _raw_rc = None
            for _rc_k in ("reply_chars", "chars", "output_chars", "len"):
                if w.get(_rc_k) is not None:
                    _raw_rc = w.get(_rc_k)
                    break
            reply_chars = max(0, int(_raw_rc)) if _raw_rc is not None else None

            records.append({
                "record_id": "",
                "run_hash": run_hash,
                "worker_hash": worker_hash,
                "utc": utc,
                "day_utc": day_utc,
                "regime_era": regime_era,
                "backend_group": be_group,
                "backend_raw_class": be_raw,
                "host_pool": host_pool,
                "model_family": model_family,
                "role": w_role,
                "output_mode": w_omode,
                "ok": ok,
                "schema_ok": schema_ok,
                "elapsed_s": elapsed_s,
                "gen_s": gen_s,
                "pacer_wait_s": pacer_wait_s,
                "singleflight_wait_s": sf_wait_s,
                "overhead_s": overhead_s,
                "non_gen_wait_s": non_gen_wait_s,
                "non_gen_wait_frac": non_gen_wait_frac,
                "residual_wait_s": residual_wait_s,
                "reply_chars": reply_chars,
                "run_total_workers": run_total_workers,
                "run_ok_workers": run_ok_workers,
                "run_wall_s": run_wall_s,
                "captcha_paused": captcha_paused,
                "pacer_throttled": pacer_throttled,
            })

    records.sort(key=lambda r: (r["utc"], r["run_hash"], r["worker_hash"]))
    for i, rec in enumerate(records, 1):
        rec["record_id"] = f"s01_{i:06d}"
    return records, dict(daily_counts)


def build_quota_companion_table() -> dict[str, Any]:
    """Empirical Google AI Ultra quota boundary observations with explicit rounding & caveats."""
    return {
        "schema": "agentops-10d.quota_boundary_observations.v1",
        "observation_captured_utc": "2026-12-17T01:56:00Z",
        "subscription_tier": "google_ai_ultra_250usd_month",
        "extra_usage_enabled": False,
        "extra_usage_spend_usd": 0.0,
        "windows": [
            {
                "window_name": "current_5h_rolling",
                "window_start_utc": "2026-12-17T01:44:00Z",
                "elapsed_minutes": 12.0,
                "ui_reported_pct": 1,
                "integer_rounding_interval_pct": [0.5, 1.49],
                "relative_rounding_uncertainty_pct": 50.0,
                "matched_manifest_runs": 1,
                "matched_manifest_ok_workers": 7,
                "measured_reply_files": 37,
                "measured_reply_chars": 202383,
                "estimated_visible_tokens_millions": 0.28,
                "api_equivalent_corridor_usd": [1.70, 3.50],
            },
            {
                "window_name": "weekly_7d_rolling",
                "window_start_utc": "2026-12-15T14:44:00Z",
                "elapsed_hours": 35.2,
                "ui_reported_pct": 5,
                "integer_rounding_interval_pct": [4.5, 5.49],
                "relative_rounding_uncertainty_pct": 10.0,
                "matched_manifest_runs": 198,
                "matched_manifest_tasks": 1769,
                "matched_manifest_ok_workers": 1311,
                "matched_medor_ok": 1295,
                "matched_web_ok": 16,
                "parallel_wave_wall_hours": 55.64,
                "measured_prompts_count": 1552,
                "measured_prompts_avg_chars": 20804,
                "measured_prompts_median_chars": 22878,
                "measured_prompts_total_chars": 32288490,
                "measured_reply_files": 1532,
                "measured_reply_chars": 9096384,
                "api_equivalent_floor_0x_thinking_usd": 74.46,
                "api_equivalent_realistic_1_5x_to_2_0x_thinking_usd": [144.63, 168.02],
                "reference_api_pricing_per_1m_tokens_usd": {"input": 3.0, "output_and_thinking": 18.0},
            },
        ],
        "methodological_caveats": [
            "single_vs_multi_account_attribution_unverified_due_to_secret_boundary",
            "web_ultra_pool_separate_from_ide_agent_quota_pool",
            "integer_percentage_ui_quantization_error",
            "non_linear_burst_and_dynamic_rate_limits_prevent_naive_20x_linear_extrapolation",
            "tokenizer_chars_per_token_3_5_and_hidden_thinking_multiplier_uncertainty",
        ],
    }


def build_split_02_rsi(
    repo_root: pathlib.Path,
    pseudo: Pseudonymizer,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build Split 02 (RSI Blind Red-Team convergence trajectories)."""
    ledger_path = repo_root / "operator-tools" / "rsi-convergence-gate" / "state" / "convergence_ledger.jsonl"
    raw_rows = _read_jsonl(ledger_path)

    in_win: list[dict[str, Any]] = []
    for r in raw_rows:
        utc = _norm_utc(r.get("ts_utc") or r.get("evaluated_at") or r.get("timestamp"))
        if _in_window(utc):
            r["_utc"] = utc
            in_win.append(r)

    # First pass: group by run_id to compute run-level peaks, total waves, and right-censoring
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in in_win:
        rid = str(r.get("run_id") or r.get("track_id") or "unknown")
        by_run[rid].append(r)

    run_summary: dict[str, dict[str, Any]] = {}
    shard_re = re.compile(r"-(shard\d+|part\d+|w\d+|retry.*|carryover.*|s\d+|r\d+)$", re.I)

    for rid, rows in by_run.items():
        rows.sort(key=lambda x: (int(x.get("wave_n") or x.get("wave") or 1), x["_utc"]))
        peak_p0 = 0
        peak_p1 = 0
        peak_p2 = 0
        for x in rows:
            c = x.get("counts") or x.get("severity_counts") or x
            peak_p0 = max(peak_p0, int(c.get("p0", c.get("P0", c.get("open_p0", 0))) or 0))
            peak_p1 = max(peak_p1, int(c.get("p1", c.get("P1", c.get("open_p1", 0))) or 0))
            peak_p2 = max(peak_p2, int(c.get("p2", c.get("P2", c.get("open_p2", 0))) or 0))
        cluster_base = shard_re.sub("", rid)
        is_sharded = bool(shard_re.search(rid)) or any(bool(x.get("sharded_fleet_mode")) for x in rows)
        run_summary[rid] = {
            "total_waves": len(rows),
            "last_utc": rows[-1]["_utc"],
            "last_wave_n": int(rows[-1].get("wave_n") or rows[-1].get("wave") or len(rows)),
            "peak_p0": peak_p0,
            "peak_p1": peak_p1,
            "peak_p2": peak_p2,
            "cluster_base": cluster_base,
            "is_sharded": is_sharded,
        }

    records: list[dict[str, Any]] = []
    daily_waves: dict[str, int] = Counter()

    for rid, rows in sorted(by_run.items()):
        meta = run_summary[rid]
        run_hash = pseudo.token("rsirun", rid)
        cluster_hash = pseudo.token("track", meta["cluster_base"])
        for seq_idx, x in enumerate(rows, 1):
            utc = x["_utc"]
            day_utc = utc[:10]
            daily_waves[day_utc] += 1
            verdict = str(x.get("verdict") or x.get("decision") or "UNKNOWN").upper()
            if verdict not in {"SATURATED_PASS", "CONTINUE_RSI_WAVE", "VALID_HALT"}:
                verdict = "UNKNOWN"
            c = x.get("counts") or x.get("severity_counts") or x
            p0 = max(0, int(c.get("p0", c.get("P0", c.get("open_p0", 0))) or 0))
            p1 = max(0, int(c.get("p1", c.get("P1", c.get("open_p1", 0))) or 0))
            p2 = max(0, int(c.get("p2", c.get("P2", c.get("open_p2", 0))) or 0))

            # Anonymize every defect fingerprint so NO internal file paths leak
            raw_fps = x.get("defect_fingerprints") or []
            fp_hashes = [pseudo.token("dfp", str(fp)) for fp in raw_fps if fp]

            is_final = seq_idx == meta["total_waves"]
            is_right_censored = bool(is_final and verdict == "CONTINUE_RSI_WAVE")
            if not is_final:
                censoring_kind: str | None = None
            elif verdict == "SATURATED_PASS":
                censoring_kind = "saturated_pass"
            elif verdict == "VALID_HALT":
                censoring_kind = "valid_halt"
            elif utc >= WINDOW_RIGHT_CENSOR_CUTOFF_UTC:
                censoring_kind = "window_right_censored"
            else:
                censoring_kind = "stopped_early_incomplete"

            def _opt_float(val: Any, nonneg: bool = True) -> float | None:
                if isinstance(val, (int, float)):
                    fv = round(float(val), 4)
                    return max(0.0, fv) if nonneg else fv
                return None

            records.append({
                "record_id": "",
                "run_hash": run_hash,
                "track_cluster_hash": cluster_hash,
                "utc": utc,
                "day_utc": day_utc,
                "wave_n": max(1, int(x.get("wave_n") or x.get("wave") or seq_idx)),
                "run_total_waves": meta["total_waves"],
                "is_final_observed_wave": is_final,
                "is_right_censored": is_right_censored,
                "censoring_kind": censoring_kind,
                "is_sharded_run": bool(meta["is_sharded"]),
                "verdict": verdict,
                "exit_code": max(0, min(255, int(x.get("exit_code") if x.get("exit_code") is not None else (0 if verdict == "SATURATED_PASS" else 1)))),
                "allow_10_of_10_claim": bool(x.get("allow_10_of_10_claim") or verdict == "SATURATED_PASS"),
                "mutated": bool(x.get("mutated", False)),
                "open_p0": p0,
                "open_p1": p1,
                "open_p2": p2,
                "run_peak_p0": meta["peak_p0"],
                "run_peak_p1": meta["peak_p1"],
                "run_peak_p2": meta["peak_p2"],
                "defect_fingerprint_count": len(fp_hashes),
                "defect_fingerprint_hashes": fp_hashes,
                "duration_s": _opt_float(x.get("duration_s"), True),
                "probe_effort_units": _opt_float(x.get("probe_effort_units") if x.get("probe_effort_units") is not None else x.get("effort_units"), True),
                "defect_velocity": _opt_float(x.get("defect_velocity"), False),
                "lambda_95_upper": _opt_float(x.get("lambda_95_upper"), True),
                "estimated_ttnd_s": _opt_float(x.get("estimated_ttnd_s"), True),
            })

    records.sort(key=lambda r: (r["utc"], r["run_hash"], r["wave_n"]))
    for i, rec in enumerate(records, 1):
        rec["record_id"] = f"s02_{i:06d}"
    return records, dict(daily_waves)


def _parse_leak_violations(raw_val: Any) -> int | None:
    """Parse Airlock leak_violations cleanly whether encoded as list or non-negative int; fail-closed None on negative/missing/invalid."""
    if raw_val is None or type(raw_val) is bool:
        return None
    if isinstance(raw_val, (list, tuple, set)):
        return len(raw_val)
    if type(raw_val) is int:
        return raw_val if raw_val >= 0 else None
    return None


def build_split_03_arenas(
    repo_root: pathlib.Path,
    pseudo: Pseudonymizer,
    *,
    private_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build Split 03 (Privacy-Airlock multi-model LLM arenas + wire zero-leak proofs)."""
    records: list[dict[str, Any]] = []

    arena_sources: list[tuple[str, pathlib.Path, str]] = [
        ("arena_v1_opencode_airlock", repo_root / "artifacts/llm-arena/wave3_opencode_airlock_raw.jsonl", "arena_eval"),
        ("arena_v2_anti_contam", repo_root / "artifacts/llm-arena/wave4_arena_v2_airlock_raw.jsonl", "arena_eval"),
        ("arena_v3_medor_swarm_10c", repo_root / "artifacts/llm-arena/medor_swarm_arena_v3_raw.jsonl", "arena_eval"),
        ("arena_non_gemini_ab", repo_root / "artifacts/non-gemini-arena-ab-20261209/results_raw.jsonl", "arena_eval"),
        ("airlock_wire_cert", repo_root / "artifacts/llm-arena/airlock_wire_proof.jsonl", "airlock_wire_proof"),
    ]

    for suite, path, kind in arena_sources:
        for idx, r in enumerate(_read_jsonl(path, required=True)):
            utc = _norm_utc(r.get("utc") or r.get("ts_utc"))
            if not _in_window(utc):
                continue
            day_utc = utc[:10]
            model = sanitize_model_name(str(r.get("model") or "unknown"), private_config=private_config)
            raw_fam = str(r.get("family") or "").strip()
            family = normalize_model_family(
                sanitize_model_name(raw_fam, private_config=private_config) if raw_fam else _classify_model_family(model)
            )

            if kind == "arena_eval":
                cond = sanitize_taxonomy_id(str(r.get("condition") or r.get("cell") or "default").strip(), private_config=private_config)
                task_id = sanitize_taxonomy_id(str(r.get("task") or f"task_{idx}").strip(), private_config=private_config)
                mods_raw = r.get("modules")
                if isinstance(mods_raw, list):
                    mods = [sanitize_taxonomy_id(str(m), private_config=private_config) for m in mods_raw]
                else:
                    mods = []
                ok = bool(r.get("ok"))
                elapsed_s = round(max(0.0, float(r.get("elapsed_s") or 0.0)), 3) if r.get("elapsed_s") is not None else None
                sc = r.get("score_100")
                score_100 = round(min(100.0, max(0.0, float(sc))), 2) if isinstance(sc, (int, float)) else None
                out_chars = int(r["reply_chars"]) if isinstance(r.get("reply_chars"), int) else (int(r["output_chars"]) if isinstance(r.get("output_chars"), int) else None)
                pr_chars = int(r["prompt_chars"]) if isinstance(r.get("prompt_chars"), int) else None

                air = r.get("airlock") if isinstance(r.get("airlock"), dict) else {}
                meta_obj = r.get("meta") if isinstance(r.get("meta"), dict) else {}
                if not air and isinstance(meta_obj.get("airlock"), dict):
                    air = meta_obj["airlock"]
                pii_rep = int(air["pii_replaced"]) if type(air.get("pii_replaced")) is int else None
                sec_drop = int(air["secrets_dropped"]) if type(air.get("secrets_dropped")) is int else None
                explicit_zlv = air.get("zero_leak_verified") if type(air.get("zero_leak_verified")) is bool else None
                parsed_lv = _parse_leak_violations(air.get("leak_violations"))
                if explicit_zlv is False:
                    # Explicit negative certification always fails closed
                    leak_v: int | None = parsed_lv if parsed_lv is not None else 1
                    zero_leak = False
                elif parsed_lv is not None:
                    leak_v = parsed_lv
                    zero_leak = (parsed_lv == 0) and (explicit_zlv is not False)
                elif explicit_zlv is True:
                    leak_v = 0
                    zero_leak = True
                else:
                    # Fail-closed: never fabricate Airlock zero-leak certification when leak_violations is omitted
                    leak_v = None
                    zero_leak = False

                fr = str(r.get("finish_reason") or ("stop" if ok else "error")).strip().lower()
                fr = re.sub(r"[^a-z0-9_]", "_", fr)[:32] or "unknown"
                records.append({
                    "record_id": "",
                    "record_kind": "arena_eval",
                    "arena_suite": suite,
                    "utc": utc,
                    "day_utc": day_utc,
                    "model": model,
                    "model_family": family,
                    "condition": cond,
                    "task_id": task_id,
                    "modules_enabled": mods,
                    "ok": ok,
                    "elapsed_s": elapsed_s,
                    "score_100": score_100,
                    "output_chars": max(0, out_chars) if out_chars is not None else None,
                    "prompt_chars": max(0, pr_chars) if pr_chars is not None else None,
                    "airlock_zero_leak_verified": zero_leak,
                    "airlock_pii_replaced": max(0, pii_rep) if pii_rep is not None else None,
                    "airlock_secrets_dropped": max(0, sec_drop) if sec_drop is not None else None,
                    "airlock_leak_violations": leak_v,
                    "finish_reason": fr,
                })
            else:
                # Airlock wire certification proof (fail-closed on non-zero/missing leak_violations)
                action = str(r.get("action") or "UNKNOWN").strip().upper()
                ok = action in {
                    "OK",
                    "FORWARDED",
                    "PASS",
                    "ALLOWED",
                    "EGRESS_VERIFIED_ZERO_LEAK",
                    "DRY_RUN_VERIFIED_ZERO_LEAK",
                }
                ems = r.get("elapsed_ms")
                elapsed_s = round(max(0.0, float(ems) / 1000.0), 4) if isinstance(ems, (int, float)) else None
                leak_v = _parse_leak_violations(r.get("leak_violations"))
                pii_rep = max(0, int(r["pii_replaced"])) if type(r.get("pii_replaced")) is int else None
                sec_drop = max(0, int(r["secrets_dropped"])) if type(r.get("secrets_dropped")) is int else None
                prof = sanitize_taxonomy_id(str(r.get("profile") or "default"), private_config=private_config)
                pid = pseudo.token("wp", str(r.get("proof_id") or idx))
                wire_zlv = bool(
                    leak_v == 0
                    and action
                    in {
                        "OK",
                        "FORWARDED",
                        "PASS",
                        "ALLOWED",
                        "EGRESS_VERIFIED_ZERO_LEAK",
                        "DRY_RUN_VERIFIED_ZERO_LEAK",
                        "UPSTREAM_HTTP_ERROR",
                    }
                )
                records.append({
                    "record_id": "",
                    "record_kind": "airlock_wire_proof",
                    "arena_suite": suite,
                    "utc": utc,
                    "day_utc": day_utc,
                    "model": model,
                    "model_family": family,
                    "condition": prof,
                    "task_id": pid,
                    "modules_enabled": ["airlock_cloak_v5"],
                    "ok": ok,
                    "elapsed_s": elapsed_s,
                    "score_100": None,
                    "output_chars": max(0, int(r.get("wire_bytes") or 0)),
                    "prompt_chars": None,
                    "airlock_zero_leak_verified": wire_zlv,
                    "airlock_pii_replaced": pii_rep,
                    "airlock_secrets_dropped": sec_drop,
                    "airlock_leak_violations": leak_v,
                    "finish_reason": re.sub(r"[^a-z0-9_]", "_", action.lower())[:32] or "unknown",
                })

    records.sort(key=lambda r: (r["utc"], r["arena_suite"], r["model"], r["condition"], r["task_id"]))
    for i, rec in enumerate(records, 1):
        rec["record_id"] = f"s03_{i:06d}"
    return records


def build_split_04_benchmarks(
    repo_root: pathlib.Path,
    pseudo: Pseudonymizer,
    *,
    private_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build Split 04 (MCP 2x2 ablation, KPN Protocols A & B, 50W dual-KS loadtest, Integrity X1000 API)."""
    records: list[dict[str, Any]] = []

    # 4A. MCP 2x2 Ablation across 3 frameworks
    ab_path = repo_root / "lab/mcp_ablation_2x2/results/ablation_2x2_report.json"
    if not ab_path.exists():
        raise FileNotFoundError(f"Required raw benchmark file not found (fail-closed): {ab_path}")
    ab = json.loads(ab_path.read_text(encoding="utf-8", errors="replace"))
    for fw in ab.get("frameworks") or []:
        fw_name = str(fw.get("framework") or "unknown")
        n_cases = int(fw.get("n_cases") or 0)
        for cell_id, cdata in sorted((fw.get("cells") or {}).items()):
            records.append({
                "record_id": "",
                "experiment": "mcp_ablation_2x2",
                "sub_group": fw_name,
                "arm_or_cell": f"cell_{cell_id}",
                "task_or_item_hash": f"{fw_name}_cell_{cell_id}",
                "ok": True,
                "passed": None,
                "score": round(float(cdata.get("composite_score") or 0.0), 4),
                "latency_ms": round(float(cdata.get("p95_latency_ms") or 0.0), 3),
                "input_tokens": None,
                "cached_tokens": None,
                "output_tokens": None,
                "thought_tokens": None,
                "usd": None,
                "http_429_count": None,
                "wave_or_shards": n_cases,
                "pantheon_card_sanitized": None,
                "expected_utility": round(float(cdata.get("expected_utility") or 0.0), 4),
                "recall_block": round(min(1.0, max(0.0, float(cdata.get("recall_block") or 0.0))), 4),
                "fpr_block": round(min(1.0, max(0.0, float(cdata.get("fpr_block") or 0.0))), 4),
                "api_calls": None,
                "peak_ctx_tokens": None,
                "nmls_pass": None,
                "reply_chars": None,
                "pantheon_ms": None,
            })

    # 4B. DeepMind KPN Protocol A (n=360)
    pa_path = repo_root / "artifacts/deepmind_paper_final/live_api_results/protocol_a_live_n180.jsonl"
    for idx, r in enumerate(_read_jsonl(pa_path)):
        records.append({
            "record_id": "",
            "experiment": "kpn_protocol_a_live",
            "sub_group": str(r.get("stratum") or "unknown"),
            "arm_or_cell": str(r.get("topology") or "unknown"),
            "task_or_item_hash": str(r.get("task_id") or f"pa_{idx}"),
            "ok": bool(r.get("ok")),
            "passed": bool(r.get("passed")) if r.get("passed") is not None else None,
            "score": (1.0 if r.get("passed") else 0.0) if r.get("passed") is not None else None,
            "latency_ms": round(max(0.0, float(r["wall_ms"])), 2) if isinstance(r.get("wall_ms"), (int, float)) else None,
            "input_tokens": max(0, int(r["input_tokens"])) if r.get("input_tokens") is not None else None,
            "cached_tokens": max(0, int(r["cached_tokens"])) if r.get("cached_tokens") is not None else None,
            "output_tokens": max(0, int(r["output_tokens"])) if r.get("output_tokens") is not None else None,
            "thought_tokens": max(0, int(r["thought_tokens"])) if r.get("thought_tokens") is not None else None,
            "usd": round(max(0.0, float(r["usd"])), 6) if r.get("usd") is not None else None,
            "http_429_count": max(0, int(r.get("http_429") or 0)),
            "wave_or_shards": max(0, int(r.get("shards") or r.get("turns") or 0)),
            "pantheon_card_sanitized": None,
            "expected_utility": None,
            "recall_block": None,
            "fpr_block": None,
            "api_calls": max(0, int(r.get("api_calls") or 0)),
            "peak_ctx_tokens": max(0, int(r.get("peak_ctx_tokens") or 0)),
            "nmls_pass": None,
            "reply_chars": None,
            "pantheon_ms": None,
        })

    # 4C. DeepMind KPN Protocol B (n=480)
    pb_path = repo_root / "artifacts/deepmind_paper_final/live_api_results/protocol_b_live_n80.jsonl"
    for idx, r in enumerate(_read_jsonl(pb_path)):
        nmls = bool(r.get("nmls_pass"))
        records.append({
            "record_id": "",
            "experiment": "kpn_protocol_b_live",
            "sub_group": sanitize_taxonomy_id(str(r.get("domain_id") or "unknown"), private_config=private_config),
            "arm_or_cell": str(r.get("arm") or "unknown"),
            "task_or_item_hash": str(r.get("incident_id") or f"pb_{idx}"),
            "ok": bool(r.get("ok")),
            "passed": nmls,
            "score": 1.0 if nmls else 0.0,
            "latency_ms": round(max(0.0, float(r.get("latency_ms") or 0.0)), 2) if r.get("latency_ms") is not None else None,
            "input_tokens": max(0, int(r["input_tokens"])) if r.get("input_tokens") is not None else None,
            "cached_tokens": max(0, int(r["cached_tokens"])) if r.get("cached_tokens") is not None else None,
            "output_tokens": max(0, int(r["output_tokens"])) if r.get("output_tokens") is not None else None,
            "thought_tokens": max(0, int(r["thought_tokens"])) if r.get("thought_tokens") is not None else None,
            "usd": round(max(0.0, float(r["usd"])), 6) if r.get("usd") is not None else None,
            "http_429_count": max(0, int(r.get("http_429") or 0)),
            "wave_or_shards": 1,
            "pantheon_card_sanitized": sanitize_taxonomy_id(str(r.get("card_used") or ""), private_config=private_config) if r.get("card_used") else None,
            "expected_utility": None,
            "recall_block": None,
            "fpr_block": None,
            "api_calls": 1,
            "peak_ctx_tokens": None,
            "nmls_pass": nmls,
            "reply_chars": None,
            "pantheon_ms": None,
        })

    # 4D. Dual-KS 50W Loadtest (n=50)
    lt_path = repo_root / "artifacts/dual-ks-50w-loadtest/results.jsonl"
    primary_host_toks = tuple(
        ((private_config or {}).get("host_pool_tokens") or {}).get("primary_host_tokens")
        or ("win", "local", "primary")
    )
    for idx, r in enumerate(_read_jsonl(lt_path, required=True)):
        pant = r.get("pantheon") if isinstance(r.get("pantheon"), dict) else {}
        prof_id = (
            sanitize_taxonomy_id(str(pant.get("profession_id") or ""), private_config=private_config)
            if pant.get("profession_id")
            else None
        )
        raw_dev = str(r.get("device") or "").strip().lower()
        if "linux" in raw_dev:
            host_slot = "host_node_b"
        elif any(tok in raw_dev for tok in primary_host_toks):
            host_slot = "host_node_a"
        else:
            host_slot = "host_node_unknown"
        raw_el = r.get("elapsed_s")
        lat_ms = round(max(0.0, float(raw_el) * 1000.0), 2) if isinstance(raw_el, (int, float)) else None
        records.append({
            "record_id": "",
            "experiment": "dual_ks_50w_loadtest",
            "sub_group": pseudo.token("trk", str(r.get("track") or "default")),
            "arm_or_cell": host_slot,
            "task_or_item_hash": pseudo.token("w50", str(r.get("id") or idx)),
            "ok": bool(r.get("ok")),
            "passed": bool(r.get("ok")),
            "score": 1.0 if r.get("ok") else 0.0,
            "latency_ms": lat_ms,
            "input_tokens": None,
            "cached_tokens": None,
            "output_tokens": None,
            "thought_tokens": None,
            "usd": 0.0,
            "http_429_count": 0,
            "wave_or_shards": max(0, int(r.get("wave") or 1)),
            "pantheon_card_sanitized": prof_id,
            "expected_utility": None,
            "recall_block": None,
            "fpr_block": None,
            "api_calls": None,
            "peak_ctx_tokens": None,
            "nmls_pass": None,
            "reply_chars": max(0, int(r.get("reply_len") or 0)),
            "pantheon_ms": None,
        })

    # 4E. Integrity X1000 API Wave Telemetry (n=1,522)
    x1k_path = repo_root / "artifacts/integrity-x1000-api/results.jsonl"
    for idx, r in enumerate(_read_jsonl(x1k_path, required=True)):
        kind = str(r.get("kind") or "unknown")
        arm = str(r.get("arm") or r.get("thinking_level") or "default").strip() or "default"
        item_key = f"{r.get('agent_id') or idx}:{r.get('slice_id') or r.get('pair_id') or ''}"
        pid = (
            sanitize_taxonomy_id(str(r.get("pantheon_id") or ""), private_config=private_config)
            if r.get("pantheon_id")
            else None
        )
        records.append({
            "record_id": "",
            "experiment": "integrity_x1000_api",
            "sub_group": re.sub(r"[^A-Za-z0-9_.\-]", "_", kind),
            "arm_or_cell": re.sub(r"[^A-Za-z0-9_.\-]", "_", arm),
            "task_or_item_hash": pseudo.token("x1k", item_key),
            "ok": bool(r.get("ok")),
            "passed": bool(r.get("ok")),
            "score": 1.0 if r.get("ok") else 0.0,
            "latency_ms": round(max(0.0, float(r.get("latency_ms") or 0.0)), 2) if r.get("latency_ms") is not None else None,
            "input_tokens": max(0, int(r["input_tokens"])) if r.get("input_tokens") is not None else None,
            "cached_tokens": max(0, int(r["cached_tokens"])) if r.get("cached_tokens") is not None else None,
            "output_tokens": max(0, int(r["output_tokens"])) if r.get("output_tokens") is not None else None,
            "thought_tokens": max(0, int(r["thought_tokens"])) if r.get("thought_tokens") is not None else None,
            "usd": round(max(0.0, float(r["usd"])), 6) if r.get("usd") is not None else None,
            "http_429_count": max(0, int(r.get("http_429_503") or 0)),
            "wave_or_shards": max(0, int(r.get("wave") or 1)),
            "pantheon_card_sanitized": pid,
            "expected_utility": None,
            "recall_block": None,
            "fpr_block": None,
            "api_calls": 1,
            "peak_ctx_tokens": None,
            "nmls_pass": None,
            "reply_chars": len(str(r.get("text") or "")),
            "pantheon_ms": round(max(0.0, float(r.get("pantheon_ms") or 0.0)), 3),
        })

    for i, rec in enumerate(records, 1):
        rec["record_id"] = f"s04_{i:06d}"
    return records


def build_split_05_guardrails(
    repo_root: pathlib.Path,
    pseudo: Pseudonymizer,
    *,
    private_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build Split 05 (strictly 10-day numeric/categorical zero-VRAM guardrail telemetry ONLY)."""
    records: list[dict[str, Any]] = []

    # 5A. Safety Alert Triage ONNX shadow (~17,898 rows in window)
    ps_rel = ((private_config or {}).get("source_paths") or {}).get("safety_triage_shadow") or "lab/results/safety_triage_shadow.jsonl"
    ps_path = repo_root / pathlib.Path(ps_rel)
    for idx, r in enumerate(_read_jsonl(ps_path, required=True)):
        utc = _norm_utc(r.get("utc"))
        if not _in_window(utc):
            continue
        clean_act, clean_prio, imputed = generalize_safety_action(
            r.get("onnx_action"),
            r.get("onnx_prio"),
            private_config=private_config,
        )
        rule_prio = str(r.get("rule_prio_norm") or r.get("rule_prio") or "UNKNOWN").strip().upper()
        if rule_prio not in {"P0", "P1", "P2", "NEWS", "DROP"}:
            rule_prio = "UNKNOWN"
        agree: bool | None = None if (clean_prio == "UNKNOWN" or rule_prio == "UNKNOWN") else (clean_prio == rule_prio)
        p0_prob = r.get("p0_prob")
        urg = r.get("urgency")
        ms = r.get("ms")
        # Coarsen safety alert timestamps to hourly UTC buckets to block 1:1 temporal linkage
        # against public alert archives (Wave 1 Privacy Red-Team hardening).
        utc_coarsened = utc[:13] + ":00:00Z"
        records.append({
            "record_id": "",
            "guardrail_service": "safety_alert_triage_onnx",
            "utc": utc_coarsened,
            "day_utc": utc[:10],
            "timestamp_resolution": "hour_bucket_anonymized",
            "latency_ms": round(max(0.0, float(ms)), 3) if isinstance(ms, (int, float)) else None,
            "predicted_action": clean_act,
            "predicted_priority": clean_prio,
            "rule_priority": rule_prio,
            "prio_imputed_from_action": imputed,
            "rule_agreement": agree,
            "confidence_or_prob": round(min(1.0, max(0.0, float(p0_prob))), 4) if isinstance(p0_prob, (int, float)) else None,
            "secondary_score": round(float(urg), 4) if isinstance(urg, (int, float)) else None,
            "verdict_or_mode": "shadow_v3" if utc >= "2026-12-16T16:33:24Z" else "shadow_v1_v2",
            "escalated_or_rescued": clean_prio == "P0",
            "candidates_count": None,
            "invoked_count": None,
            "flipped_count": None,
            "card_id_sanitized": None,
            "entity_hash": pseudo.token("msg", str(r.get("msg_id") or idx)),
            "is_test_record": False,
        })

    # 5B. Swarm Supervisor prod audit (1,706 rows in window)
    ss_path = repo_root / "lab/results/swarm_supervisor_prod_audit.jsonl"
    for idx, r in enumerate(_read_jsonl(ss_path)):
        utc = _norm_utc(r.get("utc"))
        if not _in_window(utc):
            continue
        ms = r.get("ms")
        records.append({
            "record_id": "",
            "guardrail_service": "swarm_supervisor_audit",
            "utc": utc,
            "day_utc": utc[:10],
            "timestamp_resolution": "exact_second",
            "latency_ms": round(max(0.0, float(ms)), 3) if isinstance(ms, (int, float)) else None,
            "predicted_action": re.sub(r"[^A-Za-z0-9_]", "_", str(r.get("action") or "UNKNOWN").upper()),
            "predicted_priority": re.sub(r"[^A-Za-z0-9_]", "_", str(r.get("severity") or "NONE").upper()),
            "rule_priority": None,
            "prio_imputed_from_action": None,
            "rule_agreement": None,
            "confidence_or_prob": None,
            "secondary_score": float(len(r.get("flags") or [])) if isinstance(r.get("flags"), list) else 0.0,
            "verdict_or_mode": re.sub(r"[^A-Za-z0-9_]", "_", f"{r.get('mode') or 'UNKNOWN'}:{r.get('tier_used') or 'unknown'}"),
            "escalated_or_rescued": bool(r.get("escalate_opus")),
            "candidates_count": None,
            "invoked_count": None,
            "flipped_count": None,
            "card_id_sanitized": None,
            "entity_hash": pseudo.token("cid", f"{r.get('board_cid_prefix') or ''}:{r.get('seq') or idx}"),
            "is_test_record": bool(r.get("is_test", False)),
        })

    # 5C. Admission Tier-2 shadow audit (~1,198 rows in window)
    at2_path = repo_root / "lab/results/admission_tier2_shadow_audit.jsonl"
    for idx, r in enumerate(_read_jsonl(at2_path)):
        utc = _norm_utc(r.get("utc"))
        if not _in_window(utc):
            continue
        ms = r.get("ms")
        raw_src = str(r.get("source") or "unknown").lower()
        is_test = bool(r.get("is_test")) or ("test" in raw_src)
        src_cat = "live_verify_test" if is_test else "decision_gate_live"
        records.append({
            "record_id": "",
            "guardrail_service": "admission_tier2_shadow",
            "utc": utc,
            "day_utc": utc[:10],
            "timestamp_resolution": "exact_second",
            "latency_ms": round(max(0.0, float(ms)), 3) if isinstance(ms, (int, float)) else None,
            "predicted_action": None,
            "predicted_priority": None,
            "rule_priority": None,
            "prio_imputed_from_action": None,
            "rule_agreement": None,
            "confidence_or_prob": None,
            "secondary_score": None,
            "verdict_or_mode": src_cat,
            "escalated_or_rescued": int(r.get("n_flipped") or 0) > 0,
            "candidates_count": max(0, int(r.get("n_cands") or 0)),
            "invoked_count": max(0, int(r.get("n_t2_invoked") or 0)),
            "flipped_count": max(0, int(r.get("n_flipped") or 0)),
            "card_id_sanitized": None,
            "entity_hash": pseudo.token("cand", f"{utc}:{idx}"),
            "is_test_record": is_test,
        })

    # 5D. PANTHEON Bayesian utility feedback ledger (909 rows in window; supports .db or plain-text .sql seed)
    ul_path = repo_root / "operator-tools/professions-bank/evolution/utility_ledger.db"
    ul_sql_path = repo_root / "operator-tools/professions-bank/evolution/utility_ledger.sql"
    if ul_path.exists():
        conn = sqlite3.connect(f"file:{ul_path}?mode=ro", uri=True)
    elif ul_sql_path.exists():
        conn = sqlite3.connect(":memory:")
        conn.executescript(ul_sql_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(
            f"Required raw utility ledger DB/SQL not found (fail-closed): {ul_path} (or {ul_sql_path})"
        )
    try:
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT id, utc, run_tag, card_id, verdict, confidence, minority_rescued, propensity "
            "FROM feedback_events ORDER BY id ASC"
        ).fetchall()
        for fid, raw_utc, run_tag, card_id, verdict, conf, rescued, prop in rows:
            utc = _norm_utc(raw_utc)
            if not _in_window(utc):
                continue
            records.append({
                "record_id": "",
                "guardrail_service": "pantheon_bayesian_feedback",
                "utc": utc,
                "day_utc": utc[:10],
                "timestamp_resolution": "exact_second",
                "latency_ms": None,
                "predicted_action": None,
                "predicted_priority": None,
                "rule_priority": None,
                "prio_imputed_from_action": None,
                "rule_agreement": None,
                "confidence_or_prob": round(min(1.0, max(0.0, float(conf))), 4) if isinstance(conf, (int, float)) else None,
                "secondary_score": round(float(prop), 4) if isinstance(prop, (int, float)) else None,
                "verdict_or_mode": re.sub(r"[^A-Za-z0-9_]", "_", str(verdict or "UNKNOWN").upper()),
                "escalated_or_rescued": bool(rescued),
                "candidates_count": None,
                "invoked_count": None,
                "flipped_count": None,
                "card_id_sanitized": sanitize_taxonomy_id(str(card_id or ""), private_config=private_config),
                "entity_hash": pseudo.token("run", f"{run_tag or ''}:{fid}"),
                "is_test_record": False,
            })
    finally:
        conn.close()

    records.sort(key=lambda r: (r["utc"], r["guardrail_service"], r["entity_hash"]))
    for i, rec in enumerate(records, 1):
        rec["record_id"] = f"s05_{i:06d}"
    return records


def _collect_agy_daily_split(
    home_dir: pathlib.Path,
    *,
    private_config: dict[str, Any] | None = None,
    session_root: pathlib.Path | None = None,
) -> dict[str, dict[str, int]]:
    """Count daily root vs subagent transcripts from mtime + first 4KB header only (zero private DB reads)."""
    by_day: dict[str, dict[str, int]] = defaultdict(lambda: {"root": 0, "subagent": 0})
    brain_root = _resolve_session_root(home_dir, private_config=private_config, session_root=session_root)
    if not brain_root.exists():
        return dict(by_day)
    for bdir in brain_root.iterdir():
        tr = bdir / ".system_generated" / "logs" / "transcript.jsonl"
        if not tr.is_file():
            continue
        try:
            st = tr.stat()
            head = tr.read_bytes()[:4096].decode("utf-8", "replace")
            utc_str = ""
            for raw_line in head.splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    first_obj = json.loads(raw_line)
                    if isinstance(first_obj, dict):
                        utc_str = _norm_utc(
                            first_obj.get("utc") or first_obj.get("ts_utc") or first_obj.get("timestamp")
                        )
                except json.JSONDecodeError:
                    pass
                break
            if utc_str:
                if not _in_window(utc_str):
                    continue
                day = utc_str[:10]
            else:
                if not (WINDOW_START_TS <= st.st_mtime <= WINDOW_END_TS):
                    continue
                day = datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).strftime("%Y-%m-%d")
            is_sub = (
                "non-owner/subagent invocation" in head
                or "running as a subagent" in head
                or "sender=" in head[:1500]
            )
            if is_sub:
                by_day[day]["subagent"] += 1
            else:
                by_day[day]["root"] += 1
        except OSError:
            pass
    return dict(by_day)


def _count_compiled_uroboros_routes(repo_root: pathlib.Path) -> int:
    comp = repo_root / "operator-tools" / "uroboros-macros" / "compiled"
    if not comp.exists():
        return 0
    return sum(1 for p in comp.glob("*.json") if p.is_file() and not p.name.startswith("."))


def build_split_06_colab_and_ops(
    repo_root: pathlib.Path,
    home_dir: pathlib.Path,
    pseudo: Pseudonymizer,
    ns_daily: dict[str, dict[str, int]],
    rsi_daily: dict[str, int],
    *,
    private_config: dict[str, Any] | None = None,
    session_root: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Build Split 06 (115 Colab Pro+ GPU training jobs + 10-day anonymized daily ops rollup)."""
    records: list[dict[str, Any]] = []
    colab_daily_jobs: dict[str, int] = Counter()
    colab_daily_cu: dict[str, float] = defaultdict(float)

    cu_path = repo_root / "lab/results/cu_ledger.jsonl"
    for idx, r in enumerate(_read_jsonl(cu_path)):
        utc = _norm_utc(r.get("ts_utc"))
        if not _in_window(utc):
            continue
        day = utc[:10]
        raw_st = str(r.get("status") or "OTHER").strip().upper()
        status = raw_st if raw_st in {"OK", "FAILED", "TIMEOUT", "CANCELLED"} else "OTHER"
        wall_sec = round(max(0.0, float(r.get("wall_sec") or 0.0)), 2)
        cu_rate = round(max(0.0, float(r.get("est_cu_rate") or 0.0)), 4)
        cu_burn = round(max(0.0, float(r.get("est_cu_burn") or 0.0)), 4)

        colab_daily_jobs[day] += 1
        colab_daily_cu[day] += cu_burn

        records.append({
            "record_id": "",
            "record_kind": "colab_gpu_job",
            "utc": utc,
            "day_utc": day,
            "job_hash": pseudo.token("job", str(r.get("job") or f"job_{idx}")),
            "runtime_hash": pseudo.token("rt", str(r.get("runtime_name") or f"rt_{idx}")),
            "lane_category": _generalize_lane(str(r.get("lane") or "")),
            "accelerator": _parse_accelerator(r.get("spec")),
            "subscription_tier": re.sub(r"[^A-Za-z0-9_]", "_", str(r.get("tier") or "UNKNOWN").upper()),
            "status": status,
            "reused_vm": bool(r.get("reused_vm", False)),
            "wall_sec": wall_sec,
            "est_cu_rate": cu_rate,
            "est_cu_burn": cu_burn,
            "daily_root_chats": None,
            "daily_subagent_chats": None,
            "daily_ns_runs": None,
            "daily_ns_workers_ok": None,
            "daily_rsi_waves": None,
            "daily_colab_jobs": None,
            "daily_colab_cu_burn": None,
            "active_compiled_routes_snapshot": None,
        })

    agy_daily = _collect_agy_daily_split(home_dir, private_config=private_config, session_root=session_root)
    active_routes = _count_compiled_uroboros_routes(repo_root)

    all_days = [f"2026-12-{d:02d}" for d in range(7, 18)]
    for day in all_days:
        records.append({
            "record_id": "",
            "record_kind": "daily_ops_rollup",
            "utc": f"{day}T00:00:00Z",
            "day_utc": day,
            "job_hash": None,
            "runtime_hash": None,
            "lane_category": None,
            "accelerator": None,
            "subscription_tier": None,
            "status": None,
            "reused_vm": None,
            "wall_sec": None,
            "est_cu_rate": None,
            "est_cu_burn": None,
            "daily_root_chats": int(agy_daily.get(day, {}).get("root", 0)),
            "daily_subagent_chats": int(agy_daily.get(day, {}).get("subagent", 0)),
            "daily_ns_runs": int(ns_daily.get(day, {}).get("runs", 0)),
            "daily_ns_workers_ok": int(ns_daily.get(day, {}).get("workers_ok", 0)),
            "daily_rsi_waves": int(rsi_daily.get(day, 0)),
            "daily_colab_jobs": int(colab_daily_jobs.get(day, 0)),
            "daily_colab_cu_burn": round(float(colab_daily_cu.get(day, 0.0)), 4),
            "active_compiled_routes_snapshot": active_routes if day == "2026-12-17" else None,
        })

    records.sort(key=lambda r: (r["record_kind"], r["utc"], r["job_hash"] or ""))
    for i, rec in enumerate(records, 1):
        rec["record_id"] = f"s06_{i:06d}"
    return records


def write_dataset_manifest(
    dataset_root: pathlib.Path,
    split_counts: dict[str, int],
    salt_fingerprint: str,
) -> dict[str, Any]:
    """Generate DATASET_MANIFEST.json with SHA-256 of every public dataset artifact."""
    files_meta: dict[str, dict[str, Any]] = {}
    tracked_patterns = [
        "data/*.jsonl",
        "data/*.json",
        "docs/*.md",
        "docs/*.json",
        "schemas/*.schema.json",
        "scripts/*.py",
        "tests/*.py",
    ]
    tracked_files: list[pathlib.Path] = []
    for pat in tracked_patterns:
        tracked_files.extend(sorted(dataset_root.glob(pat)))
    for extra in (
        "README.md",
        "LICENSE",
        "LICENSE-DATA",
        "LICENSE-CODE",
        "CITATION.cff",
        "pyproject.toml",
        "PUBLICATION_PLAYBOOK_RU.md",
    ):
        ep = dataset_root / extra
        if ep.exists():
            tracked_files.append(ep)

    for fp in sorted(set(tracked_files), key=lambda p: str(p.relative_to(dataset_root)).replace("\\", "/")):
        rel = str(fp.relative_to(dataset_root)).replace("\\", "/")
        entry: dict[str, Any] = {
            "bytes": fp.stat().st_size,
            "sha256": _sha256_file(fp),
        }
        if fp.name in split_counts:
            entry["rows"] = split_counts[fp.name]
        files_meta[rel] = entry

    manifest = {
        "schema": "agentops-10d.manifest.v1",
        "dataset_name": "AgentOps-10D",
        "version": DATASET_VERSION,
        "window_utc": {"start": WINDOW_START_UTC, "end": WINDOW_END_UTC, "days": 10},
        "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pseudonymization": {
            "algorithm": "HMAC-SHA256-domain-separated",
            "salt_commitment_sha256_16": salt_fingerprint,
            "salt_published": False,
        },
        "license_data": "CC-BY-4.0",
        "license_code": "Apache-2.0",
        "total_rows_across_6_splits": sum(split_counts.values()),
        "split_row_counts": split_counts,
        "files": files_meta,
    }
    out_path = dataset_root / "DATASET_MANIFEST.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n")
    return manifest


def build_all(
    repo_root: pathlib.Path,
    dataset_root: pathlib.Path,
    *,
    home_dir: pathlib.Path | None = None,
    salt_hex: str | None = None,
    denylist_path: pathlib.Path | None = None,
    session_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run full 6-split extraction, anonymization, and manifest build."""
    private_config = load_private_denylist(denylist_path)
    home = home_dir or pathlib.Path.home()
    salt_bytes = bytes.fromhex(salt_hex) if salt_hex else None
    pseudo = Pseudonymizer(salt_bytes=salt_bytes)
    data_dir = dataset_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    s01, ns_daily = build_split_01_dispatch(
        repo_root,
        home,
        pseudo,
        private_config=private_config,
        session_root=session_root,
    )
    s02, rsi_daily = build_split_02_rsi(repo_root, pseudo)
    s03 = build_split_03_arenas(repo_root, pseudo, private_config=private_config)
    s04 = build_split_04_benchmarks(repo_root, pseudo, private_config=private_config)
    s05 = build_split_05_guardrails(repo_root, pseudo, private_config=private_config)
    s06 = build_split_06_colab_and_ops(
        repo_root,
        home,
        pseudo,
        ns_daily,
        rsi_daily,
        private_config=private_config,
        session_root=session_root,
    )

    splits: list[tuple[str, list[dict[str, Any]]]] = [
        ("01_kahn_swarm_dispatch_traces.jsonl", s01),
        ("02_rsi_convergence_trajectories.jsonl", s02),
        ("03_airlock_llm_arenas.jsonl", s03),
        ("04_mcp_ablation_and_kpn_protocols.jsonl", s04),
        ("05_zero_vram_guardrail_telemetry.jsonl", s05),
        ("06_colab_ml_factory_and_daily_ops.jsonl", s06),
    ]
    counts: dict[str, int] = {}
    for fname, rows in splits:
        _write_jsonl(data_dir / fname, rows)
        counts[fname] = len(rows)

    quota_table = build_quota_companion_table()
    with (data_dir / "01b_quota_boundary_observations.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(quota_table, indent=2, ensure_ascii=True) + "\n")

    # Ensure fresh output directories include canonical schemas so verify_dataset.py works out-of-the-box
    target_schemas = dataset_root / "schemas"
    source_schemas = pathlib.Path(__file__).resolve().parent.parent / "schemas"
    if not target_schemas.exists() and source_schemas.is_dir():
        target_schemas.mkdir(parents=True, exist_ok=True)
        for sp in sorted(source_schemas.glob("*.schema.json")):
            shutil.copy2(sp, target_schemas / sp.name)

    manifest = write_dataset_manifest(dataset_root, counts, pseudo.salt_fingerprint)
    return manifest


def _default_repo_root() -> pathlib.Path:
    """Safely resolve workspace root even when unpacked at shallow directory depth."""
    resolved = pathlib.Path(__file__).resolve()
    return resolved.parents[3] if len(resolved.parents) > 3 else resolved.parents[-1]


def _recount_split_rows_on_disk(dataset_root: pathlib.Path) -> dict[str, int]:
    """Recount actual non-empty JSONL rows on disk so --manifest-only never preserves stale counts."""
    data_dir = dataset_root / "data"
    counts: dict[str, int] = {}
    for p in sorted(data_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8", errors="replace") as f:
            counts[p.name] = sum(1 for line in f if line.strip())
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build AgentOps-10D public scientific dataset.")
    parser.add_argument(
        "--source-root",
        "--repo-root",
        dest="source_root",
        type=pathlib.Path,
        default=_default_repo_root(),
        help="Workspace root containing raw telemetry artifacts.",
    )
    parser.add_argument(
        "--dataset-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Output directory for AgentOps-10D release package.",
    )
    parser.add_argument(
        "--denylist",
        type=pathlib.Path,
        default=None,
        help="Optional local-only private denylist/mapping JSON (or set AGENTOPS_PRIVATE_DENYLIST_PATH).",
    )
    parser.add_argument(
        "--session-root",
        type=pathlib.Path,
        default=None,
        help="Optional root directory containing raw session scratch/transcripts.",
    )
    parser.add_argument(
        "--salt-hex",
        default=None,
        help="Optional hex salt (>=32 hex chars) for deterministic rebuilds (never persisted).",
    )
    parser.add_argument("--manifest-only", action="store_true", help="Refresh DATASET_MANIFEST.json without rebuilding splits.")
    args = parser.parse_args(argv)

    if args.manifest_only:
        existing_m = args.dataset_root / "DATASET_MANIFEST.json"
        if not existing_m.exists():
            raise SystemExit("Cannot run --manifest-only before initial build.")
        old = json.loads(existing_m.read_text(encoding="utf-8"))
        live_counts = _recount_split_rows_on_disk(args.dataset_root)
        manifest = write_dataset_manifest(
            args.dataset_root,
            live_counts,
            old["pseudonymization"]["salt_commitment_sha256_16"],
        )
    else:
        manifest = build_all(
            args.source_root,
            args.dataset_root,
            salt_hex=args.salt_hex,
            denylist_path=args.denylist,
            session_root=args.session_root,
        )

    print(
        f"BUILT AgentOps-10D v{manifest['version']}: "
        f"{manifest['total_rows_across_6_splits']} total rows across 6 splits "
        f"(salt_commit={manifest['pseudonymization']['salt_commitment_sha256_16']})"
    )
    for k, v in manifest["split_row_counts"].items():
        print(f"  {k}: {v} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
