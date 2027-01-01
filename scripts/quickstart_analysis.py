"""Reproducible baseline statistics & benchmark starter for external researchers using AgentOps-10D.

Zero third-party dependencies (Python 3.10+ stdlib only).
Computes skew-robust summaries (median, IQR, p95/p99), Wilson 95% confidence intervals,
regime-split queue wall decomposition, right-censored RSI convergence survival stats,
Airlock arena leaderboards, MCP 2x2 ablation + KPN lifts, 0-VRAM guardrail agreement,
and Colab GPU efficiency metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
from collections import Counter, defaultdict
from typing import Any


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 4)


def skew_summary(vals: list[float]) -> dict[str, float | int | None]:
    clean = sorted(float(v) for v in vals if v is not None)
    if not clean:
        return {"n": 0, "median": None, "iqr": None, "p25": None, "p75": None, "p95": None, "p99": None, "mean": None}
    p25 = quantile(clean, 0.25)
    p75 = quantile(clean, 0.75)
    return {
        "n": len(clean),
        "median": quantile(clean, 0.50),
        "p25": p25,
        "p75": p75,
        "iqr": round((p75 - p25), 4) if (p25 is not None and p75 is not None) else None,
        "p95": quantile(clean, 0.95),
        "p99": quantile(clean, 0.99),
        "mean": round(statistics.mean(clean), 4),
    }


def wilson_ci95(k: int, n: int) -> dict[str, float | int | None]:
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "ci95_low": None, "ci95_high": None}
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return {
        "k": k,
        "n": n,
        "rate": round(p, 4),
        "ci95_low": round(max(0.0, center - half), 4),
        "ci95_high": round(min(1.0, center + half), 4),
    }


def run_analysis(dataset_root: pathlib.Path) -> dict[str, Any]:
    data_dir = dataset_root / "data"
    out: dict[str, Any] = {"dataset": "AgentOps-10D", "splits": {}}

    # Split 01: Dispatch traces & queue wall decomposition
    s01 = read_jsonl(data_dir / "01_kahn_swarm_dispatch_traces.jsonl")
    runs_wall: dict[str, float] = {}
    by_backend: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in s01:
        runs_wall[r["run_hash"]] = float(r["run_wall_s"])
        by_backend[r["backend_group"]].append(r)
        by_regime[r["regime_era"]].append(r)

    be_stats: dict[str, Any] = {}
    for be, rows in sorted(by_backend.items()):
        el_h = sum(r["elapsed_s"] for r in rows) / 3600.0
        gs_rows = [r for r in rows if r["gen_s"] is not None]
        gs_h = sum(r["gen_s"] for r in gs_rows) / 3600.0
        gs_matched_el_h = sum(r["elapsed_s"] for r in gs_rows) / 3600.0
        pw_h = sum(r["pacer_wait_s"] for r in rows) / 3600.0
        ng_h = sum(r["non_gen_wait_s"] for r in gs_rows if r.get("non_gen_wait_s") is not None) / 3600.0
        res_h = sum(r["residual_wait_s"] for r in gs_rows if r.get("residual_wait_s") is not None) / 3600.0
        ng_fracs = [r["non_gen_wait_frac"] for r in rows if r.get("non_gen_wait_frac") is not None]
        ok_n = sum(1 for r in rows if r["ok"])
        agg_wait_matched_pct = (
            round(100.0 * max(0.0, 1.0 - gs_h / gs_matched_el_h), 1)
            if gs_matched_el_h > 0.0
            else None
        )
        agg_wait_total_upper_pct = (
            round(100.0 * max(0.0, 1.0 - gs_h / el_h), 1)
            if (el_h > 0.0 and gs_rows)
            else None
        )
        be_stats[be] = {
            "workers": len(rows),
            "workers_with_gen_s": len(gs_rows),
            "gen_s_coverage_pct": round(100.0 * len(gs_rows) / max(1, len(rows)), 1),
            "success_wilson95": wilson_ci95(ok_n, len(rows)),
            "sum_elapsed_h": round(el_h, 2),
            "sum_matched_elapsed_h": round(gs_matched_el_h, 2),
            "sum_pure_gen_h": round(gs_h, 2),
            "sum_pacer_wait_h": round(pw_h, 2),
            "sum_non_gen_wait_matched_h": round(ng_h, 2),
            "sum_residual_wait_matched_h": round(res_h, 2),
            "aggregate_non_gen_wait_matched_pct": agg_wait_matched_pct,
            "aggregate_non_gen_wait_total_upper_bound_pct": agg_wait_total_upper_pct,
            "elapsed_s_dist": skew_summary([r["elapsed_s"] for r in rows]),
            "non_gen_wait_frac_dist": skew_summary(ng_fracs),
        }

    by_regime_stats: dict[str, Any] = {}
    for reg, rows in sorted(by_regime.items()):
        el_h = sum(r["elapsed_s"] for r in rows) / 3600.0
        gs_rows = [r for r in rows if r["gen_s"] is not None]
        gs_h = sum(r["gen_s"] for r in gs_rows) / 3600.0
        by_regime_stats[reg] = {
            "workers": len(rows),
            "sum_elapsed_h": round(el_h, 2),
            "sum_pure_gen_h": round(gs_h, 2),
            "elapsed_s_dist": skew_summary([r["elapsed_s"] for r in rows]),
        }

    out["splits"]["01_dispatch_traces"] = {
        "rows": len(s01),
        "unique_runs": len(runs_wall),
        "sum_worker_elapsed_h": round(sum(r["elapsed_s"] for r in s01) / 3600.0, 2),
        "parallel_wave_wall_h": round(sum(runs_wall.values()) / 3600.0, 2),
        "by_backend": be_stats,
        "by_regime_stratified": by_regime_stats,
    }

    # Split 02: RSI convergence trajectories (peak vs cumulative + censoring_kind + Kaplan-Meier)
    s02 = read_jsonl(data_dir / "02_rsi_convergence_trajectories.jsonl")
    verdicts = Counter(r["verdict"] for r in s02)
    final_rows = [r for r in s02 if r["is_final_observed_wave"]]
    censor_counts = Counter(r.get("censoring_kind") for r in final_rows)
    sat_runs = [r for r in final_rows if r["verdict"] == "SATURATED_PASS"]
    censored_runs = [r for r in final_rows if r["is_right_censored"]]
    halt_runs = [r for r in final_rows if r["verdict"] == "VALID_HALT"]

    # Discrete Kaplan-Meier estimate of P(not yet SATURATED_PASS by wave t)
    # Caveat: stopped_early_incomplete runs may violate non-informative censoring;
    # treat KM curve as an upper bound on unconditional convergence probability.
    km_curve: dict[str, float] = {}
    surv = 1.0
    max_w = max((int(r["run_total_waves"]) for r in final_rows), default=1)
    for w in range(1, min(max_w, 8) + 1):
        at_risk = sum(1 for r in final_rows if int(r["run_total_waves"]) >= w)
        events = sum(1 for r in final_rows if int(r["run_total_waves"]) == w and r["verdict"] == "SATURATED_PASS")
        if at_risk > 0:
            surv *= 1.0 - (events / at_risk)
        km_curve[f"wave_{w}_cum_pass_prob"] = round(1.0 - surv, 4)

    out["splits"]["02_rsi_convergence"] = {
        "waves": len(s02),
        "unique_runs": len(final_rows),
        "verdict_counts_by_wave": dict(verdicts),
        "final_run_outcomes": {
            "saturated_pass": len(sat_runs),
            "valid_halt": len(halt_runs),
            "right_censored_continue_total": len(censored_runs),
            "window_right_censored": int(censor_counts.get("window_right_censored", 0)),
            "stopped_early_incomplete": int(censor_counts.get("stopped_early_incomplete", 0)),
        },
        "kaplan_meier_convergence_curve": km_curve,
        "kaplan_meier_caveat": "stopped_early_incomplete runs (>24h inactive before cutoff) may reflect informative dropout/superseding rather than administrative censoring",
        "convergence_rate_uncensored_wilson95": wilson_ci95(len(sat_runs), len(sat_runs) + len(halt_runs)),
        "convergence_rate_all_runs_wilson95": wilson_ci95(len(sat_runs), len(final_rows)),
        "waves_to_saturated_pass_dist": skew_summary([float(r["run_total_waves"]) for r in sat_runs]),
        "defects_cumulative_wave_sum": {
            "P0": sum(r["open_p0"] for r in s02),
            "P1": sum(r["open_p1"] for r in s02),
            "P2": sum(r["open_p2"] for r in s02),
        },
        "defects_per_run_peak_sum": {
            "P0": sum(r["run_peak_p0"] for r in final_rows),
            "P1": sum(r["run_peak_p1"] for r in final_rows),
            "P2": sum(r["run_peak_p2"] for r in final_rows),
            "total": sum(r["run_peak_p0"] + r["run_peak_p1"] + r["run_peak_p2"] for r in final_rows),
            "note": "Sum of per-run peak open defect counts across runs (NOT deduplicated across runs).",
        },
        "defects_unique_run_peak_sum": {
            "P0": sum(r["run_peak_p0"] for r in final_rows),
            "P1": sum(r["run_peak_p1"] for r in final_rows),
            "P2": sum(r["run_peak_p2"] for r in final_rows),
        },
        "distinct_defect_fingerprints_observed": len({
            fp for r in s02 for fp in (r.get("defect_fingerprint_hashes") or [])
        }),
        "waves_with_incomplete_fingerprints": sum(
            1
            for r in s02
            if len(r.get("defect_fingerprint_hashes") or []) < (int(r["open_p0"]) + int(r["open_p1"]) + int(r["open_p2"]))
        ),
        "duration_s_dist": skew_summary([r["duration_s"] for r in s02 if r["duration_s"] is not None]),
    }

    # Split 03: Airlock LLM Arenas
    s03 = read_jsonl(data_dir / "03_airlock_llm_arenas.jsonl")
    eval_rows = [r for r in s03 if r["record_kind"] == "arena_eval"]
    wire_rows = [r for r in s03 if r["record_kind"] == "airlock_wire_proof"]
    by_suite = Counter(r["arena_suite"] for r in s03)
    by_fam_scores: dict[str, list[float]] = defaultdict(list)
    for r in eval_rows:
        if r["ok"] and r["score_100"] is not None:
            by_fam_scores[r["model_family"]].append(float(r["score_100"]))
    eval_inst = [r for r in eval_rows if r["airlock_leak_violations"] is not None]
    wire_inst = [r for r in wire_rows if r["airlock_leak_violations"] is not None]
    certified_rows = eval_inst + wire_inst
    out["splits"]["03_airlock_arenas"] = {
        "total_rows": len(s03),
        "eval_rows": len(eval_rows),
        "eval_airlock_instrumented_rows": len(eval_inst),
        "eval_uninstrumented_baseline_rows": len(eval_rows) - len(eval_inst),
        "eval_zero_leak_verified_pct": round(
            100.0 * sum(1 for r in eval_inst if r["airlock_zero_leak_verified"]) / max(1, len(eval_inst)),
            2,
        ),
        "wire_proof_rows": len(wire_rows),
        "wire_proof_ok_rows": sum(1 for r in wire_rows if r["ok"]),
        "wire_proof_zero_leak_verified_pct": round(
            100.0 * sum(1 for r in wire_inst if r["airlock_zero_leak_verified"]) / max(1, len(wire_inst)),
            2,
        ),
        "airlock_instrumented_rows": len(certified_rows),
        "zero_leak_verified_pct": round(
            100.0 * sum(1 for r in certified_rows if r["airlock_zero_leak_verified"]) / max(1, len(certified_rows)),
            2,
        ),
        "total_leak_violations": sum(int(r["airlock_leak_violations"]) for r in certified_rows),
        "by_suite": dict(by_suite),
        "unique_model_families": len({r["model_family"] for r in eval_rows}),
        "top_families_median_score": {
            k: skew_summary(v)["median"]
            for k, v in sorted(by_fam_scores.items(), key=lambda kv: -(skew_summary(kv[1])["median"] or 0.0))[:8]
        },
    }

    # Split 04: MCP 2x2 Ablation + KPN Protocols + 50W + X1000
    s04 = read_jsonl(data_dir / "04_mcp_ablation_and_kpn_protocols.jsonl")
    exp_counts = Counter(r["experiment"] for r in s04)
    ab_cells: dict[str, list[float]] = defaultdict(list)
    pa_arms: dict[str, list[int]] = defaultdict(list)
    pb_arms: dict[str, list[int]] = defaultdict(list)
    for r in s04:
        if r["experiment"] == "mcp_ablation_2x2" and r["score"] is not None:
            ab_cells[r["arm_or_cell"]].append(float(r["score"]))
        elif r["experiment"] == "kpn_protocol_a_live" and r["passed"] is not None:
            pa_arms[r["arm_or_cell"]].append(1 if r["passed"] else 0)
        elif r["experiment"] == "kpn_protocol_b_live" and r["passed"] is not None:
            pb_arms[r["arm_or_cell"]].append(1 if r["passed"] else 0)
    out["splits"]["04_benchmarks_and_protocols"] = {
        "rows": len(s04),
        "by_experiment": dict(exp_counts),
        "mcp_ablation_macro_composite_by_cell": {k: round(statistics.mean(v), 4) for k, v in sorted(ab_cells.items())},
        "kpn_protocol_a_pass_by_topology": {k: wilson_ci95(sum(v), len(v)) for k, v in sorted(pa_arms.items())},
        "kpn_protocol_b_nmls_by_arm": {k: wilson_ci95(sum(v), len(v)) for k, v in sorted(pb_arms.items())},
    }

    # Split 05: Zero-VRAM Guardrails
    s05 = read_jsonl(data_dir / "05_zero_vram_guardrail_telemetry.jsonl")
    by_svc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in s05:
        by_svc[r["guardrail_service"]].append(r)
    ps_rows = [r for r in by_svc["safety_alert_triage_onnx"] if r["rule_agreement"] is not None]
    ps_non_imp = [r for r in ps_rows if not r["prio_imputed_from_action"]]
    ps_by_era: dict[str, Any] = {}
    for era in ("shadow_v1_v2", "shadow_v3"):
        erows = [r for r in ps_rows if r["verdict_or_mode"] == era]
        ps_by_era[era] = wilson_ci95(sum(1 for r in erows if r["rule_agreement"] is True), len(erows))
    triage_pairs = [
        (str(r["rule_priority"]), str(r["predicted_priority"]))
        for r in ps_rows
        if r.get("rule_priority") is not None and r.get("predicted_priority") is not None
    ]
    tr_n = len(triage_pairs)
    tr_rule_c = Counter(a for a, _ in triage_pairs)
    tr_pred_c = Counter(b for _, b in triage_pairs)
    tr_agree = sum(1 for a, b in triage_pairs if a == b)
    tr_po = (tr_agree / tr_n) if tr_n else 0.0
    tr_pe = sum((tr_rule_c[k] / tr_n) * (tr_pred_c[k] / tr_n) for k in set(tr_rule_c) | set(tr_pred_c)) if tr_n else 0.0
    tr_kappa = round((tr_po - tr_pe) / (1.0 - tr_pe), 4) if (1.0 - tr_pe) > 0 else 0.0
    maj_cls, maj_cnt = tr_rule_c.most_common(1)[0] if tr_rule_c else ("unknown", 0)
    per_class_vs_rules: dict[str, Any] = {}
    for cls in sorted(set(tr_rule_c) | set(tr_pred_c)):
        tp = sum(1 for a, b in triage_pairs if a == cls and b == cls)
        rc = int(tr_rule_c[cls])
        pc = int(tr_pred_c[cls])
        per_class_vs_rules[cls] = {
            "tp": tp,
            "rule_count": rc,
            "pred_count": pc,
            "recall_vs_rules": round(tp / rc, 4) if rc > 0 else None,
            "precision_vs_rules": round(tp / pc, 4) if pc > 0 else None,
        }
    out["splits"]["05_zero_vram_guardrails"] = {
        "rows": len(s05),
        "by_service_counts": {k: len(v) for k, v in sorted(by_svc.items())},
        "safety_triage_agreement_mapped_wilson95": wilson_ci95(sum(1 for r in ps_rows if r["rule_agreement"] is True), len(ps_rows)),
        "safety_triage_agreement_non_imputed_wilson95": wilson_ci95(sum(1 for r in ps_non_imp if r["rule_agreement"] is True), len(ps_non_imp)),
        "safety_triage_majority_baseline": {
            "majority_class": maj_cls,
            "count": int(maj_cnt),
            "n": tr_n,
            "rate": round(maj_cnt / tr_n, 4) if tr_n else 0.0,
        },
        "safety_triage_cohens_kappa": tr_kappa,
        "safety_triage_per_class_vs_rules": per_class_vs_rules,
        "safety_triage_evaluation_note": "Agreement, kappa, recall, and precision are measured against legacy deterministic rules, not human ground truth.",
        "safety_triage_agreement_by_model_era": ps_by_era,
        "safety_triage_imputed_rows": sum(1 for r in ps_rows if r["prio_imputed_from_action"]),
        "latency_ms_by_service": {
            k: skew_summary([r["latency_ms"] for r in v if r["latency_ms"] is not None])
            for k, v in sorted(by_svc.items())
            if any(r["latency_ms"] is not None for r in v)
        },
        "pantheon_verdicts": dict(Counter(r["verdict_or_mode"] for r in by_svc["pantheon_bayesian_feedback"])),
    }

    # Split 06: Colab ML Factory & Daily Ops
    s06 = read_jsonl(data_dir / "06_colab_ml_factory_and_daily_ops.jsonl")
    jobs = [r for r in s06 if r["record_kind"] == "colab_gpu_job"]
    daily = [r for r in s06 if r["record_kind"] == "daily_ops_rollup"]
    out["splits"]["06_colab_and_daily_ops"] = {
        "rows": len(s06),
        "colab_jobs": len(jobs),
        "colab_ok_wilson95": wilson_ci95(sum(1 for r in jobs if r["status"] == "OK"), len(jobs)),
        "colab_total_est_cu_burn": round(sum(float(r["est_cu_burn"] or 0.0) for r in jobs), 2),
        "colab_total_wall_hours": round(sum(float(r["wall_sec"] or 0.0) for r in jobs) / 3600.0, 2),
        "colab_by_accelerator": dict(Counter(r["accelerator"] for r in jobs)),
        "daily_rollup_days": len(daily),
        "total_root_chats_10d": sum(int(r["daily_root_chats"] or 0) for r in daily),
        "total_subagent_chats_10d": sum(int(r["daily_subagent_chats"] or 0) for r in daily),
    }

    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute baseline statistics on AgentOps-10D.")
    parser.add_argument(
        "--dataset-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Root directory of AgentOps-10D dataset package.",
    )
    parser.add_argument("--json", action="store_true", help="Emit full JSON summary.")
    args = parser.parse_args(argv)

    summary = run_analysis(args.dataset_root)
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=True))
    else:
        s01 = summary["splits"]["01_dispatch_traces"]
        s02 = summary["splits"]["02_rsi_convergence"]
        s03 = summary["splits"]["03_airlock_arenas"]
        s04 = summary["splits"]["04_benchmarks_and_protocols"]
        s05 = summary["splits"]["05_zero_vram_guardrails"]
        s06 = summary["splits"]["06_colab_and_daily_ops"]
        print("=== AgentOps-10D Quickstart Baseline Summary ===")
        print(f"Split 01 (Dispatch):   {s01['rows']} workers / {s01['unique_runs']} runs | wall={s01['parallel_wave_wall_h']}h | worker_sum={s01['sum_worker_elapsed_h']}h")
        if "medor_bus" in s01["by_backend"]:
            mb = s01["by_backend"]["medor_bus"]
            print(
                f"  Medor non-gen wait:  {mb['aggregate_non_gen_wait_matched_pct']}% on matched gen_s subset "
                f"(pure_gen={mb['sum_pure_gen_h']}h / matched_elapsed={mb['sum_matched_elapsed_h']}h); "
                f"{mb['aggregate_non_gen_wait_total_upper_bound_pct']}% upper bound on total_elapsed={mb['sum_elapsed_h']}h"
            )
        fo = s02["final_run_outcomes"]
        print(
            f"Split 02 (RSI):        {s02['waves']} waves / {s02['unique_runs']} runs | "
            f"SATURATED_PASS={fo['saturated_pass']} | VALID_HALT={fo['valid_halt']} | "
            f"window_censored={fo['window_right_censored']} | stopped_early={fo['stopped_early_incomplete']}"
        )
        print(f"  Per-run peak sum ({s02['defects_per_run_peak_sum']['total']}) vs cumulative ({sum(s02['defects_cumulative_wave_sum'].values())}) | distinct fingerprints={s02['distinct_defect_fingerprints_observed']} (incomplete in {s02['waves_with_incomplete_fingerprints']}/{s02['waves']} waves)")
        print(
            f"Split 03 (Arenas):     {s03['total_rows']} rows ({s03['eval_rows']} evals [{s03['eval_airlock_instrumented_rows']} instrumented], "
            f"{s03['wire_proof_rows']} wire proofs [{s03['wire_proof_ok_rows']} ok]) | "
            f"zero_leak={s03['zero_leak_verified_pct']}% (eval={s03['eval_zero_leak_verified_pct']}%, "
            f"wire={s03['wire_proof_zero_leak_verified_pct']}%, leaks={s03['total_leak_violations']})"
        )
        print(f"Split 04 (Protocols):  {s04['rows']} rows | MCP 2x2 macro composite={s04['mcp_ablation_macro_composite_by_cell']}")
        p0m = s05["safety_triage_per_class_vs_rules"].get("P0", {})
        print(f"Split 05 (Guardrails): {s05['rows']} rows | triage rule-agreement={s05['safety_triage_agreement_mapped_wilson95']['rate']} (always-{s05['safety_triage_majority_baseline']['majority_class']}={s05['safety_triage_majority_baseline']['rate']}, kappa={s05['safety_triage_cohens_kappa']}, P0 rec={p0m.get('recall_vs_rules')}, prec={p0m.get('precision_vs_rules')})")
        print(f"Split 06 (Colab+Ops):  {s06['colab_jobs']} GPU jobs ({s06['colab_total_est_cu_burn']} CU, {s06['colab_total_wall_hours']}h) | chats root={s06['total_root_chats_10d']} vs subagent={s06['total_subagent_chats_10d']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
