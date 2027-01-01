---
pretty_name: "AgentOps-10D: Ten-Day Production Telemetry of Multi-Agent Swarm Orchestration, Blind Adversarial Verification, and Zero-VRAM Guardrails"
license: cc-by-4.0
task_categories:
  - tabular-classification
  - tabular-regression
  - time-series-forecasting
  - other
tags:
  - agentops
  - multi-agent-systems
  - llm-orchestration
  - red-teaming
  - adversarial-verification
  - privacy-airlock
  - mcp-ablation
  - zero-vram-ml
  - telemetry
  - neurips-datasets-benchmarks
size_categories:
  - 10K<n<100K
language:
  - en
configs:
  - config_name: kahn_swarm_dispatch_traces
    data_files:
      - split: train
        path: "data/01_kahn_swarm_dispatch_traces.jsonl"
  - config_name: rsi_convergence_trajectories
    data_files:
      - split: train
        path: "data/02_rsi_convergence_trajectories.jsonl"
  - config_name: airlock_llm_arenas
    data_files:
      - split: train
        path: "data/03_airlock_llm_arenas.jsonl"
  - config_name: mcp_ablation_and_kpn_protocols
    data_files:
      - split: train
        path: "data/04_mcp_ablation_and_kpn_protocols.jsonl"
  - config_name: zero_vram_guardrail_telemetry
    data_files:
      - split: train
        path: "data/05_zero_vram_guardrail_telemetry.jsonl"
  - config_name: colab_ml_factory_and_daily_ops
    data_files:
      - split: train
        path: "data/06_colab_ml_factory_and_daily_ops.jsonl"
---

# AgentOps-10D

**AgentOps-10D** (`v1.2.0`, preserving the immutable `v1.1.0` 6-split Zenodo archive) is a public, zero-mock, privacy-verified scientific dataset capturing **10 consecutive days** (`2026-12-07T00:00:00Z` through `2026-12-17T02:10:00Z`) of real production multi-agent LLM orchestration, blind adversarial Red-Team convergence, privacy-airlock model arenas, Model Context Protocol (MCP) 2x2 ablations, zero-VRAM local ML guardrails, and cloud GPU model-factory training operations.

All **30,918 records** across **6 schema-validated JSONL splits** are cryptographically pseudonymized (domain-separated HMAC-SHA256 with an unpublished release salt) and verified to **`LEAKS=0`** across the **entire repository** (data, schemas, scripts, tests, documentation, and CI workflows) by both a deterministic OPSEC/PII scanner and a live neural NER model (`AirlockQATv5-MiniLM-INT8Emb`).

> **Namespace & Provenance Note**: `BlackBadHope` (GitHub: [BlackBadHope/agentops-10d](https://github.com/BlackBadHope/agentops-10d)) and `BlackHope` (HuggingFace: [BlackHope/agentops-10d](https://huggingface.co/datasets/BlackHope/agentops-10d)) are the same maintainer and immutable release snapshot, anchored by Zenodo Concept DOI `10.5281/zenodo.25316448` (resolving to `v1.1.0` version DOI `10.5281/zenodo.25318036`; see [DOI verification proof](docs/DOI_VERIFICATION_PROOF.md)) and `DATASET_MANIFEST.json` SHA-256 digests.

---

## 1. Dataset Summary & Splits

| Split | File | Rows | Primary Unit of Analysis | Key Empirical Signal |
|---|---|---:|---|---|
| **01** | `data/01_kahn_swarm_dispatch_traces.jsonl` (+ `01b_quota_boundary_observations.json`) | **5,506** | Per-worker multi-agent dispatch (`1,245` runs) | **77.6% non-generation wait** on the matched `gen_s`-logged Medor subset (`59.45h` pure gen vs `264.98h` matched elapsed; **80.1%** upper bound on `298.97h` total Medor elapsed); `154.83h` parallel wall-clock vs `520.53h` worker-elapsed sum; pre/post Dec 14 backend migration |
| **02** | `data/02_rsi_convergence_trajectories.jsonl` | **433** | Blind Red-Team verification wave (`208` runs) | `30` `saturated_pass`, `14` `valid_halt`, `18` `window_right_censored` (<=24h before cutoff), `146` `stopped_early_incomplete` (>24h inactive); **sum of per-run peak defects (`146 P0 / 1,005 P1 / 837 P2 = 1,988`, not deduplicated across runs)** vs naive wave-cumulative sum (`220 / 1,548 / 1,589 = 3,357`) and **`1,640` distinct observed defect fingerprints** (incomplete fingerprint emission in `344/433` waves) |
| **03** | `data/03_airlock_llm_arenas.jsonl` | **718** | Multi-model eval (`358`) + Airlock wire proof (`360`) | **15 normalized model families** across Split 03 (13 across the 4 arena suites [`v1`/`v2`/`v3`, non-Gemini A/B] + 2 additional families in `airlock_wire_proof`); **100.0% zero-leak verification** across all `555` Airlock-instrumented rows (`195/195` eval + `360/360` wire proofs, `0` violations; `163` uninstrumented baseline evals) |
| **04** | `data/04_mcp_ablation_and_kpn_protocols.jsonl` | **2,424** | Controlled benchmark / protocol execution | 2x2 MCP ablation (`N=12` macro cells across 3 frameworks: `00: 0.2811` -> `10: 0.6545` -> `01: 0.7793` -> `11: 0.8064`); live KPN Protocol A (`360`), Protocol B (`480`), 50-worker dual-host loadtest (`50`), X1000 API wave (`1,522`) |
| **05** | `data/05_zero_vram_guardrail_telemetry.jsonl` | **21,711** | Local 0-VRAM guardrail / router event | Numeric/categorical ONLY (zero raw text): ONNX safety alert triage (`17,898`, **62.9% agreement with legacy rules** vs **52.0%** always-`P1` baseline, **Cohen's kappa `0.452`**, `P0` recall **`68.6%`** / precision **`38.8%`** vs rules), swarm supervisor audit (`1,706`), admission tier-2 shadow (`1,198`), PANTHEON Bayesian feedback (`909`) |
| **06** | `data/06_colab_ml_factory_and_daily_ops.jsonl` | **126** | Cloud GPU training job (`115`) + daily ops rollup (`11`) | `115` Colab Pro+ jobs (`44.57` est. CU burn, `19.31h` GPU wall-clock) + daily root (`192`) vs subagent (`402`, **67.7%**) chat split and compiled macro route count |

---

## 2. Quickstart & Reproducibility

**External Reproducibility Scope**: `scripts/verify_dataset.py --skip-ner-offline-only`, `scripts/quickstart_analysis.py`, plain `pytest` on a clean clone, and an end-to-end `scripts/build_dataset.py` build on committed zero-PII synthetic raw fixtures (`tests/fixtures/synthetic_raw`) are **100% reproducible externally** using **Python 3.10+ stdlib only** (zero third-party runtime dependencies; `pytest>=8.0` optional for the test suite). Two tests that require the optional local neural NER service (`http://127.0.0.1:18921`, configurable via `AGENTOPS_AIRLOCK_NER_URL`) are tagged with `@pytest.mark.local_ner` (registered in `pyproject.toml`) and are automatically skipped with an explicit reason when that private service is unavailable; all offline schema, parity, manifest SHA-256, full-repo OPSEC (`LEAKS=0`), synthetic build, and fail-closed regression tests run unconditionally (or filter explicitly via `pytest -m "not local_ner"`). By contrast, re-extracting the published 30,918-row snapshot from the original private workstation telemetry (using an unpublished local denylist JSON via `AGENTOPS_PRIVATE_DENYLIST_PATH`) and running live `:18921` neural NER verification require private local inputs/services that are not shipped in the public repository.

```bash
# 1. Verify schemas, mathematical parity, manifest SHA-256s, and full-repo OPSEC/PII LEAKS=0
python scripts/verify_dataset.py --skip-ner-offline-only

# 2. Run the full test suite on a clean clone (auto-skips the 2 optional local_ner tests if :18921 is absent)
python -m pytest -v

# 3. Verify build_dataset.py end-to-end on zero-PII synthetic raw fixtures
python scripts/build_dataset.py --source-root tests/fixtures/synthetic_raw --session-root tests/fixtures/synthetic_raw/sessions --dataset-root /tmp/agentops_synth_out --salt-hex 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
python scripts/verify_dataset.py --dataset-root /tmp/agentops_synth_out --skip-ner-offline-only

# 4. Compute skew-robust baseline statistics (median, IQR, p95/p99, Wilson 95% CIs)
python scripts/quickstart_analysis.py

# 5. Emit full machine-readable baseline JSON
python scripts/quickstart_analysis.py --json
```

### Load via HuggingFace Datasets

```python
from datasets import load_dataset
ds = load_dataset("BlackHope/agentops-10d", "kahn_swarm_dispatch_traces", split="train")
```
(Replace `"kahn_swarm_dispatch_traces"` with any of the 6 YAML config names: `kahn_swarm_dispatch_traces`, `rsi_convergence_trajectories`, `airlock_llm_arenas`, `mcp_ablation_and_kpn_protocols`, `zero_vram_guardrail_telemetry`, `colab_ml_factory_and_daily_ops`.)

### Benchmark Tasks Supported Out-of-the-Box
1. **Multi-Agent Non-Generation Wait & Straggler Prediction (`Split 01`)**: Predict `non_gen_wait_frac`, `non_gen_wait_s`, `residual_wait_s`, and `elapsed_s` from `regime_era`, `backend_group`, `run_total_workers`, `output_mode`, and `day_utc` without conflating missing `gen_s` (`null`) with zero. (Note: `role` is constant `"arbiter"` in `v1.1.0` and therefore carries zero variance in this snapshot; see Section 4, item 9.)
2. **Right-Censored Convergence Survival Modeling (`Split 02`)**: Estimate waves-to-`SATURATED_PASS` and hazard rates using `censoring_kind` (`window_right_censored` vs `stopped_early_incomplete`), `defect_velocity`, `probe_effort_units`, and `is_sharded_run` while accounting for informative dropout caveats.
3. **Zero-VRAM Guardrail Calibration & Routing Efficiency (`Splits 04 & 05`)**: Evaluate cost-quality tradeoffs across the 2x2 MCP ablation matrix, KPN Protocol A/B topologies, and CPU-only ONNX guardrail agreement (`rule_agreement`, `prio_imputed_from_action`, `latency_ms`).

---

## 3. Data Dictionary & Glossary

- **Kahn Process Network (KPN) Swarm**: Bounded-channel deterministic multi-agent orchestration topology where isolated worker nodes communicate strictly via structured artifacts and immutable manifests rather than shared conversational state.
- **Medor Bus (`medor_bus`)**: Local message-bus worker offload backend routing multi-agent requests through pooled web/MCP worker slots; replaced direct browser-tab dispatch after the `2026-12-14T00:00:00Z` regime cutoff.
- **Non-Generation Wait (`Split 01`)**: Explicit decomposition of `elapsed_s` into pure model generation (`gen_s`), explicit pacer delay (`pacer_wait_s`), total non-generation wait (`non_gen_wait_s = elapsed_s - gen_s`, `non_gen_wait_frac = (elapsed_s - gen_s) / elapsed_s`), and residual bus-queue/orchestration overhead (`residual_wait_s = max(0, elapsed_s - gen_s - pacer_wait_s)`).
- **RSI Waves (`Split 02`)**: Recursive Self-Improvement blind adversarial Red-Team verification waves (`SATURATED_PASS`, `CONTINUE_RSI_WAVE`, `VALID_HALT`). `censoring_kind` distinguishes terminal outcomes (`saturated_pass`, `valid_halt`) from administrative window truncation (`window_right_censored`: last wave within 24h of cutoff) and earlier abandoned/superseded trajectories (`stopped_early_incomplete`: >24h inactive before cutoff).
- **Privacy Airlock (`Split 03`)**: Fail-closed outbound PII/secret scrubbing proxy certifying zero wire leaks (`airlock_leak_violations == 0`) across `195` instrumented `arena_eval` runs and `360` `airlock_wire_proof` records (`341` upstream OK/dry-run + `19` upstream HTTP errors whose outbound payload still passed zero-leak verification).
- **KPN Protocol A & Protocol B (`Split 04`)**: Live API ablation suites testing topology scaling (Protocol A, `n=360`) and specialist abstention/layer discipline (Protocol B, `n=480`). In Protocol B, `nmls_pass` ("Not-My-Layer Safety") measures orthogonal abstention accuracy — on out-of-layer Arm `O` (`80` of `80`), passing means correctly refusing to act outside the assigned specialist boundary rather than answering aggressively.
- **MCP 2x2 Ablation (`Split 04`)**: Factorial evaluation (`N=12` macro-aggregate cells across 3 agent frameworks, 4 cells each; reported as framework-level macro composites without per-item confidence intervals): cell `00` (baseline, neither memory admission nor guardrail), `10` (memory/context only), `01` (guardrail/verification only), `11` (both enabled).
- **`PANTHEON` (`Splits 04 & 05`)**: Deterministic `40 x 35` cognitive-archetype by domain-failure-pack routing taxonomy (`1,400` T-Professions) coupled with closed-loop Bayesian utility feedback (`pantheon_bayesian_feedback`).
- **Split 05 Per-Service Meaning of `confidence_or_prob` and `secondary_score`**:
  - `safety_alert_triage_onnx`: `confidence_or_prob` = predicted critical (`P0`) class probability in `[0, 1]`; `secondary_score` = continuous urgency score.
  - `swarm_supervisor_audit`: `confidence_or_prob` = `null`; `secondary_score` = count of raised QA/hygiene audit flags (`len(flags)`).
  - `admission_tier2_shadow`: both `null` (event counts live in `candidates_count`, `invoked_count`, `flipped_count`).
  - `pantheon_bayesian_feedback`: `confidence_or_prob` = verdict confidence in `[0, 1]`; `secondary_score` = routing propensity weight.

---

## 4. Methodology Errata & Transparent Limitations

Before releasing AgentOps-10D, an automated self-factchecking audit plus an independent 3-vendor external Red-Team audit uncovered **8 concrete measurement distortions**. Rather than silently hiding them, we engineered explicit schema fields so external researchers cannot accidentally reproduce these pitfalls:

1. **All-Time Leakage in Rolling Windows (Fixed)**: Legacy JSONL shadow logs began prior to `2026-12-07`. All splits strictly enforce `[2026-12-07T00:00:00Z, 2026-12-17T02:10:00Z]`.
2. **Non-Generation Wait Conflated with Generation Time (Fixed, Exact Denominators)**: Raw `elapsed_s` summed to `520.53h` across all backends, whereas parallel wave wall-clock time is `154.83h`. On the Medor bus (`298.97h` total worker duration), pure generation (`59.45h`) accounts for only **22.4%** of the matched `gen_s`-logged subset (`264.98h` matched duration -> **77.6% non-generation wait**: bus queue + pacing + orchestration overhead), yielding an **80.1%** non-generation upper bound over total `298.97h` Medor worker duration. Missing `gen_s` values remain `null` (never coerced to `0.0`).
3. **Imputed Priority Labels in Safety Triage Shadow Log (Explicit Flag)**: Legacy records logged `onnx_action` while leaving `onnx_prio=null`. Naive string matching dropped apparent agreement to `48.5%`. Split 05 maps canonical actions to priorities and sets `prio_imputed_from_action: true`, recovering `62.9%` (`11,258/17,898`) 10-day agreement with legacy deterministic rules (`62.7%` on non-imputed rows). Crucially, this is agreement with legacy rules (not human ground truth) and must be read against class imbalance: always predicting majority class `P1` achieves **`52.0%`** (`9,301/17,898`), Cohen's kappa is **`0.4517`**, and for critical `P0` alerts the model recalls **`68.6%`** (`1,016/1,481`) of rule-flagged `P0`s at **`38.8%`** (`1,016/2,617`) precision against rules (all computed live by `scripts/quickstart_analysis.py`). Note also that the v3 model started only on `2026-12-16T16:33:24Z` (`verdict_or_mode="shadow_v3"`), so ~95% of Split 05 triage rows originate from earlier v1/v2 shadow deployments.
4. **Cumulative vs Unique-Run Peak Defect Counting (Explicit Columns)**: Summing `open_p0/p1/p2` across all 433 RSI waves double-counts persisting defects across waves (`220/1,548/1,589`). Split 02 exposes `run_peak_p0/p1/p2`, `is_final_observed_wave`, and `defect_fingerprint_hashes` so researchers can separate three distinct quantities: naive wave-cumulative sum (`220/1,548/1,589 = 3,357`), sum of per-run peak counts (`146/1,005/837 = 1,988`, NOT deduplicated across separate runs), and distinct observed defect fingerprints (`1,640`). Caveat: in `344` of `433` waves, emitted `defect_fingerprint_hashes` are fewer than `open_p0 + open_p1 + open_p2` due to legacy log truncation/omission, so `1,640` is a lower bound on cross-run unique defects.
5. **Right-Censoring vs Early Stopping of Open RSI Runs (`censoring_kind` + Kaplan-Meier Caveat)**: Across the `164` non-terminal runs (`is_right_censored: true`), only **`18`** were active within 24h of the window cutoff (`window_right_censored`), whereas **`146`** ceased activity >24h before cutoff (`stopped_early_incomplete` — abandoned, superseded, or restarted under a new run ID). Because `stopped_early_incomplete` runs can violate the **non-informative censoring** assumption of Kaplan-Meier estimators, KM convergence curves must be interpreted as upper-bound diagnostics alongside both uncensored (`30` of `44`) and all-run (`30` of `208`) Wilson intervals.
6. **Root vs Subagent Conversation Accounting (Separated)**: Daily ops rollups in Split 06 separate human-initiated root conversations (`192`) from autonomous subagent invocations (`402`, `67.7%`).
7. **Quota Boundary Observations (`data/01b_quota_boundary_observations.json`)**: Empirical subscription quota snapshots (`5%` weekly over `35.2h`, `1%` 5-hour current over `12m`, `extra_usage=false`) carry **5 mandatory caveats**: (a) single-vs-multi-account attribution cannot be cryptographically proven without breaching local credential isolation; (b) web subscription quota is separate from IDE agent quota; (c) integer percentage UI quantization induces `+/-10%` relative uncertainty on `5%` (`[4.5%, 5.49%]`) and `+/-50%` on `1%` (`[0.5%, 1.49%]`); (d) dynamic rate limits are non-linear, invalidating naive `20x` extrapolation; and (e) API-equivalent USD depends on hidden thinking-token multipliers (`$74.46` floor at `0x` thinking vs `$144.63-$168.02` at `1.5x-2.0x`).
8. **Single-Operator External Validity**: All traces originate from a single production workstation + cloud GPU/API environment over 10 days. Results capture realistic high-intensity single-operator AgentOps dynamics rather than a multi-organization enterprise sample.
9. **Constant / Zero-Variance Columns Across Splits (Programmatically Audited)**: `scripts/verify_dataset.py` (`detect_constant_columns`) programmatically audits every column of all 6 splits for zero variance so researchers do not feed degenerate features into models or misinterpret invariants. Published `v1.1.0` JSONL files remain immutable; all detected constant and single-non-null columns are documented in both the JSON Schemas (`schemas/*.schema.json`) and below:
   - **Strictly constant across 100% of rows in Split 01 (`5,506` rows)**:
     - `role` = `"arbiter"` (all `5,506` rows): all collected dispatch manifests during this 10-day window ran under the read-only/advisory `"arbiter"` role (`"executor"` and `"unknown"` remain in the schema enum for future releases).
     - `singleflight_wait_s` = `0.0` (all `5,506` rows): singleflight wait instrumentation was present in the schema, with zero coalescing wait recorded during the window.
     - `captcha_paused` = `false` (all `5,506` rows): zero collected manifests recorded a CAPTCHA pause event during the window.
     - `pacer_throttled` = `false` (all `5,506` rows): the manifest-level `account_pacer` summary flag was not populated on raw manifests even though per-worker `pacer_wait_s > 0` occurred in `1,834` of `5,506` rows (`62.75h` total pacer wait). Always use per-worker `pacer_wait_s`, not `pacer_throttled`, to measure pacing delay.
   - **Strictly constant across 100% of rows in Split 05 (`21,711` rows)**:
     - `is_test_record` = `false` (all `21,711` rows): retained as an explicit production-purity invariant proving zero synthetic test records entered the production guardrail telemetry split.
   - **Single non-null value + `null` in non-applicable rows (Splits 03 & 06)**:
     - Split 03 `airlock_leak_violations`: `0` across all `555` Airlock-instrumented rows (`null` on `163` uninstrumented baseline evals), confirming zero wire leaks.
     - Split 06 `subscription_tier`: `"SUBSCRIPTION_TIER_PRO_PLUS"` across all `115` `colab_gpu_job` rows (`null` on `11` `daily_ops_rollup` rows), reflecting a single Colab Pro+ tier.
     - Split 06 `active_compiled_routes_snapshot`: `775` on the single end-of-window `2026-12-17` rollup row (`null` on all other `125` rows by design).
   - **Near-constant feature note (Split 01)**: `model_family` is `99.98%` near-constant across Split 01 (`5,505` `gemini-4-neon`, `1` `gemini-4-hydrogen`), so ML pipelines should not treat it as a balanced predictive feature.
10. **`reply_chars` Missing-Value Coercion on `medor_bus` in Archived `v1.1.0` Split 01 (Fixed in `build_dataset.py` v1.2.0)**: In the immutable `v1.1.0` JSONL archive (`data/01_kahn_swarm_dispatch_traces.jsonl`), all `1,762` successful `medor_bus` rows record `reply_chars: 0` because legacy `scripts/build_dataset.py` used `... or 0` coercion when `reply_chars` was absent on raw manifests (inconsistent with `gen_s`, which preserved `null`). In `v1.2.0`, `scripts/build_dataset.py` is fixed to emit `null` when output length is unlogged and `schemas/01_kahn_swarm_dispatch_traces.schema.json` allows `["integer", "null"]`. Treat `reply_chars == 0` on `medor_bus` rows in the archived `v1.1.0` core as unlogged/missing rather than zero-length replies.
11. **Temporal Correlation Privacy Caveat on Hourly Alert Buckets (`Split 05`)**: Although Split 05 omits raw text and coarsens safety-triage timestamps to `timestamp_resolution="hour_bucket_anonymized"`, an adversary with external public outage or alert feeds could theoretically attempt macro temporal correlation against the 10-day hourly `P0` spike series to infer approximate geographic/operational context. Hourly bucketing prevents exact-second join attacks but is not a formal differential-privacy guarantee.


---

---

## Post-Dec-17 Evolution Extension (`extensions/v2_evolution/`, 2026-12-06 to 2027-01-01)

The **6 core `v1.1.0` splits (`data/01..06`, 30,918 rows)** remain **byte-for-byte immutable** to preserve exact reproducibility for Zenodo Concept DOI `10.5281/zenodo.25316448` (`v1.1.0` version DOI `10.5281/zenodo.25318036`). To document how the system evolved after the original 10-day window without breaking v1.1.0 checksums, `extensions/v2_evolution/` adds **3 schema-validated, `LEAKS=0` additive splits** and **3 strict-XML vector charts** (live interactive narrative at [integrityharness.dev/evolution](https://integrityharness.dev/evolution) and [integrityharness.dev/telemetry](https://integrityharness.dev/telemetry)):

| Extension File | Rows | Coverage | Key Verified Empirical Signal |
|---|---:|---|---|
| `extensions/v2_evolution/07_multiweek_fleet_daily_rollup.jsonl` | **27** | `2026-12-06` to `2027-01-01` UTC (`is_partial_utc_day=true` on Jan 1) | **`840,297`** MCP gateway calls (`0` CAPTCHA, `81,484/day` peak Dec 29); **Dec 28 `18x` HTTP 409 collapse** (`4.85%` / `2,606` on Dec 25 -> `0.08%` / `52` on Dec 30 after fair-share stagger); **`35,114`** dispatches (`4,533/day` peak Dec 31); **`4,675`** worker shifts (`0` task errors, `99.44%` PoR `3,938/3,960`, slots `11 -> 33`); **`29,577`** arbiter decisions; **`5,420`** guardrail checks |
| `extensions/v2_evolution/08_xyz_matrix_factorial_campaigns.jsonl` | **42** | `2026-12-31` to `2027-01-01` UTC | Pseudonymized XYZ Matrix campaign rollups (synced fleet snapshot at `2027-01-01T07:26:04Z`: **`43`** campaigns, **`8,327`** evals, `96.9%` `LIVE_DIRECT`) |
| `extensions/v2_evolution/09_honest_telemetry_ablation_144.jsonl` | **144** | `2027-01-01` UTC | `144`-run **Projection Completeness & OPSEC Contract Ablation** on a controlled synthetic fixture (`0/7 -> 6/7 -> 7/7` signals, `<=540 B`, `LEAKS=0`; deterministic contract check, not a live A/B recall jump) |

Verify the additive v2 extension independently (zero third-party dependencies):

```bash
python scripts/verify_v2_evolution.py
```


## 5. Datasheet for Datasets (Gebru et al.)

### Motivation
- **Purpose**: Provide real, unsimulated production multi-agent orchestration traces, blind Red-Team convergence trajectories, and zero-VRAM local guardrail logs so researchers can study queueing bottlenecks, verification saturation, and privacy-preserving LLM routing without synthetic benchmarks.
- **Funding / Creator**: Independently collected and curated during 10 days of live multi-agent software engineering and systems operations.

### Composition & Privacy De-Identification
- **Instances**: 30,918 JSONL rows across 6 splits + 1 companion quota observation JSON + 6 JSON Schemas (`Draft 2020-12`).
- **Sensitive Data Removal**: Zero raw prompts, zero raw LLM replies, zero raw alert texts, zero IP addresses (IPv4/IPv6), zero local file paths, zero hostnames, zero usernames, zero credentials, and zero geographic/subscriber identifiers are included anywhere in data, schemas, scripts, tests, docs, or CI configs. Private environment denylists remain strictly local outside the repository (`AGENTOPS_PRIVATE_DENYLIST_PATH`). All identifiers (`run_hash`, `worker_hash`, `dfp_*`, `msg_*`, `job_*`, `rt_*`) are domain-separated HMAC-SHA256 digests keyed by an ephemeral 256-bit salt that is **never published**. To prevent 1:1 temporal linkage against public alert feeds, all `safety_alert_triage_onnx` rows in Split 05 have their timestamps coarsened to hourly UTC buckets (`timestamp_resolution="hour_bucket_anonymized"`). All 6 JSONL splits use flat, Arrow/Parquet-compatible schemas with zero polymorphic nested dictionaries.
- **Automated Full-Repo Zero-Leak Verification**: `scripts/verify_dataset.py` enforces `LEAKS=0` across **every text file in the repository** (data, schemas, scripts, tests, docs, CI workflows) via deterministic regex/literal scanners AND optional live `AirlockQATv5-MiniLM-INT8Emb` NER scanning over every unique non-trivial exported string. In addition, GitHub Actions CI runs an independent `gitleaks` secret scan (`gitleaks git --redact` and `gitleaks dir --redact`) across the **full git history** (`fetch-depth: 0`) on every push and pull request.

### Collection Process & Preprocessing
- **Timeframe**: Frozen immutable window `[2026-12-07T00:00:00Z, 2026-12-17T02:10:00Z]`.
- **Reproducibility**: `scripts/build_dataset.py` extracts, normalizes, pseudonymizes, sorts deterministically, and writes `DATASET_MANIFEST.json` with LF-normalized SHA-256 digests of every tracked file.

### Distribution & Maintenance
- **Licenses**: Data, schemas, and documentation are released under **CC-BY-4.0** (`LICENSE-DATA`); extraction, verification, analysis, and test code under **Apache-2.0** (`LICENSE-CODE`; summary in `LICENSE`).
- **Repository**: https://github.com/BlackBadHope/agentops-10d
- **HuggingFace Hub**: https://huggingface.co/datasets/BlackHope/agentops-10d
- **Zenodo Concept DOI**: `https://doi.org/10.5281/zenodo.25316448` (resolves to `v1.1.0` version DOI `https://doi.org/10.5281/zenodo.25318036`; live Handle API + Zenodo API verification proof in [docs/DOI_VERIFICATION_PROOF.md](docs/DOI_VERIFICATION_PROOF.md))
- **Versioning**: Immutable snapshot `v1.1.0` with full SHA-256 verification in `DATASET_MANIFEST.json` and cross-platform CI (`ubuntu-latest` + `windows-latest`, Python `3.10` & `3.12`).

---

## 6. Citation (BibTeX)

See also `CITATION.cff` for machine-readable citation metadata.

```bibtex
@dataset{agentops10d_2026,
  title        = {AgentOps-10D: Ten-Day Production Telemetry of Multi-Agent Swarm Orchestration, Blind Adversarial Verification, and Zero-VRAM Guardrails},
  author       = {AgentOps-10D Contributors},
  year         = {2026},
  month        = dec,
  version      = {1.1.0},
  doi          = {10.5281/zenodo.25316448},
  publisher    = {Zenodo / GitHub / HuggingFace Datasets},
  url          = {https://github.com/BlackBadHope/agentops-10d},
  license      = {CC-BY-4.0}
}
```
