"""Deterministic HMAC-SHA256 pseudonymizer, OPSEC/PII scanner, and Airlock NER client.

Zero third-party dependencies (Python 3.10+ stdlib only).
Used by build_dataset.py and verify_dataset.py for AgentOps-10D public release.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import re
import secrets
import urllib.error
import urllib.request
from typing import Any

# Strict deterministic generic OPSEC/PII patterns that MUST yield LEAKS=0 in any public artifact.
# Deliberately broad and fail-closed.
FORBIDDEN_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("private_ipv4_10", re.compile(r"(?<![0-9.])10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![0-9.])")),
    ("private_ipv4_192_168", re.compile(r"(?<![0-9.])192\.168\.\d{1,3}\.\d{1,3}(?![0-9.])")),
    ("private_ipv4_172", re.compile(r"(?<![0-9.])172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}(?![0-9.])")),
    ("public_ipv4", re.compile(r"(?<![0-9.])(?:22[0-3]|2[01]\d|1\d\d|[1-9]\d?)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?![0-9.])")),
    ("windows_abs_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][A-Za-z0-9._\-][^\s\"']*", re.I)),
    ("unix_home_path", re.compile(r"(?<![A-Za-z0-9._\-])/(?:home|Users|root|opt|var/lib|etc)/[^\s\"']+", re.I)),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone_e164", re.compile(r"(?<!\d)\+[1-9]\d{0,2}[\s\-]?\d{2,3}[\s\-]?\d{3}[\s\-]?\d{2,4}\b")),
    (
        "bearer_or_api_key",
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            r"sk-(?:proj-|svcacct-|ant-[A-Za-z0-9_\-]+-)?[A-Za-z0-9_\-]{16,}"
            r"|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|whsec_[A-Za-z0-9]{16,}"
            r"|AIza[0-9A-Za-z_\-]{25,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|glpat-[A-Za-z0-9_\-]{16,}"
            r"|pypi-[A-Za-z0-9_\-]{20,}"
            r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|hf_[A-Za-z0-9]{25,}"
            r"|xox[baprs]-[A-Za-z0-9\-]{15,}"
            r"|Bearer\s+[A-Za-z0-9\-._~+/]{20,}"
            r")"
        ),
    ),
    (
        "url_credentials",
        re.compile(
            r"(?:https?|postgres(?:ql)?|mysql|rediss?|mongodb(?:\+srv)?|amqps?|s?ftps?)://[^\s:/@]+:[^\s/@]+@[^\s/]+",
            re.I,
        ),
    ),
    (
        "slack_webhook",
        re.compile(r"https://hooks\.slack\.com/services/T[A-Z0-9]{8,}/B[A-Z0-9]{8,}/[A-Za-z0-9]{16,}"),
    ),
    (
        "jwt_token",
        re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}(?![A-Za-z0-9_\-])"),
    ),
    ("private_key_block", re.compile(r"-{5}BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?-{5}")),
    ("telegram_handle_or_url", re.compile(r"(?:https?://)?t\.me/[A-Za-z0-9_]{3,}", re.I)),
    ("ipv6_address", re.compile(r"(?<![A-Za-z0-9_:])(?:(?:[0-9A-Fa-f]{1,4}:){3,7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,6}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4})*)?|::(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4})(?![A-Za-z0-9_:])")),
    ("internal_url_with_port", re.compile(r"https?://[A-Za-z0-9._\-]+:\d{2,5}(?:/[^\s\"']*)?", re.I)),
    ("unc_network_path", re.compile(r"\\\\[A-Za-z0-9._\-]+\\[^\s\"']+")),
    ("ssh_user_at_host", re.compile(r"\b[a-z][a-z0-9._\-]{1,20}@[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\b")),
    ("cyrillic_text_in_data", re.compile(r"[\u0400-\u04FF]{2,}")),
]

# Public code ships ZERO private environment literals; local-only literals are loaded
# dynamically from AGENTOPS_PRIVATE_DENYLIST_PATH when present.
FORBIDDEN_LITERALS: tuple[str, ...] = ()

# Benign loopback / unspecified IPv4 addresses used in local documentation/config.
BENIGN_IPV4_ALLOWLIST: frozenset[str] = frozenset({"127.0.0.1", "0.0.0.0"})

_LOOPBACK_URL_RE = re.compile(r"^https?://(?:127\.0\.0\.1|localhost):\d{2,5}(?:/[^\s\"']*)?$", re.I)
_CI_ACTION_REF_RE = re.compile(r"^[a-z0-9._\-]+@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$", re.I)

# Generic canonical action & priority normalization for Split 05 safety triage.
# Environment-specific raw labels (if any) are merged from AGENTOPS_PRIVATE_DENYLIST_PATH.
SAFETY_ACTION_GENERALIZE: dict[str, tuple[str, str]] = {
    "P0_CRITICAL_ALERT": ("P0_CRITICAL_ALERT", "P0"),
    "P0_LOUD_CRITICAL": ("P0_CRITICAL_ALERT", "P0"),
    "P1_HIGH_PRIORITY_ALERT": ("P1_HIGH_PRIORITY_ALERT", "P1"),
    "P1_LOUD_CITY_ALERT": ("P1_HIGH_PRIORITY_ALERT", "P1"),
    "P1_STATUS_UPDATE": ("P1_STATUS_UPDATE", "P1"),
    "P1_QUIET_STATUS": ("P1_STATUS_UPDATE", "P1"),
    "P2_REGIONAL_WATCH": ("P2_REGIONAL_WATCH", "P2"),
    "NEWS_INFORMATIONAL": ("NEWS_INFORMATIONAL", "NEWS"),
    "NEWS_LOCAL": ("NEWS_INFORMATIONAL", "NEWS"),
    "DROP_NOISE": ("DROP_NOISE", "DROP"),
}

# Generic public model name map; private model aliases come from AGENTOPS_PRIVATE_DENYLIST_PATH.
MODEL_NAME_SANITIZE: dict[str, str] = {
    "local/SwarmSupervisor-Qwen3-1.7B": "local/SwarmSupervisor-Qwen3-1.7B",
    "local/Qwen3-4B-Base": "local/Qwen3-4B-Base",
}

# Generic public domain token replacements (private org mappings loaded via env/CLI JSON).
DOMAIN_TOKEN_REPLACEMENTS: tuple[tuple[str, str], ...] = ()

# Canonical lowercase model-family normalization map for Split 03 parity.
MODEL_FAMILY_CANONICAL: dict[str, str] = {
    "alibaba-qwen": "alibaba-qwen",
    "anthropic-claude": "anthropic-claude",
    "deepseek": "deepseek",
    "gemini-4-argon": "gemini-4-argon",
    "gemini-4-hydrogen": "gemini-4-hydrogen",
    "gemini-4-neon": "gemini-4-neon",
    "gemini-other": "gemini-other",
    "google-gemini": "google-gemini",
    "minimax": "minimax",
    "moonshot-kimi": "moonshot-kimi",
    "openai-gpt": "openai-gpt",
    "opencode-free-euus": "opencode-free-euus",
    "other_family": "other_family",
    "stepfun": "stepfun",
    "tencent-hunyuan": "tencent-hunyuan",
    "unspecified_default": "unspecified_default",
    "xai-grok": "xai-grok",
    "xiaomi-mimo": "xiaomi-mimo",
    "zhipu-glm": "zhipu-glm",
}

# Exact whole-string match ONLY for verified public commercial AI model/family names
# and closed benchmark condition/module tokens known to trigger false positives when
# sent as isolated 1-word strings to multilingual NER (NEVER substring match).
PUBLIC_AI_VENDOR_EXACT_ALLOWLIST: frozenset[str] = frozenset({
    "alibaba-qwen",
    "anthropic-claude",
    "C1_MEM_ONLY",
    "C3_SYZYGY_ONLY",
    "claude-haiku-5-5",
    "deepseek",
    "google-gemini",
    "local/Qwen3-4B-Base",
    "minimax",
    "moonshot-kimi",
    "openai-gpt",
    "opencode-free-euus",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
    "qwen4-max",
    "stepfun",
    "tencent-hunyuan",
    "xai-grok",
    "xiaomi-mimo",
    "zhipu-glm",
    "ROUTE_tier0_medor_ultra_pool",
    "T3_v2",
    "T4_v2",
    "WATCHDOG_tier1_qwen3_1_7b",
    "dqg_scout",
    "dry_run_verified_zero_leak",
    "egress_verified_zero_leak",
    "general_ml_lane",
    "medor_scheduled",
    "paired_ab_pantheon",
    "pantheon",
    "pii_gate",
    "redteam_2pass",
    "redteam_fuzz",
    "shadow_v3",
    "agentops-10d.manifest.v1",
    "agentops-10d.quota_boundary_observations.v1",
    "google_ai_ultra_250usd_month",
    "tokenizer_chars_per_token_3_5_and_hidden_thinking_multiplier_uncertainty",
    "kahn_swarm_dispatch_traces",
    "rsi_convergence_trajectories",
    "airlock_llm_arenas",
    "mcp_ablation_and_kpn_protocols",
    "zero_vram_guardrail_telemetry",
    "colab_ml_factory_and_daily_ops",
    "Zenodo",
})

# Exact span match ONLY for benign public technical nouns/counts in English documentation prose
# (applied ONLY when explicitly passed via prose_span_allowlist for doc/schema prose, NEVER data splits).
PUBLIC_PROSE_SPAN_ALLOWLIST: frozenset[str] = frozenset({
    "Errata",
    "Medor",
    "Runs",
    "Split",
    "stdlib",
    "pseudonymizes",
    "msg_*",
    "10K",
    "100K",
    "5,506",
    "(192)",
    "(909)",
    "subagent",
    "kahn_swarm_dispatch_traces",
    "rsi_convergence_trajectories",
    "airlock_llm_arenas",
    "mcp_ablation_and_kpn_protocols",
    "zero_vram_guardrail_telemetry",
    "colab_ml_factory_and_daily_ops",
    "Zenodo",
})

# Generic NER blocking labels; enforcement in scan_strings_airlock_ner is fail-closed
# so ANY non-ignored label returned by /scan blocks release automatically.
NER_BLOCKING_LABELS: frozenset[str] = frozenset({
    "PERSON",
    "PER",
    "PHONE_INTL",
    "PHONE",
    "ADDRESS",
    "EMAIL",
    "IBAN",
    "CARD_PAN",
    "CREDIT_CARD",
    "PASSPORT",
    "IP_PRIV",
    "IP_PUB",
    "IPV4",
    "IPV6",
    "MAC_ADDR",
    "SECRET_CRED",
    "SECRET",
    "API_KEY",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
    "SUBSCRIBER",
    "SUBSCRIBER_ID",
    "LOGIN",
    "USERNAME",
    "TG_HANDLE",
    "DOB",
    "GOV_ID",
    "TAX_ID",
    "SSN",
    "LOCATION",
    "LOC",
    "GPE",
    "CITY",
    "HOSTNAME",
    "DOMAIN_INTERNAL",
    "ORG_INTERNAL",
})

NER_IGNORED_LABELS: frozenset[str] = frozenset({"", "O", "NONE"})

_PRIVATE_CONFIG_CACHE: tuple[str, int, dict[str, Any]] | None = None


def load_private_denylist(denylist_path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load optional local-only private denylist & sanitization mappings from JSON.

    Path resolution order:
    1. Explicit `denylist_path` argument.
    2. `AGENTOPS_PRIVATE_DENYLIST_PATH` environment variable.
    If neither is set, returns clean empty defaults.
    If a path IS provided/configured but missing or invalid JSON, raises fail-closed.
    """
    global _PRIVATE_CONFIG_CACHE
    raw_path = (
        str(denylist_path)
        if denylist_path is not None
        else os.environ.get("AGENTOPS_PRIVATE_DENYLIST_PATH", "").strip()
    )
    if not raw_path:
        return {
            "forbidden_literals": [],
            "model_name_sanitize": {},
            "domain_token_replacements": [],
            "safety_action_generalize": {},
            "host_pool_tokens": {},
            "source_paths": {},
        }
    p = pathlib.Path(raw_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Configured private denylist file does not exist: {p}")
    resolved = str(p)
    mtime_ns = p.stat().st_mtime_ns
    if _PRIVATE_CONFIG_CACHE is not None and _PRIVATE_CONFIG_CACHE[0] == resolved and _PRIVATE_CONFIG_CACHE[1] == mtime_ns:
        return _PRIVATE_CONFIG_CACHE[2]
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Private denylist JSON must be an object: {p}")
    cfg: dict[str, Any] = {
        "forbidden_literals": [str(x).lower() for x in (data.get("forbidden_literals") or []) if str(x).strip()],
        "model_name_sanitize": {str(k): str(v) for k, v in (data.get("model_name_sanitize") or {}).items()},
        "domain_token_replacements": [
            (str(pair[0]), str(pair[1]))
            for pair in (data.get("domain_token_replacements") or [])
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ],
        "safety_action_generalize": {
            str(k): (str(v[0]), str(v[1]))
            for k, v in (data.get("safety_action_generalize") or {}).items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        },
        "host_pool_tokens": {
            str(k): [str(x).lower() for x in (v or [])]
            for k, v in (data.get("host_pool_tokens") or {}).items()
            if isinstance(v, list)
        },
        "source_paths": {str(k): str(v) for k, v in (data.get("source_paths") or {}).items()},
    }
    _PRIVATE_CONFIG_CACHE = (resolved, mtime_ns, cfg)
    return cfg


class Pseudonymizer:
    """Domain-separated HMAC-SHA256 pseudonymizer (ephemeral per-release salt by default)."""

    def __init__(self, salt_bytes: bytes | None = None) -> None:
        if salt_bytes is None:
            env_hex = os.environ.get("AGENTOPS_10D_SALT_HEX", "").strip()
            if env_hex:
                salt_bytes = bytes.fromhex(env_hex)
            else:
                salt_bytes = secrets.token_bytes(32)
        if len(salt_bytes) < 16:
            raise ValueError("Salt must be at least 16 bytes for cryptographic pseudonymization.")
        self._salt = salt_bytes

    def token(self, namespace: str, raw_value: str, length: int = 16) -> str:
        """Return a stable, unlinkable namespace-scoped HMAC-SHA256 hex digest prefix."""
        msg = f"{namespace}\x00{raw_value}".encode("utf-8", errors="replace")
        digest = hmac.new(self._salt, msg, hashlib.sha256).hexdigest()
        return f"{namespace}_{digest[:length]}"

    @property
    def salt_fingerprint(self) -> str:
        """Non-reversible double-hashed salt commitment (never reveals salt)."""
        return hashlib.sha256(b"agentops-10d-salt-commit:" + hashlib.sha256(self._salt).digest()).hexdigest()[:16]


def normalize_model_family(raw: str | None) -> str:
    """Normalize model_family into canonical lowercase kebab-case to prevent case duplicates."""
    s = str(raw or "").strip()
    if not s:
        return "other_family"
    low = s.lower()
    if low in MODEL_FAMILY_CANONICAL:
        return MODEL_FAMILY_CANONICAL[low]
    norm = re.sub(r"[^a-z0-9_\-]", "-", low).strip("-")
    if norm in MODEL_FAMILY_CANONICAL:
        return MODEL_FAMILY_CANONICAL[norm]
    return norm or "other_family"


def sanitize_model_name(raw: str | None, *, private_config: dict[str, Any] | None = None) -> str:
    s = str(raw or "").strip()
    if not s:
        return "unknown"
    cfg = private_config if private_config is not None else load_private_denylist()
    model_map = dict(MODEL_NAME_SANITIZE)
    model_map.update(cfg.get("model_name_sanitize") or {})
    if s in model_map:
        return model_map[s]
    out = s
    replacements = list(DOMAIN_TOKEN_REPLACEMENTS) + list(cfg.get("domain_token_replacements") or [])
    for old, new in replacements:
        out = re.sub(re.escape(old), new, out, flags=re.I)
    return out


def sanitize_taxonomy_id(raw: str | None, *, private_config: dict[str, Any] | None = None) -> str:
    """Sanitize a PANTHEON card_id / archetype / domain string without losing structural class."""
    s = str(raw or "").strip()
    if not s:
        return "unknown"
    cfg = private_config if private_config is not None else load_private_denylist()
    out = s
    replacements = list(DOMAIN_TOKEN_REPLACEMENTS) + list(cfg.get("domain_token_replacements") or [])
    for old, new in replacements:
        out = re.sub(re.escape(old), new, out, flags=re.I)
    out = re.sub(r"[^A-Za-z0-9_:\-.]", "_", out)
    return out


def generalize_safety_action(
    raw_action: str | None,
    raw_prio: str | None,
    *,
    private_config: dict[str, Any] | None = None,
) -> tuple[str, str, bool]:
    """Return (clean_action, clean_prio, prio_imputed_from_action)."""
    cfg = private_config if private_config is not None else load_private_denylist()
    action_map = dict(SAFETY_ACTION_GENERALIZE)
    action_map.update(cfg.get("safety_action_generalize") or {})
    act_key = str(raw_action or "").strip()
    prio_raw = str(raw_prio or "").strip()
    if prio_raw.lower() in {"", "none", "null"}:
        prio_raw = ""
    if act_key in action_map:
        clean_act, mapped_prio = action_map[act_key]
    else:
        clean_act = "OTHER_ACTION"
        mapped_prio = "UNKNOWN"
    if prio_raw in {"P0", "P1", "P2", "NEWS", "DROP"}:
        return clean_act, prio_raw, False
    return clean_act, mapped_prio, (mapped_prio != "UNKNOWN")


def scan_text_deterministic(
    text: str,
    *,
    allow_cyrillic: bool = False,
    allow_loopback_url: bool = False,
    allow_ci_action_ref: bool = False,
    private_config: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Scan a single string for deterministic OPSEC/PII violations. Returns list of leak dicts."""
    if not text:
        return []
    leaks: list[dict[str, str]] = []
    lower = text.lower()
    cfg = private_config if private_config is not None else load_private_denylist()
    all_literals: list[str] = list(FORBIDDEN_LITERALS)
    all_literals.extend(cfg.get("forbidden_literals") or [])

    seen_lits: set[str] = set()
    for lit in all_literals:
        if lit in seen_lits:
            continue
        seen_lits.add(lit)
        if lit in lower:
            leaks.append({"rule": "forbidden_literal", "match": lit})
    for name, pat in FORBIDDEN_REGEXES:
        if allow_cyrillic and name == "cyrillic_text_in_data":
            continue
        for m in pat.finditer(text):
            val = m.group(0)
            if name in ("public_ipv4", "private_ipv4_10", "private_ipv4_192_168", "private_ipv4_172"):
                if val in BENIGN_IPV4_ALLOWLIST:
                    continue
            if name == "internal_url_with_port" and allow_loopback_url and _LOOPBACK_URL_RE.fullmatch(val):
                continue
            if name == "ssh_user_at_host" and allow_ci_action_ref and _CI_ACTION_REF_RE.fullmatch(val):
                continue
            leaks.append({"rule": name, "match": val[:40]})
    return leaks


def walk_json_strings(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Extract all (json_path, string_value) pairs from an arbitrary JSON-decoded object."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{prefix}.{k}" if prefix else str(k)
            out.append((f"{kp}@key", str(k)))
            out.extend(walk_json_strings(v, kp))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.extend(walk_json_strings(item, f"{prefix}[{idx}]"))
    return out


def check_airlock_ner_health(base_url: str = "http://127.0.0.1:18921", timeout_s: float = 4.0) -> dict[str, Any]:
    """Query live Airlock NER v5 /health endpoint."""
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return data


def scan_strings_airlock_ner(
    unique_strings: list[str],
    *,
    base_url: str = "http://127.0.0.1:18921",
    timeout_s: float = 10.0,
    min_score: float = 0.0,
    batch_char_limit: int = 380,
    max_items_per_batch: int = 10,
    schema_vocab: frozenset[str] = frozenset(),
    prose_span_allowlist: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Run live Airlock NER v5 (/scan) over all unique exported strings.

    Batches short non-trivial strings cleanly (separated by newlines) for high throughput,
    then drills down per-string on any batch that reports pii_count > 0 so findings pinpoint
    the exact offending string and entity label.
    """
    # Filter to strings that could possibly contain natural-language / identifier PII (>=3 chars, has alpha or digit)
    candidates = sorted({s.strip() for s in unique_strings if isinstance(s, str) and len(s.strip()) >= 3})
    scan_url = base_url.rstrip("/") + "/scan"

    def _post_scan(text: str) -> dict[str, Any]:
        body = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            scan_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    # Group into bounded batches
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for s in candidates:
        # Skip pure ISO timestamps, pure numbers, synthetic sequential/protocol IDs, HMAC tokens, and exact schema vocab
        if s in schema_vocab or s in PUBLIC_AI_VENDOR_EXACT_ALLOWLIST:
            continue
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)?", s):
            continue
        if re.fullmatch(r"s0[1-6]_\d{6}", s):
            continue
        if re.fullmatch(r"(?:LOC|SEC|SYN|PB)-\d{1,3}", s):
            continue
        if re.fullmatch(r"[a-z0-9_]+_[0-9a-f]{12,64}", s):
            continue
        if re.fullmatch(r"[0-9a-f]{16,64}", s):
            continue
        # Only skip short plain numeric scalars (<=6 integer digits, no internal dashes);
        # never skip PANs, SSNs, phone numbers, or tax/EDRPOU digit strings.
        if re.fullmatch(r"-?\d{1,6}(?:\.\d+)?", s):
            continue
        if len(s) > batch_char_limit:
            # Scan long strings individually in overlapping chunks (staying well inside 512-token MiniLM window)
            if cur:
                batches.append(cur)
                cur = []
                cur_len = 0
            step = max(64, batch_char_limit - 64)
            for i in range(0, len(s), step):
                batches.append([s[i : i + batch_char_limit]])
                if i + batch_char_limit >= len(s):
                    break
            continue
        if cur and (len(cur) >= max_items_per_batch or (cur_len + len(s) + 1) > batch_char_limit):
            batches.append(cur)
            cur = []
            cur_len = 0
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        batches.append(cur)

    findings: list[dict[str, Any]] = []
    batches_scanned = 0
    strings_scanned = 0

    for batch in batches:
        batches_scanned += 1
        strings_scanned += len(batch)
        joined = "\n".join(batch)
        res = _post_scan(joined)
        if int(res.get("pii_count") or 0) <= 0:
            continue
        # Drill down to exact strings in this batch
        for item in batch:
            if item in PUBLIC_AI_VENDOR_EXACT_ALLOWLIST:
                continue
            item_res = _post_scan(item)
            for sp in item_res.get("spans") or []:
                lbl = str(sp.get("label") or "").upper()
                score = float(sp.get("score") or 0.0)
                # Fail-closed: block every known Airlock NER label AND any unknown non-ignored label
                if (lbl in NER_BLOCKING_LABELS or lbl not in NER_IGNORED_LABELS) and score >= min_score:
                    st = int(sp.get("start") or 0)
                    en = int(sp.get("end") or 0)
                    span_txt = item[st:en]
                    if span_txt in PUBLIC_AI_VENDOR_EXACT_ALLOWLIST or span_txt in prose_span_allowlist:
                        continue
                    findings.append({
                        "string_sample": item[:100],
                        "span": span_txt[:40],
                        "label": lbl,
                        "score": round(score, 4),
                    })

    return {
        "base_url": base_url,
        "unique_candidates_total": len(candidates),
        "strings_scanned_non_trivial": strings_scanned,
        "batches_scanned": batches_scanned,
        "findings_count": len(findings),
        "findings": findings[:50],
    }
