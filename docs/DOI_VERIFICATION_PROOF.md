# AgentOps-10D Zenodo DOI Verification Proof (`v1.1.0`)

This document records independent, reproducible live HTTP verification of both Zenodo DOIs referenced in `README.md`, `CITATION.cff`, and `pyproject.toml`:

- **Zenodo Concept DOI (all versions)**: `10.5281/zenodo.25316448` (`https://doi.org/10.5281/zenodo.25316448`)
- **Zenodo Version `v1.1.0` DOI**: `10.5281/zenodo.25318036` (`https://doi.org/10.5281/zenodo.25318036`)
- **Verification timestamp (UTC)**: `2026-12-30T20:56:20Z`
- **Machine-readable snapshot**: [`docs/doi_verification_snapshot.json`](doi_verification_snapshot.json)

---

## 1. Live Endpoint Summary

| Target | Endpoint | HTTP Status | Resolved / Final URL | Key Verified Fields |
|---|---|---:|---|---|
| **Version `v1.1.0` DOI Handle API** | `https://doi.org/api/handles/10.5281/zenodo.25318036` | `HTTP 200` | `https://doi.org/api/handles/10.5281/zenodo.25318036` | `responseCode: 1`, `handle: "10.5281/zenodo.25318036"`, `URL -> https://zenodo.org/doi/10.5281/zenodo.25318036`, timestamp `2026-12-17T06:50:56Z` |
| **Version `v1.1.0` Zenodo Records API** | `https://zenodo.org/api/records/25318036` | `HTTP 200` | `https://zenodo.org/api/records/25318036` | `id: 25318036`, `doi: "10.5281/zenodo.25318036"`, `conceptrecid: "25316448"`, `conceptdoi: "10.5281/zenodo.25316448"`, `version: "v1.1.0"`, `license.id: "cc-by-4.0"` |
| **Concept DOI Handle API** | `https://doi.org/api/handles/10.5281/zenodo.25316448` | `HTTP 200` | `https://doi.org/api/handles/10.5281/zenodo.25316448` | `responseCode: 1`, `handle: "10.5281/zenodo.25316448"`, `URL -> https://zenodo.org/doi/10.5281/zenodo.25316448`, timestamp `2026-12-17T05:46:20Z` |
| **Concept Zenodo Records API** | `https://zenodo.org/api/records/25316448` | `HTTP 200` | `https://zenodo.org/api/records/25318036` | Redirects directly to latest version record `25318036` (`v1.1.0`), confirming Concept DOI -> Version `v1.1.0` DOI linkage |
| **Version `v1.1.0` HTML Landing Page** | `https://doi.org/10.5281/zenodo.25318036` -> `https://zenodo.org/records/25318036` | `HTTP 200` | `https://zenodo.org/records/25318036` | HTML `<title>`: `AgentOps-10D: Ten-Day Production Telemetry of Multi-Agent Swarm Orchestration, Blind Adversarial Verification, and Zero-VRAM Guardrails \| Zenodo` |

> **Note on automated HTML fetches**: While `https://doi.org/10.5281/zenodo.25318036` and `https://zenodo.org/records/25318036` returned `HTTP 200` directly at `2026-12-30T20:56:20Z`, headless or rate-limited clients may occasionally encounter CDN/anti-bot challenges on Zenodo HTML pages. The official `doi.org/api/handles/*` and `zenodo.org/api/records/*` JSON REST APIs are the canonical machine-verifiable endpoints used by `scripts/verify_dataset.py --check-doi-online`.

---

## 2. Verified Zenodo Record Metadata (`id=25318036`)

- **Title**: `AgentOps-10D: Ten-Day Production Telemetry of Multi-Agent Swarm Orchestration, Blind Adversarial Verification, and Zero-VRAM Guardrails`
- **Version DOI**: `10.5281/zenodo.25318036` (`https://doi.org/10.5281/zenodo.25318036`)
- **Concept DOI**: `10.5281/zenodo.25316448` (`https://doi.org/10.5281/zenodo.25316448`)
- **Version**: `v1.1.0`
- **Publication Date**: `2026-12-17` (`created: 2026-12-17T06:50:56.121759+00:00`, `revision: 3`)
- **Access Right**: `open`
- **License**: `cc-by-4.0`
- **GitHub Tag Reference (`related_identifiers`, `isSupplementTo`)**: `https://github.com/BlackBadHope/agentops-10d/tree/v1.1.0`
- **Archived Release Bundle**: `BlackBadHope/agentops-10d-v1.1.0.zip` (`1,182,485` bytes, `md5:632992516476b645c95184bba72aab1b`)

### Exact Handle API Excerpts (`HTTP 200`)

Version `v1.1.0` Handle (`https://doi.org/api/handles/10.5281/zenodo.25318036`):

```json
{
  "responseCode": 1,
  "handle": "10.5281/zenodo.25318036",
  "resolved_url": "https://zenodo.org/doi/10.5281/zenodo.25318036",
  "timestamp": "2026-12-17T06:50:56Z"
}
```

Concept Handle (`https://doi.org/api/handles/10.5281/zenodo.25316448`):

```json
{
  "responseCode": 1,
  "handle": "10.5281/zenodo.25316448",
  "resolved_url": "https://zenodo.org/doi/10.5281/zenodo.25316448",
  "timestamp": "2026-12-17T05:46:20Z"
}
```

---

## 3. Reproducible Verification Commands

Run the built-in fail-closed dataset verifier with live online verification of both Concept DOI (`10.5281/zenodo.25316448`) and Version `v1.1.0` DOI (`10.5281/zenodo.25318036`):

```bash
python scripts/verify_dataset.py --skip-ner-offline-only --check-doi-online
```

Or query all four public Handle API and Zenodo Records API endpoints directly with `curl`:

```bash
# Version v1.1.0 DOI (10.5281/zenodo.25318036)
curl -fsSL https://doi.org/api/handles/10.5281/zenodo.25318036
curl -fsSL https://zenodo.org/api/records/25318036

# Concept DOI (10.5281/zenodo.25316448 -> resolves to record 25318036)
curl -fsSL https://doi.org/api/handles/10.5281/zenodo.25316448
curl -fsSL https://zenodo.org/api/records/25316448
```

The complete machine-readable API snapshot is committed in `docs/doi_verification_snapshot.json` and cross-checked offline on every run of `scripts/verify_dataset.py` and `pytest`.
