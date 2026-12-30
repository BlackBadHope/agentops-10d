"""AO1 regression tests: clean-clone pytest must pass offline without private services.

Verifies:
- `@pytest.mark.local_ner` is registered in `pyproject.toml`.
- All tests requiring the optional local `:18921` Airlock NER service carry `@pytest.mark.local_ner`.
- Running plain `pytest` when the local NER service is unavailable exits 0, skips only those
  marked tests with an explicit reason, and executes full offline verification.
- CI runs plain `pytest` without `-k` exclusion hacks.
- README honestly documents what runs offline vs what requires the optional local NER service.
- No hidden private service dependencies exist in `scripts/` or `tests/`.
"""
from __future__ import annotations

import ast
import os
import pathlib
import re
import subprocess
import sys

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None

DATASET_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _has_marker(func_node: ast.FunctionDef, marker_name: str) -> bool:
    for dec in func_node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr == marker_name:
            return True
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == marker_name:
            return True
    return False


def test_local_ner_marker_registered_in_pyproject() -> None:
    """pyproject.toml MUST register the `local_ner` pytest marker."""
    raw = (DATASET_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        cfg = tomllib.loads(raw)
        markers = cfg.get("tool", {}).get("pytest", {}).get("ini_options", {}).get("markers") or []
        assert any(str(m).startswith("local_ner:") for m in markers), (
            f"Expected `local_ner:` marker in pyproject.toml [tool.pytest.ini_options].markers, got {markers!r}"
        )
    else:
        assert re.search(r'^\s*markers\s*=\s*\[', raw, re.M) is not None, (
            "Expected `markers = [...]` under [tool.pytest.ini_options] in pyproject.toml"
        )
        assert re.search(r'["\']local_ner:', raw) is not None, (
            "Expected `local_ner:` marker registered in pyproject.toml"
        )


def test_live_ner_tests_are_marked_local_ner() -> None:
    """Both live :18921 NER tests in test_dataset_suite.py MUST carry @pytest.mark.local_ner."""
    src = (DATASET_ROOT / "tests" / "test_dataset_suite.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for required_name in (
        "test_real_dataset_passes_full_verification_with_live_ner",
        "test_negative_live_airlock_ner_catches_person_name",
    ):
        assert required_name in funcs, f"Missing expected test {required_name}"
        assert _has_marker(funcs[required_name], "local_ner"), (
            f"{required_name} must be decorated with @pytest.mark.local_ner"
        )


def test_plain_pytest_passes_offline_when_ner_unavailable() -> None:
    """Plain pytest on test_dataset_suite.py MUST exit 0 and skip the 2 local_ner tests cleanly."""
    env = dict(os.environ)
    env["AGENTOPS_AIRLOCK_NER_URL"] = "http://127.0.0.1:19999"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_dataset_suite.py", "-rs", "-v"],
        cwd=str(DATASET_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, f"Plain pytest failed when local NER is unavailable:\n{combined}"
    assert "2 skipped" in combined, f"Expected exactly 2 skipped local_ner tests:\n{combined}"
    assert "SKIPPED" in combined and "19999" in combined, (
        f"Expected explicit skip reason mentioning unavailable NER URL:\n{combined}"
    )
    assert "test_real_dataset_passes_offline_full_verification PASSED" in combined, (
        f"Expected offline full-dataset verification test to run and pass:\n{combined}"
    )


def test_ci_workflow_runs_plain_pytest_without_k_exclusion() -> None:
    """GitHub Actions CI MUST run plain pytest without `-k \"not live_ner...\"` workarounds."""
    ci_txt = (DATASET_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "not live_ner" not in ci_txt, "CI must not rely on `-k \"not live_ner\"` workaround"
    assert re.search(r"python\s+-m\s+pytest\b", ci_txt) is not None, "CI must invoke python -m pytest"


def test_readme_documents_offline_pytest_and_local_ner_marker() -> None:
    """README MUST transparently explain offline pytest vs optional local_ner (:18921) tests."""
    readme = (DATASET_ROOT / "README.md").read_text(encoding="utf-8")
    assert "local_ner" in readme, "README must mention the `local_ner` pytest marker"
    assert "pytest" in readme and "18921" in readme, "README must explain plain pytest vs optional :18921 NER service"


def test_no_hidden_private_service_ports_in_scripts_or_tests() -> None:
    """Ensure no undocumented private loopback/LAN service ports exist across scripts/ and tests/."""
    allowed_ports = {"18921", "19999"}
    port_re = re.compile(r"https?://(?:127\.0\.0\.1|localhost):(\d{2,5})")
    unexpected: list[str] = []
    for folder in ("scripts", "tests"):
        for fp in sorted((DATASET_ROOT / folder).glob("*.py")):
            txt = fp.read_text(encoding="utf-8")
            for m in port_re.finditer(txt):
                port = m.group(1)
                if port not in allowed_ports:
                    unexpected.append(f"{fp.name}:{port}")
    assert unexpected == [], f"Unexpected private service ports found: {unexpected}"
