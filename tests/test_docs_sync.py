"""Automated Doc-as-Code synchronization guard (`tests/test_docs_sync.py`).

Prevents documentation from ever drifting away from `configs/*.yaml`, `pyproject.toml`,
`CURATED_PARQUET_SCHEMA`, or breaking internal relative Markdown links.
"""
from __future__ import annotations

from pathlib import Path
import re

import yaml

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    tomllib = None  # type: ignore[assignment]

from avtse_curator.pipeline.curator_worker import CURATED_PARQUET_SCHEMA

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pyproject() -> dict:
    txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(txt)
    try:
        import tomli  # type: ignore[import-not-found]

        return tomli.loads(txt)
    except ModuleNotFoundError:
        ver_m = re.search(r'^version\s*=\s*"([^"]+)"', txt, flags=re.MULTILINE)
        scripts: dict[str, str] = {}
        in_scripts = False
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("["):
                in_scripts = s == "[project.scripts]"
                continue
            if in_scripts and "=" in s and not s.startswith("#"):
                k, v = s.split("=", 1)
                scripts[k.strip()] = v.strip().strip('"')
        return {"project": {"version": ver_m.group(1) if ver_m else "", "scripts": scripts}}


def _flatten_yaml_keys(d: dict, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for k, v in d.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out |= _flatten_yaml_keys(v, full)
        else:
            out.add(full)
    return out


def test_docs_version_parity_across_pyproject_yaml_and_readme() -> None:
    pyproject = _load_pyproject()
    pkg_ver = pyproject["project"]["version"]
    default_yaml = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg_ver = default_yaml["pipeline"]["version"]
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert pkg_ver == cfg_ver, f"pyproject.toml ({pkg_ver}) != configs/default.yaml ({cfg_ver})"
    assert pkg_ver in readme_txt, f"README.md missing current version {pkg_ver}"


def test_docs_cli_reference_covers_all_pyproject_scripts() -> None:
    pyproject = _load_pyproject()
    scripts = set(pyproject["project"]["scripts"].keys())
    cli_doc = (REPO_ROOT / "docs" / "reference" / "cli_and_api_reference.md").read_text(encoding="utf-8")
    missing = sorted(s for s in scripts if s not in cli_doc)
    assert not missing, f"CLI scripts missing from docs/reference/cli_and_api_reference.md: {missing}"


def test_docs_config_reference_covers_all_yaml_leaf_keys() -> None:
    default_cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    a800_cfg = yaml.safe_load((REPO_ROOT / "configs" / "dev_a800_2gpus.yaml").read_text(encoding="utf-8"))
    all_keys = _flatten_yaml_keys(default_cfg) | _flatten_yaml_keys(a800_cfg)
    cfg_doc = (REPO_ROOT / "docs" / "reference" / "config_reference.md").read_text(encoding="utf-8")

    missing: list[str] = []
    for k in sorted(all_keys):
        # Accept either exact dotted key (`section.sub.leaf`) or grouped shorthand (`section.sub.{a, leaf, b}`)
        leaf = k.split(".")[-1]
        parent = ".".join(k.split(".")[:-1])
        if (k not in cfg_doc) and not (parent in cfg_doc and leaf in cfg_doc):
            missing.append(k)
    assert not missing, f"YAML keys missing from docs/reference/config_reference.md: {missing}"


def test_docs_data_schema_covers_all_48_parquet_columns() -> None:
    schema_doc = (REPO_ROOT / "docs" / "reference" / "data_schema.md").read_text(encoding="utf-8")
    col_names = [f.name for f in CURATED_PARQUET_SCHEMA]
    assert len(col_names) == 48
    missing = [c for c in col_names if f"`{c}`" not in schema_doc]
    assert not missing, f"Parquet columns missing from docs/reference/data_schema.md: {missing}"


def test_docs_zero_broken_relative_markdown_links() -> None:
    md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").rglob("*.md"))
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken: list[str] = []
    for mf in md_files:
        txt = mf.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (mf.parent / rel_path).resolve()
            if not resolved.exists():
                broken.append(f"{mf.relative_to(REPO_ROOT)} -> {target}")
    assert not broken, f"Broken relative Markdown links detected: {broken}"
