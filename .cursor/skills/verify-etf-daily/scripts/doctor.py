#!/usr/bin/env python3
"""Read-only check: is this checkout worth driving, and is an instance ours?"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "etf_daily").is_dir():
            return candidate
    sys.exit("doctor: repo root not found from " + str(here))


def production_roots(root: Path) -> list[Path]:
    found: list[Path] = []
    env_file = root / "config.env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, item = line.split("=", 1)
            if name.strip() in {"PLOTLY_ROOT", "HRP_OUTPUT_DIR", "TEMP_DIR"}:
                value = item.strip().strip('"').strip("'")
                if value:
                    found.append(Path(value).expanduser())
    found.append(Path.home() / "etf-daily-output")
    found.append(root / "runtime")
    return found


def main() -> int:
    root = repo_root()
    src = root / "src"
    sys.path.insert(0, str(src))
    if sys.version_info < (3, 12):
        print(f"doctor: python {sys.version.split()[0]} is below 3.12", file=sys.stderr)
        return 1
    import etf_daily

    version = etf_daily.__version__
    if version != "0.2.0":
        print(f"doctor: etf_daily {version}, want 0.2.0", file=sys.stderr)
        return 1
    print(f"doctor: ok")
    print(f"version: {version}")
    print(f"python: {sys.version.split()[0]}")
    print("surface: cli")
    print("port: none")

    instance = os.environ.get("ETF_DAILY_VERIFY_ROOT", "").strip()
    if not instance:
        print("instance: none")
        return 0
    path = Path(instance).resolve()
    print(f"instance: {path}")
    if path.name.startswith("etf-daily-verify-evidence"):
        print("doctor: instance path is the evidence directory", file=sys.stderr)
        return 1
    if not path.name.startswith("etf-daily-verify-"):
        print("doctor: instance name must start with etf-daily-verify-", file=sys.stderr)
        return 1
    if path.parent != Path("/tmp"):
        print("doctor: instance must live in /tmp", file=sys.stderr)
        return 1
    marker = path / ".verify-etf-daily"
    if not marker.is_file():
        print("doctor: marker missing; this instance was not started by drive.py", file=sys.stderr)
        return 1
    for prod in production_roots(root):
        try:
            prod_resolved = prod.resolve()
        except OSError:
            continue
        if path == prod_resolved or prod_resolved in path.parents or path in prod_resolved.parents:
            print(f"doctor: instance overlaps production path {prod_resolved}", file=sys.stderr)
            return 1
    print("marker: ok")
    print("production_paths: untouched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
