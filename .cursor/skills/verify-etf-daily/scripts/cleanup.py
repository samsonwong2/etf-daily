#!/usr/bin/env python3
"""Delete the scratch instance recorded for this run. Evidence stays."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    run_id = os.environ.get("ETF_DAILY_VERIFY_RUN", "").strip()
    if not run_id:
        print("cleanup: set ETF_DAILY_VERIFY_RUN", file=sys.stderr)
        return 2
    evidence = Path(os.environ.get("ETF_DAILY_VERIFY_EVIDENCE", f"/tmp/etf-daily-verify-evidence/{run_id}"))
    record = evidence / "instance.txt"
    if not record.is_file():
        print(f"cleanup: no instance record at {record}", file=sys.stderr)
        return 1
    scratch = Path(record.read_text(encoding="utf-8").strip()).resolve()
    evidence_resolved = evidence.resolve()
    if scratch == evidence_resolved or evidence_resolved in scratch.parents or scratch in evidence_resolved.parents:
        print(f"cleanup: refuse to delete evidence path {scratch}", file=sys.stderr)
        return 1
    if scratch.parent != Path("/tmp") or not scratch.name.startswith("etf-daily-verify-"):
        print(f"cleanup: refuse path outside the scratch prefix: {scratch}", file=sys.stderr)
        return 1
    if scratch.name.startswith("etf-daily-verify-evidence"):
        print(f"cleanup: refuse evidence directory {scratch}", file=sys.stderr)
        return 1
    if scratch.exists():
        shutil.rmtree(scratch)
    print(f"cleanup: removed {scratch}")
    print(f"cleanup: evidence kept at {evidence_resolved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
