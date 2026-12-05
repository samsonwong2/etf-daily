#!/usr/bin/env python3
"""Drive one etf-daily feature in an isolated /tmp scratch directory.

Verification scaffolding: the morning seed below is not user data. Cleanup
deletes the scratch directory and leaves /tmp/etf-daily-verify-evidence/<run>/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


AS_OF = "2026-09-24"
NEXT_DAY = "2026-09-25"
EQUITY = "SH510300"
BOND = "SH511010"
ANCHOR = "SH513650"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "etf_daily").is_dir():
            return candidate
    sys.exit("drive: repo root not found")


def run_id() -> str:
    value = os.environ.get("ETF_DAILY_VERIFY_RUN", "").strip()
    if not value:
        sys.exit("drive: set ETF_DAILY_VERIFY_RUN to a short id")
    if "/" in value or value.startswith("."):
        sys.exit("drive: run id must be a single path segment")
    return value


def scratch_for(rid: str) -> Path:
    path = Path("/tmp") / f"etf-daily-verify-{rid}"
    if path.parent != Path("/tmp"):
        sys.exit("drive: scratch escaped /tmp")
    return path


def evidence_for(rid: str) -> Path:
    override = os.environ.get("ETF_DAILY_VERIFY_EVIDENCE", "").strip()
    path = Path(override) if override else Path("/tmp/etf-daily-verify-evidence") / rid
    return path


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def candle(day: str) -> str:
    return (
        "<html><body><script>"
        f'Plotly.newPlot("g", [{{"type":"candlestick","yaxis":"y10",'
        f'"x":["{day}"],"open":[1],"high":[2],"low":[0.5],"close":[1.5]}}]);'
        "</script></body></html>\n"
    )


def html_name(code: str, name: str) -> str:
    return f"regime_transition_{code}_{name}_20240101_20260924_adaptive.html"


def seed_morning(scratch: Path, *, with_pool: bool) -> dict[str, Path]:
    """Scaffolding for the morning receipt. Removed by cleanup.py."""
    listing = scratch / "listing"
    adaptive = scratch / "adaptive"
    validation = scratch / "validation"
    pool = scratch / "pool.txt"
    hrp = scratch / "hrp" / "hrp_dendrogram_20260924_d080.html"
    listing.mkdir(parents=True, exist_ok=True)
    adaptive.mkdir(parents=True, exist_ok=True)
    validation.mkdir(parents=True, exist_ok=True)
    if with_pool:
        write(pool, f"{EQUITY}\t2020-01-01\t2026-09-24\n{BOND}\t2020-01-01\t2026-09-24\n")
    write(listing / html_name(EQUITY, "沪深300"), candle(AS_OF))
    write(listing / html_name(BOND, "国债"), candle(AS_OF))
    write(adaptive / "batch_summary.csv", f"code,name\n{EQUITY},沪深300\n{BOND},国债\n")
    write(
        adaptive / "ticket_card.csv",
        "as_of,code,name,regime,pass_up_and_q05\n"
        f"{AS_OF},{EQUITY},沪深300,up,1\n"
        f"{AS_OF},{ANCHOR},标普500ETF南方,up,0\n",
    )
    write(adaptive / "ticket_card_meta.json", json.dumps({"as_of": AS_OF}) + "\n")
    write(
        listing / "next_day_triggers_20260925.csv",
        "code,name,ok,error,px,buy_px,buy_ret,sell_px,sell_ret\n"
        f"{EQUITY},沪深300,True,,1.5,1.4,-0.0667,,\n",
    )
    write(validation / "go_nogo.json", json.dumps({"pass": True}) + "\n")
    write(validation / "signals_with_reversal_labels.csv", f"as_of\n{AS_OF}\n")
    write(hrp, "<html>d080</html>\n")
    return {"listing": listing, "adaptive": adaptive, "validation": validation, "pool": pool, "hrp": hrp}


def cli_env(root: Path, scratch: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PLOTLY_ROOT"] = str(scratch / "plotly")
    env["HRP_OUTPUT_DIR"] = str(scratch / "hrp-root")
    env["VALIDATION_DIR"] = str(scratch / "validation-fallback")
    return env


def run_cli(root: Path, scratch: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "etf_daily", *args],
        cwd=str(root),
        env=cli_env(root, scratch),
        text=True,
        capture_output=True,
        check=False,
    )


def save_process(evidence: Path, command: list[str], completed: subprocess.CompletedProcess[str]) -> None:
    write(evidence / "command.txt", " ".join(command) + "\n")
    write(evidence / "stdout.txt", completed.stdout)
    write(evidence / "stderr.txt", completed.stderr)
    write(evidence / "exit_code.txt", str(completed.returncode) + "\n")


def fail(evidence: Path, reason: str) -> int:
    write(evidence / "failure.txt", reason + "\n")
    print(reason, file=sys.stderr)
    return 1


def drive_morning(root: Path, scratch: Path, evidence: Path, *, today: bool) -> int:
    world = seed_morning(scratch, with_pool=today)
    pool_arg = str(world["pool"] if today else scratch / "missing-pool.txt")
    args = [
        "morning",
        "--as-of",
        AS_OF,
        "--next-day",
        NEXT_DAY,
        "--listing-dir",
        str(world["listing"]),
        "--adaptive-dir",
        str(world["adaptive"]),
        "--pool-txt",
        pool_arg,
        "--validation-dir",
        str(world["validation"]),
        "--hrp-file",
        str(world["hrp"]),
    ]
    for arg in args:
        if arg.startswith("/") and "etf-daily-verify-" not in arg and arg not in {AS_OF, NEXT_DAY}:
            return fail(evidence, f"drive: refused path outside scratch: {arg}")
    completed = run_cli(root, scratch, args)
    command = [sys.executable, "-m", "etf_daily", *args]
    save_process(evidence, command, completed)
    receipt_path = world["listing"] / "morning_receipt.json"
    page_path = world["listing"] / "morning.html"
    if receipt_path.is_file():
        write(evidence / "morning_receipt.json", receipt_path.read_text(encoding="utf-8"))
    if page_path.is_file():
        write(evidence / "morning.html", page_path.read_text(encoding="utf-8"))
    feature = "morning-today" if today else "morning-stop"
    write(evidence / "feature.txt", feature + "\n")
    if not receipt_path.is_file() or not page_path.is_file():
        return fail(evidence, "morning did not write receipt and page into the scratch listing dir")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    page = page_path.read_text(encoding="utf-8")
    if today:
        if completed.returncode != 0 or receipt.get("label") != "TODAY":
            return fail(evidence, f"morning-today want exit 0 label TODAY, got {completed.returncode} {receipt.get('label')}")
        if "文件齐，最后一根是 2026-09-24" not in page or "<table>" not in page or EQUITY not in page:
            return fail(evidence, "morning-today page is missing the ready line, the table, or SH510300")
        if "missing_triggers" in receipt:
            return fail(evidence, "morning-today reported missing triggers")
        print(f"drive: morning-today TODAY {page_path}")
        return 0
    if completed.returncode != 1 or receipt.get("label") != "STOP":
        return fail(evidence, f"morning-stop want exit 1 label STOP, got {completed.returncode} {receipt.get('label')}")
    if "STOP 这页不是今天" not in page or "<table>" in page:
        return fail(evidence, "morning-stop page did not hide the short list")
    print(f"drive: morning-stop STOP {page_path}")
    return 0


def drive_dispatch(
    root: Path,
    scratch: Path,
    evidence: Path,
    args: list[str],
    feature: str,
    want: int,
    needles: list[str],
    stream: str,
) -> int:
    completed = run_cli(root, scratch, args)
    command = [sys.executable, "-m", "etf_daily", *args]
    save_process(evidence, command, completed)
    write(evidence / "feature.txt", feature + "\n")
    text = completed.stdout if stream == "stdout" else completed.stderr
    missing = [needle for needle in needles if needle not in text]
    if completed.returncode != want or missing:
        return fail(evidence, f"{feature} want exit {want} on {stream}; missing {missing}")
    print(f"drive: {feature} exit {completed.returncode}")
    return 0


def drive_rules7(root: Path, scratch: Path, evidence: Path) -> int:
    write(evidence / "feature.txt", "rules7\n")
    listing = os.environ.get("ETF_DAILY_RULES7_LISTING", "").strip()
    if not listing:
        reason = (
            "rules7 unmet precondition: the verification seed has no equity from-listing HTML batch. "
            "Copy one into the scratch directory and set ETF_DAILY_RULES7_LISTING to that copy. "
            "Do not point this at the live PLOTLY_ROOT; rules7 writes the checklist into the listing directory."
        )
        return fail(evidence, reason)
    path = Path(listing).resolve()
    if scratch.resolve() not in path.parents:
        return fail(evidence, f"rules7 refuse: {path} is outside the scratch instance {scratch}")
    args = ["rules7", "--listing-dir", str(path), "--jobs", "1"]
    completed = run_cli(root, scratch, args)
    save_process(evidence, [sys.executable, "-m", "etf_daily", *args], completed)
    written = sorted(path.glob("rules7_checklist_*.csv"))
    markdown = [item.with_suffix(".md") for item in written if item.with_suffix(".md").is_file()]
    skipped = list(path.glob("rules7_checklist_*_skipped.csv"))
    if completed.returncode != 0 or not written or not markdown or skipped:
        return fail(
            evidence,
            "rules7 did not exit 0 with a checklist csv and md and zero skipped names. "
            f"exit={completed.returncode} csv={len(written)} md={len(markdown)} skipped={len(skipped)}",
        )
    for item in written + markdown:
        write(evidence / item.name, item.read_text(encoding="utf-8"))
    print(f"drive: rules7 {written[0]}")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: drive.py morning-today|morning-stop|command-list|unknown-command|rules7", file=sys.stderr)
        return 2
    feature = sys.argv[1]
    rid = run_id()
    root = repo_root()
    scratch = scratch_for(rid)
    evidence = evidence_for(rid)
    evidence.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    write(scratch / ".verify-etf-daily", rid + "\n")
    write(evidence / "instance.txt", str(scratch.resolve()) + "\n")
    os.environ["ETF_DAILY_VERIFY_ROOT"] = str(scratch.resolve())
    if feature == "morning-today":
        return drive_morning(root, scratch, evidence, today=True)
    if feature == "morning-stop":
        return drive_morning(root, scratch, evidence, today=False)
    if feature == "command-list":
        return drive_dispatch(
            root,
            scratch,
            evidence,
            [],
            "command-list",
            0,
            ["etf-daily commands:", "morning", "rules7"],
            "stdout",
        )
    if feature == "unknown-command":
        return drive_dispatch(
            root,
            scratch,
            evidence,
            ["not-a-command"],
            "unknown-command",
            2,
            ["unknown command: not-a-command", "etf-daily commands:"],
            "stderr",
        )
    if feature == "rules7":
        return drive_rules7(root, scratch, evidence)
    print(f"drive: unknown feature {feature}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
