"""Top-level orchestrator for generating ``cluster_mapping_selected.txt``.

Replaces ``2_filter/0.1run_all_fund_herc.py``. Runs the two core stages:

1. ``select`` — produce ``cluster_mapping.csv`` and a dated
   ``cluster_mapping_selected_YYYYMMDD.csv`` via :mod:`pool_builder.selector`.
   The hand-maintained CSV is left alone unless ``--auto-selected-suffix -``.
2. ``filter-txt`` — turn the selected CSV into the canonical instruments
   ``cluster_mapping_selected.txt`` via :mod:`pool_builder.filter_txt`.

Optional stages that depended on ``cluster_pool_rolling_eval/`` (one-shot
forward evaluation + auto-apply best pool) are out of scope of this package;
a thin hook is provided via ``--production-eval-cmd`` / ``--production-apply-cmd``
to keep the door open without hard-coding a missing repo path.
"""
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from . import constants as C
from .filter_txt import filter_all_txt
from .selector import select_pool

# Explicit values that write the hand-maintained CSV instead of a dated file.
_OVERWRITE_HAND_SUFFIXES = {"", "-", "none"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate cluster_mapping_selected.txt: select → filter_txt [→ optional one-shot eval/apply]"
    )
    parser.add_argument(
        "--shared-config",
        default=None,
        help="Path to shared_filter_config.json (default: src/etf_daily/pool/shared_filter_config.json)",
    )
    parser.add_argument(
        "--inception-cutoff",
        default=None,
        help="Override fund-inception cutoff date (default: test_period[1] from shared config)",
    )
    parser.add_argument(
        "--skip-select",
        action="store_true",
        help="Skip the clustering/selection stage (reuse existing cluster_mapping_selected.csv)",
    )
    parser.add_argument(
        "--skip-filter-txt",
        action="store_true",
        help="Skip the canonical-txt stage",
    )
    parser.add_argument(
        "--auto-selected-suffix",
        default=None,
        metavar="YYYYMMDD",
        help=(
            "Write machine-selected rows to cluster_mapping_selected_{suffix}.csv under "
            f"{C.OUT_DIR} and do not overwrite {C.CSV_SELECTED_OUT}. "
            "Default: today's YYYYMMDD. Pass '-' to write the hand-maintained CSV directly."
        ),
    )
    parser.add_argument(
        "--csv-path",
        default=C.CSV_SELECTED_OUT,
        help=f"Input CSV for filter-txt stage (default: {C.CSV_SELECTED_OUT})",
    )
    parser.add_argument(
        "--all-path",
        default=C.DEFAULT_ALL_TXT,
        help=f"qlib all.txt path (default: {C.DEFAULT_ALL_TXT})",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help=(
            "Output canonical txt. Defaults to "
            f"{C.DEFAULT_CANONICAL_TXT} when --csv-path is left at its default, "
            "else <csv_path>.with_suffix('.txt')."
        ),
    )
    parser.add_argument(
        "--code-column",
        default=None,
        help="Explicit code column name in --csv-path.",
    )
    parser.add_argument(
        "--production-eval-cmd",
        default=None,
        help=(
            "Optional shell command for the one-shot production evaluation stage "
            "(e.g. 'python /path/to/production_cluster_pool_eval.py --eval-start 2025-04-01 "
            "--eval-end 2026-03-31'). If unset, the stage is skipped."
        ),
    )
    parser.add_argument(
        "--production-apply-cmd",
        default=None,
        help=(
            "Optional shell command for the production apply stage "
            "(e.g. 'python /path/to/production_cluster_pool_apply.py'). If unset, skipped."
        ),
    )
    return parser


def resolve_auto_selected_suffix(raw: str | None, *, today: str) -> str | None:
    """Return a dated suffix, or None to write the hand-maintained CSV.

    ``raw is None`` means the flag was omitted, which defaults to ``today``.
    ``-`` / ``none`` / empty write the hand-maintained file.
    """
    if raw is None:
        return today
    text = str(raw).strip()
    if text.lower() in _OVERWRITE_HAND_SUFFIXES:
        return None
    return text


def seed_hand_selected_if_missing(hand_path: Path, dated_path: Path) -> bool:
    """Copy the dated pool onto the hand path when the hand file does not exist yet."""
    if hand_path.is_file() or not dated_path.is_file():
        return False
    hand_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dated_path, hand_path)
    print(
        f"[INFO] Seeded {hand_path} from {dated_path} "
        "because the hand-maintained pool did not exist."
    )
    return True


def _run_shell(command: str, stage_name: str) -> None:
    print(f"\n== {stage_name} ==")
    print(command)
    completed = subprocess.run(shlex.split(command), check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Stage failed: {stage_name}, exit_code={completed.returncode}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    suffix = resolve_auto_selected_suffix(
        args.auto_selected_suffix,
        today=datetime.now().strftime("%Y%m%d"),
    )
    if not args.skip_select:
        print("== select ==")
        select_pool(
            shared_config_path=args.shared_config,
            inception_cutoff=args.inception_cutoff,
            auto_selected_suffix=suffix,
        )
        if suffix:
            seed_hand_selected_if_missing(
                Path(C.CSV_SELECTED_OUT),
                Path(C.dated_selected_csv_path(suffix)),
            )

    if not args.skip_filter_txt:
        print("\n== filter_txt ==")
        filter_all_txt(
            csv_path=args.csv_path,
            all_path=args.all_path,
            output_path=args.output_path,
            code_column=args.code_column,
        )

    if args.production_eval_cmd:
        _run_shell(args.production_eval_cmd, "production_one_shot_eval")

    if args.production_apply_cmd:
        _run_shell(args.production_apply_cmd, "apply_best_pool")

    print("\n[INFO] fund-pool pipeline completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
