#!/usr/bin/env python3
"""Generate adaptive HTML charts from each ETF's listing date through as-of.

Reuses frozen ``hold_up`` configs from the shared train cache (no retrain by
default). A name missing from that cache is trained and added to it. Pass
``--config-source-dir`` to copy configs from a specific directory instead.
Each symbol gets its own plot window starting at the first Qlib bar (or
``--start-date`` if given). Production default includes multi-scale fair-path
panels fig8–11 (1y / 6m / 3m / 1m); pass ``--fair-path-extra-trail-years off``
to disable.

Examples::

    # All pool codes, listing → 2026-08-13
    PYTHONPATH=. python src/etf_daily/plots/plot_adaptive_from_listing.py \\
      --as-of 2026-08-13

    # One symbol only
    PYTHONPATH=. python src/etf_daily/plots/plot_adaptive_from_listing.py \\
      --as-of 2026-08-13 --code SH513090

    # Custom plot window (Y axes fit this window; HTML also Y-rescales on X zoom)
    PYTHONPATH=. python src/etf_daily/plots/plot_adaptive_from_listing.py \\
      --as-of 2026-08-14 --start-date 2025-11-01 --end-date 2026-08-14 \\
      --code SZ159985 \\
      --config-source-dir ~/etf-daily-output/temp/plotly_outputs/20260814all_adaptive \\
      --html-out-dir ~/etf-daily-output/temp/plotly_outputs/20260814_from_listing

    # Strong incremental: reuse yesterday HTML, append one causal bar
    PYTHONPATH=. python src/etf_daily/plots/plot_adaptive_from_listing.py \\
      --as-of 2026-08-28 \\
      --config-source-dir ~/etf-daily-output/temp/plotly_outputs/20260828all_adaptive \\
      --html-out-dir ~/etf-daily-output/temp/plotly_outputs/20260828_from_listing \\
      --incremental-from ~/etf-daily-output/temp/plotly_outputs/20260827_from_listing \\
      --incremental-mode html

    # Daily wrapper (INCREMENTAL=1 default, auto-finds previous *_from_listing):
    #   AS_OF=2026-09-04 JOBS=8 PY=... ./scripts/daily_adaptive_from_listing.sh
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()), Path.cwd())
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from etf_daily.lib.adaptive_stage_common import (  # noqa: E402
    METHOD_IMPL_VERSION,
    PRIOR_K,
    REGIME_SELECT_LEGACY,
    TRADE_MODE_HOLD_UP,
    TRUTH_VERSION,
)
from etf_daily.hrp.hrp_cluster_router import DEFAULT_MEMBERSHIP_CSV  # noqa: E402
from etf_daily.lib.symbol_trend_board import load_cluster_mapping_codes  # noqa: E402
from etf_daily.paths import CLUSTER_MAPPING_SELECTED_TXT, PLOTLY_OUTPUTS_DIR  # noqa: E402

DEFAULT_VALIDATION_DIR = (
    _PROJECT_ROOT
    / "runtime/decision_packs/20260720/regime_transition_validation_q90_to0720"
)
DEFAULT_TRAIN_CUTOFF = "2026-04-01"
DEFAULT_SCORE_MODE = "expect_no_trade"
LISTING_PROBE_START = "2005-01-01"
DEFAULT_TRAIN_CACHE_DIR = PLOTLY_OUTPUTS_DIR / "_train_cache"
DEFAULT_LISTING_CACHE = PLOTLY_OUTPUTS_DIR / "_listing_dates.csv"


def _load_pm():
    from etf_daily.plots import plot_regime_transition_example as mod

    return mod


def _load_pool_main():
    from etf_daily.plots import plot_adaptive_stage_pool as mod

    return mod


def cache_tag(
    *,
    train_cutoff: str,
    trade_mode: str,
    score_mode: str,
    regime_mode: str,
) -> str:
    return (
        f"{train_cutoff.replace('-', '')}_{trade_mode}_{score_mode}_"
        f"{regime_mode}_{TRUTH_VERSION.replace('+', '-')}_{METHOD_IMPL_VERSION}"
    )


def resolve_config_source(
    explicit: Path | None,
    *,
    train_cache_dir: Path | None,
    cache_tag_value: str,
) -> tuple[Path, bool]:
    """Return ``(source_dir, allow_missing)``.

    An explicit directory must exist and every code is required. With no
    explicit directory, the source is ``train_cache_dir/<cache_tag>`` and a
    missing code is trained later.
    """
    if explicit is not None:
        p = explicit if explicit.is_absolute() else _PROJECT_ROOT / explicit
        if not p.exists():
            raise FileNotFoundError(f"config source missing: {p}")
        return p, False
    if train_cache_dir is None:
        raise FileNotFoundError(
            "no config source; pass --config-source-dir "
            "(shared train cache is disabled)"
        )
    root = (
        train_cache_dir
        if train_cache_dir.is_absolute()
        else _PROJECT_ROOT / train_cache_dir
    )
    return root / cache_tag_value, True


def seed_out_dir(
    out_dir: Path,
    source: Path,
    codes: list[str],
    *,
    tag: str,
    train_cutoff: str,
    retrain: bool,
    allow_missing: bool = False,
) -> None:
    """Copy frozen configs (+ train cache marker) so pool script reuses them.

    Always refresh from ``source`` when the source file exists. Skipping an
    existing ``out_dir/configs/{code}.json`` left stale methods after the
    source was retrained into the same html-out-dir. ``allow_missing`` is for
    the shared train cache: a code with no file yet is trained later.
    """
    cfg_dst = out_dir / "configs"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    src_cfg = source / "configs"
    missing: list[str] = []
    for code in codes:
        src = src_cfg / f"{code}.json"
        dst = cfg_dst / f"{code}.json"
        if src.exists():
            # Refresh even if dst exists (source is the frozen-method authority).
            shutil.copy2(src, dst)
        elif not dst.exists():
            missing.append(code)
    cache_name = f".train_cache_{tag}.json"
    src_cache = source / cache_name
    dst_cache = out_dir / cache_name
    if src_cache.exists():
        shutil.copy2(src_cache, dst_cache)
    elif not dst_cache.exists() and not retrain:
        # Minimal marker so pool reuse path can engage when configs exist.
        dst_cache.write_text(
            json.dumps(
                {
                    "train_cutoff": train_cutoff,
                    "n_codes": len(codes),
                    "seeded_from": str(source),
                    "trade_mode": TRADE_MODE_HOLD_UP,
                    "score_mode": DEFAULT_SCORE_MODE,
                    "regime_mode": REGIME_SELECT_LEGACY,
                    "truth_version": TRUTH_VERSION,
                    "method_impl_version": METHOD_IMPL_VERSION,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if missing and not retrain:
        if allow_missing:
            print(
                "[INFO] no frozen config yet for: "
                + ", ".join(missing)
                + " (will train)"
            )
        else:
            raise FileNotFoundError(
                "missing frozen configs for: "
                + ", ".join(missing)
                + f" (looked in {src_cfg}; pass --retrain to build)"
            )


def first_bar_date(pm, code: str, end_date: str) -> str:
    ohlcv = pm.load_qlib_ohlcv(
        code,
        LISTING_PROBE_START,
        end_date,
        init_qlib=False,
        lookback_calendar_days=0,
        clip_to_window=False,
        apply_qfq=False,
    )
    if ohlcv is None or ohlcv.empty:
        raise ValueError(f"no Qlib bars for {code} through {end_date}")
    d = pd.to_datetime(ohlcv["datetime"]).min()
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def load_listing_lookup(path: Path | None) -> dict[str, str]:
    """Load code→listing YYYY-MM-DD from a listing_dates.csv-like file."""
    if path is None:
        return {}
    p = path if path.is_absolute() else _PROJECT_ROOT / path
    if not p.is_file():
        return {}
    try:
        df = pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return {}
    if "code" not in df.columns or "listing" not in df.columns:
        return {}
    out: dict[str, str] = {}
    for _, r in df.iterrows():
        code = str(r["code"]).upper().strip()
        listing = str(r["listing"])[:10]
        if code and listing and listing.lower() not in {"nan", "none", ""}:
            out[code] = listing
    return out


def merge_listing_lookups(*lookups: dict[str, str]) -> dict[str, str]:
    """Later dicts override earlier ones for the same code."""
    out: dict[str, str] = {}
    for lu in lookups:
        out.update(lu)
    return out


def write_listing_cache(path: Path, lookup: dict[str, str]) -> None:
    p = path if path.is_absolute() else _PROJECT_ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"code": c, "listing": lookup[c]}
        for c in sorted(lookup)
    ]
    pd.DataFrame(rows).to_csv(p, index=False, encoding="utf-8-sig")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--as-of",
        default=None,
        help="plot end date YYYY-MM-DD (used if --end-date omitted; also for "
        "default config-source / out-dir naming)",
    )
    p.add_argument(
        "--start-date",
        default=None,
        help="plot window start YYYY-MM-DD; default = each symbol listing date "
        "(clamped to listing if earlier)",
    )
    p.add_argument(
        "--end-date",
        default=None,
        help="plot window end YYYY-MM-DD; default = --as-of",
    )
    p.add_argument(
        "--code",
        action="append",
        default=None,
        help="limit to one or more codes (repeatable); default = cluster pool",
    )
    p.add_argument(
        "--train-cutoff",
        default=DEFAULT_TRAIN_CUTOFF,
        help=f"frozen train cutoff (default {DEFAULT_TRAIN_CUTOFF})",
    )
    p.add_argument(
        "--config-source-dir",
        type=Path,
        default=None,
        help=(
            "directory with configs/ to reuse "
            "(default: shared train cache for this train cutoff)"
        ),
    )
    p.add_argument(
        "--html-out-dir",
        type=Path,
        default=None,
        help="output directory (default: {as_of}_from_listing, or "
        "{end}_from_listing_{start}_{end} when --start-date is set)",
    )
    p.add_argument("--validation-dir", type=Path, default=DEFAULT_VALIDATION_DIR)
    p.add_argument("--cluster-mapping", type=Path, default=None)
    p.add_argument("--live-snapshot", type=Path, default=None)
    p.add_argument("--max-codes", type=int, default=None)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument(
        "--hrp-membership-csv",
        type=Path,
        default=DEFAULT_MEMBERSHIP_CSV,
    )
    p.add_argument("--disable-ru-diag", action="store_true")
    p.add_argument(
        "--fair-path-extra-trail-years",
        type=str,
        default="1,0.5,0.25,1/12",
        help=(
            "extra fair-path trails after fig7=2y (default fig8–11: 1y,6m,3m,1m). "
            "Use off|none|0 to disable."
        ),
    )
    p.add_argument(
        "--incremental-mode",
        choices=("off", "html"),
        default="off",
        help="off=full rebuild (default). html=reuse yesterday from_listing HTML "
        "and append one bar (qfq/gap mismatch falls back to full).",
    )
    p.add_argument(
        "--incremental-from",
        type=Path,
        default=None,
        help="previous *_from_listing directory (required when --incremental-mode=html)",
    )
    p.add_argument(
        "--incremental-close-tol",
        type=float,
        default=1e-6,
        help="max relative close error on overlap to treat as qfq change",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel workers for per-code from_listing HTML (default 1 = sequential)",
    )
    p.add_argument(
        "--train-cache-dir",
        type=Path,
        default=None,
        help=(
            "shared pass1 config cache across AS_OF dirs "
            f"(default {DEFAULT_TRAIN_CACHE_DIR.name} under plotly_outputs; "
            "pass empty via shell off to disable)"
        ),
    )
    p.add_argument(
        "--listing-cache",
        type=Path,
        default=None,
        help=(
            "persistent code→listing CSV to skip Qlib first-bar probes "
            f"(default {DEFAULT_LISTING_CACHE.name} under plotly_outputs)"
        ),
    )
    p.add_argument(
        "--no-listing-cache",
        action="store_true",
        help="disable persistent listing-date cache",
    )
    p.add_argument(
        "--no-train-cache",
        action="store_true",
        help="disable shared train-cache-dir reuse",
    )
    return p.parse_args(argv)


_PARALLEL_LISTING_CTX: dict[str, Any] | None = None


def _newday_switch_row(
    oos: pd.DataFrame,
    rev: pd.DataFrame,
    evt: pd.DataFrame,
    code: str,
    end_date: str,
    start_date: str,
) -> pd.Series | None:
    """Overlay row for a same-day quantile switch, or None."""
    from etf_daily.lib.regime_transition_plot import build_overlay_frame

    try:
        overlay = build_overlay_frame(
            oos,
            rev,
            evt,
            code=code,
            start_date=start_date,
            end_date=end_date,
        )
    except (ValueError, KeyError):
        return None
    if overlay.empty or "quantile_switch" not in overlay.columns:
        return None
    end = pd.Timestamp(end_date).normalize()
    hit = overlay[pd.to_datetime(overlay["as_of"]).dt.normalize().eq(end)]
    hit = hit[hit["quantile_switch"].fillna(False).astype(bool)]
    if hit.empty:
        return None
    return hit.iloc[-1]


def compose_listing_title(
    *,
    name: str,
    code: str,
    close: pd.Series,
    start_date: str,
    end_date: str,
    cfg: dict,
    book: dict,
    reversal_note: str = "",
    provisional_note: str = "",
    oos: pd.DataFrame | None = None,
    rev: pd.DataFrame | None = None,
    evt: pd.DataFrame | None = None,
) -> str:
    """Full page title from the same pieces a full draw writes."""
    from etf_daily.lib.adaptive_stage_common import adaptive_book_title_html
    from etf_daily.lib.regime_transition_plot import (
        VOL_REGIME_CALM,
        VOL_REGIME_CLUSTER,
        VOL_REGIME_EXTREME,
        VOL_REGIME_NORMAL,
        build_confirmation_marker_frame,
        build_overlay_frame,
        compute_volatility_regime_frame,
    )
    from etf_daily.plots.plot_adaptive_stage_pool import build_adaptive_title_note
    from etf_daily.plots.plot_regime_transition_example import (
        regime_overlay_title_html,
        trend_note_html,
        trend_state_summary,
    )

    n_switch = n_early = n_final = 0
    if oos is not None and rev is not None and evt is not None:
        try:
            overlay = build_overlay_frame(
                oos, rev, evt, code=code, start_date=start_date, end_date=end_date
            )
            if "quantile_switch" in overlay.columns:
                n_switch = int(overlay["quantile_switch"].fillna(False).astype(bool).sum())
            confirm = build_confirmation_marker_frame(overlay)
            if not confirm.empty and "confirm_stage" in confirm.columns:
                n_early = int(confirm["confirm_stage"].eq("early").sum())
                n_final = int(confirm["confirm_stage"].eq("final").sum())
        except (ValueError, KeyError):
            pass
    n_cluster = n_extreme = n_calm = n_normal = 0
    try:
        vol = compute_volatility_regime_frame(close)
        if not vol.empty and "vol_regime" in vol.columns:
            n_cluster = int((vol["vol_regime"] == VOL_REGIME_CLUSTER).sum())
            n_extreme = int((vol["vol_regime"] == VOL_REGIME_EXTREME).sum())
            n_calm = int((vol["vol_regime"] == VOL_REGIME_CALM).sum())
            n_normal = int((vol["vol_regime"] == VOL_REGIME_NORMAL).sum())
    except (ValueError, KeyError):
        pass
    trend = trend_note_html(trend_state_summary(close, pd.Timestamp(end_date)))
    head = regime_overlay_title_html(
        title=f"{name}({code}) 分位切换与反转验证{provisional_note}{trend}",
        n_switch=n_switch,
        n_early=n_early,
        n_final=n_final,
        n_cluster=n_cluster,
        n_extreme=n_extreme,
        n_normal=n_normal,
        n_calm=n_calm,
    )
    stats = book.get("stats") or {
        "compound": book.get("compound"),
        "bh": book.get("bh"),
        "edge": book.get("edge"),
        "n": book.get("n_closed"),
        "win": book.get("win"),
    }
    note = build_adaptive_title_note(
        method=str(book.get("method") or cfg.get("method")),
        cfg=cfg,
        start_date=start_date,
        end_date=end_date,
        train_cutoff=str(cfg.get("train_cutoff") or start_date),
        policy_meta=cfg.get("self_train_policy") or {},
        baseline_method=str(book.get("baseline_method") or cfg.get("method")),
        baseline_diff=float(book.get("baseline_regime_diff") or 0.0),
        reversal_note=reversal_note,
        provisional_note=provisional_note,
    )
    return head + adaptive_book_title_html(
        title_note=note,
        stats=stats,
        seg_df=book.get("seg_df") if isinstance(book.get("seg_df"), pd.DataFrame) else pd.DataFrame(),
        open_mtm=book.get("open_mtm"),
    )


def _newday_switch_side(oos: pd.DataFrame, code: str, end_date: str) -> str | None:
    """Quantile-switch side for (code, end_date) from validation signals."""
    if oos is None or oos.empty or "quantile_switch" not in oos.columns:
        return None
    sub = oos[
        (oos["code"].astype(str).str.upper() == str(code).upper())
        & (pd.to_datetime(oos["as_of"]).dt.normalize() == pd.Timestamp(end_date))
    ]
    if sub.empty or not bool(sub["quantile_switch"].fillna(False).any()):
        return None
    side = str(sub.iloc[-1].get("switch_side") or "")
    return side if side in {"up", "down"} else None


def _newday_diamonds(rev: pd.DataFrame, code: str, end_date: str) -> list[dict[str, Any]]:
    """Confirmation diamonds whose knowable date (T+3/T+10) falls on end_date."""
    if rev is None or rev.empty:
        return []
    from etf_daily.lib.regime_transition_plot import (
        build_confirmation_marker_frame,
        build_overlay_frame,
    )

    code_u = str(code).upper()
    sub = rev[rev["code"].astype(str).str.upper() == code_u].copy()
    if sub.empty:
        return []
    end = pd.Timestamp(end_date).normalize()
    early_on = (
        pd.to_datetime(sub["early_confirmed_on"], errors="coerce")
        if "early_confirmed_on" in sub.columns
        else pd.Series(pd.NaT, index=sub.index)
    )
    final_on = (
        pd.to_datetime(sub["final_confirmed_on"], errors="coerce")
        if "final_confirmed_on" in sub.columns
        else pd.Series(pd.NaT, index=sub.index)
    )
    hit = sub[(early_on.dt.normalize() == end) | (final_on.dt.normalize() == end)]
    if hit.empty:
        return []
    # Reuse production expansion so marker kinds/labels match the full build.
    oos_stub = pd.DataFrame(
        {
            "as_of": pd.to_datetime(hit["as_of"]),
            "code": code_u,
            "quantile_switch": False,
        }
    )
    overlay = build_overlay_frame(
        oos_stub,
        hit,
        pd.DataFrame(),
        code=code_u,
        start_date=str(hit["as_of"].min())[:10],
        end_date=end_date,
    )
    conf = build_confirmation_marker_frame(overlay)
    if conf.empty:
        return []
    conf = conf[pd.to_datetime(conf["as_of"]).dt.normalize() == end]
    out: list[dict[str, Any]] = []
    for _, row in conf.iterrows():
        post = row.get("post_ret")
        post_s = f"{float(post):+.2%}" if pd.notna(post) else "n/a"
        out.append(
            dict(
                reversal_marker=str(row.get("reversal_marker") or ""),
                row=row,
                hover=(
                    f"确认日={end_date}<br>拐点日={pd.Timestamp(row['origin_as_of']).date()}"
                    f"<br>验证={row.get('reversal_label')}<br>post={post_s}"
                ),
            )
        )
    return out


def _process_one_listing_code(
    code: str,
    *,
    pool,
    pm,
    ev,
    rt: dict[str, Any],
    out_dir: Path,
    end_date: str,
    as_of: str,
    train_cutoff: str,
    start_override: str | None,
    listing_lookup: dict[str, str],
    incremental_mode: str,
    prev_listing: Path | None,
    incremental_close_tol: float,
    fair_path_extra_trail_years: str,
) -> tuple[str, dict | None, dict | None, str | None]:
    from etf_daily.lib.incremental_from_listing import (
        is_listing_overlay,
        ohlcv_fingerprint,
        try_incremental_html,
        write_book_csvs,
    )

    listing = listing_lookup.get(code)
    if not listing:
        listing = first_bar_date(pm, code, end_date)
    if start_override:
        plot_start = max(pd.Timestamp(start_override), pd.Timestamp(listing))
        plot_start = plot_start.strftime("%Y-%m-%d")
    else:
        plot_start = listing
    if pd.Timestamp(plot_start) > pd.Timestamp(end_date):
        raise ValueError(
            f"empty window: start={plot_start} > end={end_date} "
            f"(listing={listing})"
        )
    ohlcv = pool._load_ohlcv(pm, code, end_date, train_cutoff=train_cutoff)
    # Apply provisional intraday bar BEFORE the incremental branch too;
    # otherwise try_incremental_html sees only EOD data and reports "same".
    live = rt.get("live")
    if live is not None and not live.empty:
        from etf_daily.lib.regime_transition_live_snapshot import (
            apply_live_snapshot_to_ohlcv,
        )

        ohlcv = apply_live_snapshot_to_ohlcv(ohlcv, live, code=code, as_of=end_date)
    last_bar_warn = _qlib_last_bar_warn(ohlcv, end_date)
    cfg = rt["configs"][code]
    name = rt["name_map"].get(code) or code
    summary_row: dict[str, Any] | None = None
    used_incr = False
    fallback_reason: str | None = None
    if incremental_mode == "html" and prev_listing is not None:
        book = write_book_csvs(
            pool=pool,
            code=code,
            cfg=cfg,
            ohlcv=ohlcv,
            start_date=plot_start,
            end_date=end_date,
            out_dir=out_dir,
            ev=ev,
            hrp_mode_by_code=rt["hrp_mode_by_code"],
            enable_ru_diag=bool(rt["enable_ru_diag"]),
            enable_shallow_up_trade=bool(rt["enable_shallow_up_trade"]),
            name=name,
        )
        title_text = None
        switch_row = None
        try:
            work = ohlcv if "datetime" in ohlcv.columns else ohlcv.reset_index()
            if "datetime" not in work.columns and "index" in work.columns:
                work = work.rename(columns={"index": "datetime"})
            close = pd.to_numeric(
                work.set_index(pd.to_datetime(work["datetime"]))["$close"],
                errors="coerce",
            )
            title_text = compose_listing_title(
                name=name,
                code=code,
                close=close,
                start_date=plot_start,
                end_date=end_date,
                cfg=cfg,
                book=book,
                reversal_note=str(rt.get("reversal_note") or ""),
                oos=rt["oos"],
                rev=rt["rev"],
                evt=rt["evt"],
            )
            switch_row = _newday_switch_row(
                rt["oos"], rt["rev"], rt["evt"], code, end_date, plot_start
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[title-skip] {code}: {exc}")
        html_out, reason = try_incremental_html(
            code=code,
            prev_dir=prev_listing,
            out_dir=out_dir,
            ohlcv=ohlcv,
            end_date=end_date,
            close_tol=float(incremental_close_tol),
            extra_trail_years=fair_path_extra_trail_years,
            aev=book.get("aev") or [],
            display_name=name,
            early_marks=book.get("agg_marks") or [],
            ed_marks=book.get("ed_marks") or [],
            ru_marks=book.get("ru_marks") or [],
            switch_side=_newday_switch_side(rt["oos"], code, end_date),
            diamonds=_newday_diamonds(rt["rev"], code, end_date),
            rv20_anchor=(
                rt.get("rv20_bond_anchor")
                if pool.is_defensive_code(code)
                else rt.get("rv20_anchor")
            ),
            rv5_anchor=(
                rt.get("rv5_bond_anchor")
                if pool.is_defensive_code(code)
                else rt.get("rv5_anchor")
            ),
            erp_ann=(
                float(pool.BOND_ERP_ANN) if pool.is_defensive_code(code) else None
            ),
            nav_last=book.get("nav_last"),
            seg_df=book.get("seg_df"),
            switch_row=switch_row,
            title_text=title_text,
        )
        if html_out is not None and reason in {"ok", "same"}:
            used_incr = True
            summary_row = dict(book)
            summary_row.pop("aev", None)
            summary_row.pop("nav_last", None)
            summary_row.pop("agg_marks", None)
            summary_row.pop("ed_marks", None)
            summary_row.pop("ru_marks", None)
            summary_row.pop("seg_df", None)
            summary_row.pop("stats", None)
            summary_row.pop("open_mtm", None)
            summary_row["out"] = html_out.name
            summary_row["_incr_reason"] = reason
            if last_bar_warn:
                summary_row["_last_bar_warn"] = last_bar_warn
        else:
            fallback_reason = reason
    if not used_incr:
        summary_row = pool.oos_one(
            code=code,
            cfg=cfg,
            ohlcv=ohlcv,
            start_date=plot_start,
            end_date=end_date,
            ev=ev,
            pm=pm,
            oos=rt["oos"],
            rev=rt["rev"],
            evt=rt["evt"],
            name_map=rt["name_map"],
            out_dir=out_dir,
            live_snapshot=rt["live"],
            hrp_mode_by_code=rt["hrp_mode_by_code"],
            enable_ru_diag=bool(rt["enable_ru_diag"]),
            enable_shallow_up_trade=bool(rt["enable_shallow_up_trade"]),
            rv20_anchor=rt["rv20_anchor"],
            rv5_anchor=rt["rv5_anchor"],
            rv20_bond_anchor=rt.get("rv20_bond_anchor"),
            rv5_bond_anchor=rt.get("rv5_bond_anchor"),
            fair_path_extra_trail_years=fair_path_extra_trail_years,
            reversal_note=rt.get("reversal_note", ""),
        )
        if fallback_reason:
            summary_row["_fallback_reason"] = fallback_reason
        if last_bar_warn:
            summary_row["_last_bar_warn"] = last_bar_warn
    # Only record success after pool + HTML exist.
    htmls = [
        p
        for p in out_dir.glob(f"regime_transition_{code}_*_adaptive.html")
        if not is_listing_overlay(p.name)
    ]
    if not htmls:
        raise RuntimeError(f"no HTML for {code} under {out_dir}")
    listing_row = dict(
        code=code,
        listing=listing,
        plot_start=plot_start,
        plot_end=end_date,
        as_of=as_of,
        ohlcv_fp=ohlcv_fingerprint(ohlcv),
    )
    return code, listing_row, summary_row, None


def _init_parallel_listing_worker(ctx: dict[str, Any]) -> None:
    global _PARALLEL_LISTING_CTX
    _PARALLEL_LISTING_CTX = ctx
    pm = ctx["pm"]
    pm._init_qlib(None)


def _listing_one_worker(code: str) -> tuple[str, dict | None, dict | None, str | None]:
    ctx = _PARALLEL_LISTING_CTX
    if ctx is None:
        raise RuntimeError("parallel listing worker context not initialized")
    try:
        return _process_one_listing_code(
            code,
            pool=ctx["pool"],
            pm=ctx["pm"],
            ev=ctx["ev"],
            rt=ctx["rt"],
            out_dir=ctx["out_dir"],
            end_date=ctx["end_date"],
            as_of=ctx["as_of"],
            train_cutoff=ctx["train_cutoff"],
            start_override=ctx["start_override"],
            listing_lookup=ctx["listing_lookup"],
            incremental_mode=ctx["incremental_mode"],
            prev_listing=ctx["prev_listing"],
            incremental_close_tol=ctx["incremental_close_tol"],
            fair_path_extra_trail_years=ctx["fair_path_extra_trail_years"],
        )
    except Exception:  # noqa: BLE001
        return code, None, None, traceback.format_exc()


def _qlib_last_bar_warn(ohlcv: pd.DataFrame, end_date: str) -> str | None:
    """Warn when Qlib has no bar on ``end_date``.

    Incremental mode then copies yesterday's page under today's filename, and
    ``listing_dates.csv`` still records ``plot_end`` as the requested day.
    """
    if ohlcv is None or ohlcv.empty:
        return None
    if "datetime" in ohlcv.columns:
        last = pd.to_datetime(ohlcv["datetime"], errors="coerce").max()
    else:
        last = pd.to_datetime(pd.Index(ohlcv.index), errors="coerce").max()
    if pd.isna(last):
        return None
    last_day = pd.Timestamp(last).normalize()
    end = pd.Timestamp(end_date).normalize()
    if last_day < end:
        return (
            f"last Qlib bar {last_day.strftime('%Y-%m-%d')} "
            f"is before {end.strftime('%Y-%m-%d')}"
        )
    return None


def listing_page_path(out_dir: Path, code: str, end: str) -> Path | None:
    """Existing from-listing HTML for this end date, ignoring side overlays."""
    from etf_daily.lib.incremental_from_listing import is_listing_overlay

    end_tag = pd.Timestamp(end).strftime("%Y%m%d")
    code_u = str(code).upper()
    for path in out_dir.glob(f"regime_transition_{code_u}_*_{end_tag}_adaptive.html"):
        if is_listing_overlay(path.name):
            continue
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def listing_page_exists(out_dir: Path, code: str, end: str) -> bool:
    """True when a non-empty from-listing HTML already exists for this end date."""
    return listing_page_path(out_dir, code, end) is not None


def listing_codes_to_render(
    codes: list[str],
    out_dir: Path,
    end: str,
    listing_csv: Path | None,
    force: bool,
    stale_codes: set[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Codes still needing a listing pass, plus CSV rows kept for skipped codes.

    A code is skipped only when its page exists, ``listing_dates.csv`` has a row,
    and the page's ``end`` bar still matches official OHLCV. ``stale_codes`` are
    redrawn (incremental append when that mode is on, not a full history rebuild).
    ``force`` redraws every code and keeps nothing.
    """
    if force:
        return list(codes), []
    stale = {str(code).upper() for code in (stale_codes or set())}
    saved: dict[str, dict[str, Any]] = {}
    if listing_csv is not None and listing_csv.is_file():
        try:
            frame = pd.read_csv(listing_csv)
        except Exception:  # noqa: BLE001
            frame = pd.DataFrame()
        if "code" in frame.columns:
            for rec in frame.to_dict(orient="records"):
                key = str(rec.get("code") or "").strip().upper()
                if key:
                    saved[key] = rec
    render: list[str] = []
    kept: list[dict[str, Any]] = []
    for code in codes:
        key = str(code).upper()
        if key in saved and key not in stale and listing_page_exists(out_dir, key, end):
            kept.append(saved[key])
        else:
            render.append(code)
    return render, kept


def _run_listing_batch(
    *,
    codes: list[str],
    jobs: int,
    ctx: dict[str, Any],
    fail_fast: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    listing_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    n_codes = len(codes)

    def _record(
        code: str,
        listing_row: dict | None,
        summary_row: dict | None,
        err: str | None,
        idx: int,
    ) -> None:
        if err is None and listing_row is not None and summary_row is not None:
            clean_summary = {
                k: v for k, v in summary_row.items() if not str(k).startswith("_")
            }
            listing_rows.append(listing_row)
            summary_rows.append(clean_summary)
            incr = summary_row.get("_incr_reason")
            fallback = summary_row.get("_fallback_reason")
            last_bar_warn = summary_row.get("_last_bar_warn")
            if last_bar_warn:
                print(f"[WARN] {code}: {last_bar_warn}")
            if incr in {"ok", "same"}:
                print(f"[{idx}/{n_codes}] INCREMENT html {code} reason={incr}")
            elif fallback == "gap":
                print(
                    f"[{idx}/{n_codes}] FALLBACK full {code} reason=gap "
                    "(more than one new session; incremental appends only the next bar)"
                )
            elif fallback:
                print(f"[{idx}/{n_codes}] FALLBACK full {code} reason={fallback}")
            if "method" in clean_summary:
                print(
                    f"[{idx}/{n_codes}] OK {code} method={clean_summary.get('method')} "
                    f"listing={listing_row.get('listing')} "
                    f"window={listing_row.get('plot_start')}→{listing_row.get('plot_end')}"
                )
            elif not incr:
                print(
                    f"[{idx}/{n_codes}] OK {code} "
                    f"listing={listing_row.get('listing')} "
                    f"window={listing_row.get('plot_start')}→{listing_row.get('plot_end')}"
                )
        else:
            errors.append(dict(code=code, error=err or "unknown"))
            print(f"[{idx}/{n_codes}] FAIL {code}: {err}")
            if fail_fast:
                raise RuntimeError(f"from_listing failed for {code}: {err}")

    if jobs <= 1 or n_codes <= 1:
        for i, code in enumerate(codes, 1):
            try:
                code, listing_row, summary_row, err = _process_one_listing_code(
                    code,
                    pool=ctx["pool"],
                    pm=ctx["pm"],
                    ev=ctx["ev"],
                    rt=ctx["rt"],
                    out_dir=ctx["out_dir"],
                    end_date=ctx["end_date"],
                    as_of=ctx["as_of"],
                    train_cutoff=ctx["train_cutoff"],
                    start_override=ctx["start_override"],
                    listing_lookup=ctx["listing_lookup"],
                    incremental_mode=ctx["incremental_mode"],
                    prev_listing=ctx["prev_listing"],
                    incremental_close_tol=ctx["incremental_close_tol"],
                    fair_path_extra_trail_years=ctx["fair_path_extra_trail_years"],
                )
            except Exception:  # noqa: BLE001
                listing_row, summary_row, err = None, None, traceback.format_exc()
            try:
                _record(code, listing_row, summary_row, err, i)
            except RuntimeError:
                if not fail_fast:
                    raise
                print("[WARN] fail-fast stopped the batch; writing finished codes")
                return listing_rows, summary_rows, errors
        return listing_rows, summary_rows, errors

    done = 0
    try:
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=_init_parallel_listing_worker,
            initargs=(ctx,),
        ) as pool_exec:
            futs = {pool_exec.submit(_listing_one_worker, code): code for code in codes}
            for fut in as_completed(futs):
                code = futs[fut]
                try:
                    code, listing_row, summary_row, err = fut.result()
                except BrokenProcessPool as exc:
                    traceback.print_exc()
                    errors.append(dict(code=code, error=f"BrokenProcessPool: {exc}"))
                    print(
                        f"[WARN] process pool broke at {code}; "
                        f"keeping {len(listing_rows)} finished codes"
                    )
                    break
                done += 1
                try:
                    _record(code, listing_row, summary_row, err, done)
                except RuntimeError:
                    if fail_fast:
                        raise
    except BrokenProcessPool as exc:
        if not any(str(item.get("error", "")).startswith("BrokenProcessPool") for item in errors):
            traceback.print_exc()
            errors.append(dict(code="", error=f"BrokenProcessPool: {exc}"))
            print(
                f"[WARN] process pool broke; keeping {len(listing_rows)} finished codes"
            )
    except RuntimeError:
        if not fail_fast:
            raise
        print("[WARN] fail-fast stopped the batch; writing finished codes")
    return listing_rows, summary_rows, errors


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    end_raw = args.end_date or args.as_of
    if not end_raw:
        raise SystemExit("need --end-date or --as-of")
    end_date = pd.Timestamp(end_raw).strftime("%Y-%m-%d")
    # Prefer --as-of for naming/config discovery when present; else end_date.
    as_of = pd.Timestamp(args.as_of or end_date).strftime("%Y-%m-%d")
    as_of_tag = pd.Timestamp(as_of).strftime("%Y%m%d")
    end_tag = pd.Timestamp(end_date).strftime("%Y%m%d")
    start_override = (
        pd.Timestamp(args.start_date).strftime("%Y-%m-%d") if args.start_date else None
    )
    custom_window = start_override is not None
    train_cutoff = pd.Timestamp(args.train_cutoff).strftime("%Y-%m-%d")
    trade_mode = TRADE_MODE_HOLD_UP
    score_mode = DEFAULT_SCORE_MODE
    regime_mode = REGIME_SELECT_LEGACY
    tag = cache_tag(
        train_cutoff=train_cutoff,
        trade_mode=trade_mode,
        score_mode=score_mode,
        regime_mode=regime_mode,
    )

    out_dir = args.html_out_dir
    if out_dir is None:
        if custom_window:
            start_tag = pd.Timestamp(start_override).strftime("%Y%m%d")
            out_dir = (
                PLOTLY_OUTPUTS_DIR
                / f"{end_tag}_from_listing_{start_tag}_{end_tag}"
            )
        else:
            out_dir = PLOTLY_OUTPUTS_DIR / f"{as_of_tag}_from_listing"
    out_dir = out_dir if out_dir.is_absolute() else _PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = (
        Path(args.cluster_mapping)
        if args.cluster_mapping
        else Path(CLUSTER_MAPPING_SELECTED_TXT)
    )
    if not mapping.is_absolute():
        mapping = _PROJECT_ROOT / mapping
    codes = [c.upper() for c in (args.code or [])] or list(
        load_cluster_mapping_codes(mapping)
    )
    if args.max_codes:
        codes = codes[: int(args.max_codes)]
    if not codes:
        raise SystemExit("no codes to plot")

    train_cache_dir: Path | None = None
    if not args.no_train_cache:
        if args.train_cache_dir is not None:
            train_cache_dir = args.train_cache_dir
        else:
            train_cache_dir = DEFAULT_TRAIN_CACHE_DIR
    source, allow_missing = resolve_config_source(
        args.config_source_dir,
        train_cache_dir=train_cache_dir,
        cache_tag_value=tag,
    )
    print(f"[INFO] as_of={as_of} end_date={end_date} train_cutoff={train_cutoff}")
    print(f"[INFO] start_date={'listing' if not start_override else start_override}")
    print(f"[INFO] config_source={source}")
    print(f"[INFO] html_out_dir={out_dir}")
    print(f"[INFO] codes={len(codes)} jobs={args.jobs}")
    print(f"[INFO] incremental_mode={args.incremental_mode}")
    prev_listing: Path | None = None
    if args.incremental_mode == "html":
        if args.incremental_from is None:
            raise SystemExit("html incremental requires --incremental-from")
        prev_listing = args.incremental_from
        if not prev_listing.is_absolute():
            prev_listing = _PROJECT_ROOT / prev_listing
        if not prev_listing.is_dir():
            raise SystemExit(f"incremental-from missing: {prev_listing}")
        print(f"[INFO] incremental_from={prev_listing}")

    seed_out_dir(
        out_dir,
        source,
        codes,
        tag=tag,
        train_cutoff=train_cutoff,
        retrain=bool(args.retrain),
        allow_missing=allow_missing,
    )

    pool = _load_pool_main()
    listing_cache_path: Path | None = None
    if not args.no_listing_cache:
        if args.listing_cache is not None:
            listing_cache_path = (
                args.listing_cache
                if args.listing_cache.is_absolute()
                else _PROJECT_ROOT / args.listing_cache
            )
        else:
            listing_cache_path = DEFAULT_LISTING_CACHE
    persistent_lookup = load_listing_lookup(listing_cache_path)
    prev_lookup: dict[str, str] = {}
    if prev_listing is not None:
        prev_lookup = load_listing_lookup(prev_listing / "listing_dates.csv")
    # Prefer previous run's listing_dates over persistent cache for codes present
    # in both; newly discovered dates fill gaps at end of batch.
    listing_lookup = merge_listing_lookups(persistent_lookup, prev_lookup)
    if listing_lookup:
        print(
            f"[INFO] listing_lookup codes={len(listing_lookup)} "
            f"(cache={len(persistent_lookup)} prev={len(prev_lookup)})"
        )

    rt = pool.prepare_adaptive_runtime(
        end=end_date,
        start=end_date,
        train_cutoff=train_cutoff,
        out_dir=out_dir,
        codes=codes,
        validation_dir=args.validation_dir,
        cluster_mapping=args.cluster_mapping,
        live_snapshot=args.live_snapshot,
        prior_k=float(PRIOR_K),
        score_mode_name=score_mode,
        regime_mode=regime_mode,
        trade_mode=trade_mode,
        retrain=bool(args.retrain),
        fail_fast=bool(args.fail_fast),
        hrp_membership_csv=args.hrp_membership_csv,
        disable_ru_diag=bool(args.disable_ru_diag),
        enable_shallow_up_trade=False,
        train_cache_dir=train_cache_dir,
    )
    pm = rt["pm"]
    ev = rt["ev"]

    listing_ctx = dict(
        pool=pool,
        pm=pm,
        ev=ev,
        rt=rt,
        out_dir=out_dir,
        end_date=end_date,
        as_of=as_of,
        train_cutoff=train_cutoff,
        start_override=start_override,
        listing_lookup=listing_lookup,
        incremental_mode=args.incremental_mode,
        prev_listing=prev_listing,
        incremental_close_tol=float(args.incremental_close_tol),
        fair_path_extra_trail_years=args.fair_path_extra_trail_years,
    )

    force_redraw = bool(args.retrain) or args.live_snapshot is not None
    stale_codes: set[str] = set()
    verified_fp: dict[str, str] = {}
    if not force_redraw:
        pages = {
            code: path
            for code in codes
            if (path := listing_page_path(out_dir, code, end_date)) is not None
        }
        if pages:
            from etf_daily.lib.incremental_from_listing import (
                END_BAR_MATCH_TOL,
                stale_end_bar_codes,
            )

            def _official_ohlcv(code: str):
                return pool._load_ohlcv(
                    pm, code, end_date, train_cutoff=train_cutoff
                )

            saved_fp: dict[str, str] = {}
            listing_csv = out_dir / "listing_dates.csv"
            if listing_csv.is_file():
                try:
                    saved_frame = pd.read_csv(listing_csv)
                except Exception:  # noqa: BLE001
                    saved_frame = pd.DataFrame()
                if {"code", "ohlcv_fp"}.issubset(saved_frame.columns):
                    for code_val, fp_val in zip(
                        saved_frame["code"], saved_frame["ohlcv_fp"], strict=False
                    ):
                        if pd.notna(fp_val) and str(fp_val).strip():
                            saved_fp[str(code_val).strip().upper()] = str(fp_val).strip()

            stale_codes = stale_end_bar_codes(
                pages,
                _official_ohlcv,
                end_date,
                tol=END_BAR_MATCH_TOL,
                jobs=int(args.jobs),
                fingerprints=saved_fp,
                verified_fp=verified_fp,
            )
    if stale_codes:
        print(
            f"[INFO] redraw {len(stale_codes)} codes whose {end_date} bar "
            "differs from Qlib; incremental mode appends that bar only"
        )
    render_codes, kept_listing_rows = listing_codes_to_render(
        codes,
        out_dir,
        end_date,
        out_dir / "listing_dates.csv",
        force_redraw,
        stale_codes,
    )
    if kept_listing_rows:
        print(
            f"[INFO] skip {len(kept_listing_rows)} codes with existing listing HTML "
            f"for {end_date}"
        )
        if verified_fp:
            for row in kept_listing_rows:
                key = str(row.get("code") or "").strip().upper()
                if key in verified_fp:
                    row["ohlcv_fp"] = verified_fp[key]

    try:
        listing_rows, summary_rows, errors = _run_listing_batch(
            codes=render_codes,
            jobs=int(args.jobs),
            ctx=listing_ctx,
            fail_fast=bool(args.fail_fast),
        )
    except Exception:
        traceback.print_exc()
        return 1

    listing_out = pd.DataFrame(kept_listing_rows + listing_rows)
    if not listing_out.empty and "code" in listing_out.columns:
        listing_out["code"] = listing_out["code"].astype(str).str.upper()
        listing_out = listing_out.drop_duplicates(subset=["code"], keep="last")
    listing_out.to_csv(out_dir / "listing_dates.csv", index=False, encoding="utf-8-sig")
    # Merge newly discovered listing dates into persistent cache.
    if listing_cache_path is not None and listing_rows:
        for row in listing_rows:
            c = str(row.get("code") or "").upper()
            listing = str(row.get("listing") or "")[:10]
            if c and listing:
                listing_lookup[c] = listing
        write_listing_cache(listing_cache_path, listing_lookup)
        print(f"[INFO] wrote listing cache n={len(listing_lookup)} -> {listing_cache_path}")
    if summary_rows:
        pool.write_merged_batch_summary(out_dir, pd.DataFrame(summary_rows))
    if errors:
        pd.DataFrame(errors).to_csv(
            out_dir / "from_listing_errors.csv", index=False, encoding="utf-8-sig"
        )
        pool.write_merged_batch_errors(
            out_dir,
            [dict(code=e["code"], phase="from_listing", error=e["error"]) for e in errors],
            clear_codes=[str(r.get("code")) for r in summary_rows],
        )
    elif summary_rows:
        pool.write_merged_batch_errors(
            out_dir,
            [],
            clear_codes=[str(r.get("code")) for r in summary_rows],
        )
    summary_path = out_dir / "batch_summary.csv"
    n_ok = len(codes) - len(errors)
    print(f"[OK] from_listing done ok={n_ok} fail={len(errors)} out={out_dir}")
    if summary_path.exists():
        try:
            n_sum = len(pd.read_csv(summary_path))
        except Exception:  # noqa: BLE001
            n_sum = -1
        print(f"[OK] batch_summary={summary_path} rows={n_sum}")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
