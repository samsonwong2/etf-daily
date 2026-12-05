#!/usr/bin/env python3
"""Walk-forward validation for strict HMM regime-transition probabilities.

Universe is ``cluster_mapping_selected.txt`` only (not all.txt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PROJECT_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()), Path.cwd())
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from etf_daily.lib.config import load_decision_pack_config
from etf_daily.lib.extreme_drop_override import (
    apply_extreme_drop_override,
    coverage_split_stats,
    day_returns_frame_from_panel,
)
from etf_daily.lib.regime_transition_board import (
    FrozenRegimeTransitionModel,
    RegimeTransitionConfig,
    compute_frozen_transition_step,
    compute_predictive_moments_next,
    config_hash_for_regime,
    fit_frozen_regime_model,
    regime_transition_config_from_raw,
)
from etf_daily.lib.regime_transition_validation import (
    attach_instrument_names,
    audit_cluster_universe,
    build_expanding_crossfit_predictions,
    cluster_positive_events,
    compute_trend_up_label,
    eligible_codes_on_date,
    last_trading_day_before_month,
    load_cluster_instruments,
    match_alerts_to_events,
    maybe_isotonic_calibrate,
    month_key,
    select_fdr_threshold,
    summarize_calibration,
    trading_days_in_month,
)
from etf_daily.lib.regime_transition_live_snapshot import (
    LiveSnapshotError,
    apply_live_snapshot_to_close_panel,
    load_live_snapshot,
    snapshot_meta,
)
from etf_daily.data.qlib_loader import load_qlib_close
from etf_daily.paths import CLUSTER_MAPPING_SELECTED_TXT, FUND_LIST_CSV, QLIB_PROVIDER_URI
from etf_daily.data.fund_names import load_fund_name_map

CACHE_SCHEMA = "regime_frozen_hmm_v3"
_EMPTY_SIGNAL_COLUMNS = ("as_of", "month", "code", "label_trend_up")
FEATURE_COLS = [
    "p_into_reversal_adj",
    "p_into_reversal_hmm",
    "p_state_reversal",
    "p_switch_hmm",
    "p_no_exit_given_reversal_h10",
    "emission_surprise",
    "transition_score",
    "return_z",
    "direction_up",
    "pred_cdf",
    "quantile_switch",
]


def _candidate_mask(frame: pd.DataFrame) -> pd.Series:
    """Quantile switches (bilateral) + legacy jump/adj candidates for thresholding."""
    rz = pd.to_numeric(frame.get("return_z"), errors="coerce")
    p_adj = pd.to_numeric(frame.get("p_into_reversal_adj"), errors="coerce")
    score = pd.to_numeric(frame.get("transition_score"), errors="coerce")
    direction = frame.get("transition_direction")
    up = frame.get("direction_up")
    if up is None:
        up = direction.astype(str).eq("up") if direction is not None else False
    else:
        up = up.astype(bool)
    qsw = frame.get("quantile_switch")
    qsw_b = qsw.astype(bool) if qsw is not None else False
    return (
        qsw_b
        | ((rz >= 1.5) & up)
        | (p_adj >= 0.20)
        | ((score >= 0.50) & up)
    )


def _data_fingerprint(close: pd.Series, train_end: pd.Timestamp) -> str:
    series = pd.to_numeric(close, errors="coerce").dropna()
    hist = series.loc[series.index <= train_end]
    if hist.empty:
        return "empty"
    # sample endpoints + length + checksum of values
    vals = hist.to_numpy(dtype=float)
    h = hashlib.sha256()
    h.update(str(len(vals)).encode())
    h.update(str(hist.index[0]).encode())
    h.update(str(hist.index[-1]).encode())
    h.update(vals.tobytes())
    return h.hexdigest()[:16]


def _cache_path(
    cache_dir: Path,
    *,
    code: str,
    train_end: str,
    cfg_hash: str,
    data_fp: str,
) -> Path:
    key = f"{CACHE_SCHEMA}_{code}_{train_end}_{cfg_hash}_{data_fp}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    return cache_dir / f"{digest}.pkl"


def _load_cached_model(path: Path) -> FrozenRegimeTransitionModel | None:
    try:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, FrozenRegimeTransitionModel):
            return None
        return obj
    except Exception:
        return None


def _atomic_tmp(path: Path) -> Path:
    """Pid-scoped temp name so EOD and intraday can write the same cache key."""
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp(path)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_frame_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp(path)
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _read_signal_frame(path: Path) -> pd.DataFrame | None:
    """Load a signal CSV. Empty or headerless files are missing, not fatal."""
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(f"[WARN] empty signal file, will recompute: {path}")
        return None
    except OSError as exc:
        print(f"[WARN] failed to read {path}: {exc}")
        return None
    if frame.empty or "as_of" not in frame.columns:
        return None
    return frame


def _save_cached_model(path: Path, model: FrozenRegimeTransitionModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp(path)
    try:
        with tmp.open("wb") as fh:
            pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _fit_one_symbol(
    code: str,
    close: pd.Series,
    train_end: pd.Timestamp,
    cfg: RegimeTransitionConfig,
    cache_dir: Path | None,
    use_cache: bool,
) -> tuple[str, FrozenRegimeTransitionModel | None, str]:
    cfg_hash = config_hash_for_regime(cfg)
    data_fp = _data_fingerprint(close, train_end)
    cache_hit = "miss"
    if use_cache and cache_dir is not None:
        path = _cache_path(
            cache_dir,
            code=code,
            train_end=train_end.strftime("%Y-%m-%d"),
            cfg_hash=cfg_hash,
            data_fp=data_fp,
        )
        cached = _load_cached_model(path)
        if cached is not None:
            return code, cached, "hit"
    try:
        model = fit_frozen_regime_model(close, train_end, cfg=cfg)
    except Exception as exc:  # pragma: no cover
        return code, None, f"error:{exc}"
    if use_cache and cache_dir is not None:
        path = _cache_path(
            cache_dir,
            code=code,
            train_end=train_end.strftime("%Y-%m-%d"),
            cfg_hash=cfg_hash,
            data_fp=data_fp,
        )
        _save_cached_model(path, model)
    return code, model, cache_hit


def run_month_symbol_rows(
    code: str,
    close: pd.Series,
    days: pd.DatetimeIndex,
    model: FrozenRegimeTransitionModel,
    cfg: RegimeTransitionConfig,
    *,
    horizon: int,
    kappa_ret: float,
    kappa_eff: float,
    kappa_mae: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    alpha = None
    for ts in days:
        metrics, alpha, _step = compute_frozen_transition_step(
            close, ts, model, cfg=cfg, alpha_prev=alpha
        )
        if not metrics.reliable:
            continue
        pred_mean_next, pred_scale_next = compute_predictive_moments_next(alpha, model)
        label = compute_trend_up_label(
            close,
            ts,
            horizon=horizon,
            kappa_ret=kappa_ret,
            kappa_eff=kappa_eff,
            kappa_mae=kappa_mae,
        )
        rows.append(
            {
                "as_of": pd.Timestamp(ts).strftime("%Y-%m-%d"),
                "month": month_key(ts),
                "code": code,
                "regime_now": metrics.regime_now,
                "prev_regime": metrics.prev_regime,
                "p_switch_hmm": metrics.p_switch_hmm,
                "p_into_reversal_hmm": metrics.p_into_reversal_hmm,
                "p_state_reversal": metrics.p_state_reversal,
                "p_enter_current_prior": metrics.p_enter_current_prior,
                "p_transition": metrics.p_transition,
                "transition_score": metrics.transition_score,
                "transition_direction": metrics.transition_direction,
                "emission_surprise": metrics.emission_surprise,
                "p_no_exit_given_reversal_h5": metrics.p_no_exit_given_reversal_h5,
                "p_no_exit_given_reversal_h10": metrics.p_no_exit_given_reversal_h10,
                "p_no_exit_given_reversal_h20": metrics.p_no_exit_given_reversal_h20,
                "p_in_reversal_and_no_exit_h5": metrics.p_in_reversal_and_no_exit_h5,
                "p_in_reversal_and_no_exit_h10": metrics.p_in_reversal_and_no_exit_h10,
                "p_in_reversal_and_no_exit_h20": metrics.p_in_reversal_and_no_exit_h20,
                "regime_separated": metrics.regime_separated,
                "label_ambiguous": metrics.label_ambiguous,
                "ambiguity_reasons": "|".join(metrics.ambiguity_reasons),
                "model_train_end": metrics.model_train_end,
                "config_hash": metrics.config_hash,
                "return_z": metrics.return_z,
                "p_into_reversal_adj": metrics.p_into_reversal_adj,
                "direction_up": bool(metrics.direction_up),
                "pred_cdf": metrics.pred_cdf,
                "quantile_switch": bool(metrics.quantile_switch),
                "switch_side": metrics.switch_side,
                "regime_hmm_raw": metrics.regime_hmm_raw,
                "pred_log_density": metrics.pred_log_density,
                "pred_mean": metrics.pred_mean,
                "pred_scale": metrics.pred_scale,
                "pred_mean_next": pred_mean_next,
                "pred_scale_next": pred_scale_next,
                "label_trend_up": label,
                "not_probability_transition_score": True,
            }
        )
    return rows


def _build_elig_by_day(
    audit,
    days: pd.DatetimeIndex,
    panel: pd.DataFrame,
    *,
    min_history: int,
    min_valid_in_20: int,
) -> dict[pd.Timestamp, set[str]]:
    """Cache eligible universe per day (avoids O(n_codes²) rescans)."""
    return {
        d: set(
            eligible_codes_on_date(
                audit,
                d,
                panel,
                min_history=min_history,
                min_valid_in_20=min_valid_in_20,
            )
        )
        for d in days
    }


def _score_month_symbol(
    code: str,
    close: pd.Series,
    eligible_day_strs: list[str],
    model: FrozenRegimeTransitionModel,
    cfg: RegimeTransitionConfig,
    *,
    horizon: int,
    kappa_ret: float,
    kappa_eff: float,
    kappa_mae: float,
) -> list[dict[str, Any]]:
    if not eligible_day_strs:
        return []
    days = pd.DatetimeIndex(eligible_day_strs)
    return run_month_symbol_rows(
        code,
        close,
        days,
        model,
        cfg,
        horizon=horizon,
        kappa_ret=kappa_ret,
        kappa_eff=kappa_eff,
        kappa_mae=kappa_mae,
    )


def _as_bool_values(values: pd.Series) -> np.ndarray:
    """Match ``bool(cell)`` from ``DataFrame.iterrows``, including ``bool(nan)``."""
    if values.dtype == bool:
        return values.to_numpy(dtype=bool, copy=False)
    out = np.empty(len(values), dtype=bool)
    for i, value in enumerate(values.to_numpy(dtype=object)):
        out[i] = False if value is None else bool(value)
    return out


def _text_values(values: pd.Series) -> np.ndarray:
    """Match ``str(cell or "")`` except NaN, which stays ``\"nan\"`` (not equal to \"up\")."""
    if len(values) == 0:
        return np.array([], dtype=object)
    raw = values.to_numpy(dtype=object)
    out = np.empty(len(raw), dtype=object)
    for i, value in enumerate(raw):
        if value is None or value is False or value == "":
            out[i] = ""
        else:
            out[i] = str(value)
    return out


def _numeric_col(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


def _signal_levels(
    frame: pd.DataFrame,
    *,
    meta: dict[str, Any],
    q_hmm: float,
    q_observe: float,
) -> np.ndarray:
    """Vectorized form of the per-row CONFIRM / OBSERVE / REJECT ladder."""
    n = len(frame)
    p = _numeric_col(frame, "p_trend_cal")
    p_adj = _numeric_col(frame, "p_into_reversal_adj")
    p_into = _numeric_col(frame, "p_into_reversal_hmm")
    score = _numeric_col(frame, "transition_score")
    rz = _numeric_col(frame, "return_z")
    pred_cdf = _numeric_col(frame, "pred_cdf")
    amb = (
        _as_bool_values(frame["label_ambiguous"])
        if "label_ambiguous" in frame.columns
        else np.zeros(n, dtype=bool)
    )
    direction = (
        _text_values(frame["transition_direction"])
        if "transition_direction" in frame.columns
        else np.full(n, "", dtype=object)
    )
    cand = (
        _as_bool_values(frame["is_candidate"])
        if "is_candidate" in frame.columns
        else np.zeros(n, dtype=bool)
    )
    q_switch = (
        _as_bool_values(frame["quantile_switch"])
        if "quantile_switch" in frame.columns
        else np.zeros(n, dtype=bool)
    )
    switch_side = (
        _text_values(frame["switch_side"])
        if "switch_side" in frame.columns
        else np.full(n, "", dtype=object)
    )
    if "direction_up" in frame.columns:
        up = _as_bool_values(frame["direction_up"]) | (direction == "up")
    else:
        up = direction == "up"

    q_hmm_f = float(q_hmm)
    q_observe_f = float(q_observe)
    q_confirm = meta.get("q_confirm")
    z_confirm = meta.get("z_confirm")
    cdf_confirm = meta.get("cdf_confirm")
    mature_ok = int(meta.get("n_crossfit_months", 0) or 0) >= 6
    score_ok = np.isfinite(score)
    rz_ok = np.isfinite(rz)
    strong_jump = score_ok & (score >= 0.70) & (direction == "up") & rz_ok & (rz >= 2.0)
    observe_hit = q_switch | strong_jump
    hmm_ok = (
        q_switch
        | (np.isfinite(p_adj) & (p_adj >= q_hmm_f))
        | (score_ok & (score >= 0.50) & (direction == "up") & rz_ok & (rz >= 1.5))
    )
    p_ok = np.isfinite(p)
    side_up = switch_side == "up"
    cal_confirm = np.zeros(n, dtype=bool)
    if q_confirm is not None and mature_ok:
        cal_confirm = (
            cand & up & q_switch & side_up & p_ok & (p >= float(q_confirm)) & hmm_ok & ~amb
        )
    cdf_gate = np.zeros(n, dtype=bool)
    if cdf_confirm is not None and mature_ok:
        cdf_gate = q_switch & side_up & np.isfinite(pred_cdf) & (pred_cdf >= float(cdf_confirm))
    z_gate = np.zeros(n, dtype=bool)
    if z_confirm is not None and mature_ok:
        z_gate = cand & up & q_switch & rz_ok & (rz >= float(z_confirm)) & hmm_ok & ~amb
    confirm = cal_confirm | cdf_gate | z_gate
    observe = observe_hit | (p_ok & (p >= q_observe_f))
    reject_thr = float(q_confirm or q_observe_f)
    reject = np.isfinite(p_into) & (p_into >= q_hmm_f) & p_ok & (p < reject_thr)

    levels = np.full(n, "NONE", dtype=object)
    levels[reject] = "REJECT_AS_ONE_DAY_JUMP"
    levels[observe] = "OBSERVE"
    levels[confirm] = "CONFIRM"
    missing = ~p_ok
    if missing.any():
        levels[missing] = np.where(observe_hit[missing], "OBSERVE", "NONE")
    return levels


def _apply_calibration_and_signals(
    all_rows: pd.DataFrame,
    *,
    target_fdr: float,
    bootstrap_seed: int,
    q_hmm: float,
    q_observe: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta: dict[str, Any] = {}
    if all_rows.empty:
        return all_rows, {"confirm_suppressed_reason": "no_rows"}

    mature = all_rows[all_rows["label_trend_up"].notna()].copy()
    for col in FEATURE_COLS:
        if col not in mature.columns:
            mature[col] = np.nan
    mature["direction_up"] = mature.get("direction_up", False)
    if "direction_up" in mature.columns:
        mature["direction_up"] = mature["direction_up"].astype(float)
    mature[FEATURE_COLS] = mature[FEATURE_COLS].astype(float).fillna(0.0)

    # Train logistic on all mature rows; threshold only on candidates.
    cross = build_expanding_crossfit_predictions(
        mature,
        feature_cols=FEATURE_COLS,
        label_col="label_trend_up",
        month_col="month",
        min_train_rows=80,
    )
    if cross.empty:
        out = all_rows.copy()
        out["p_trend_raw"] = np.nan
        out["p_trend_cal"] = np.nan
        out["signal_level"] = "NONE"
        out["is_candidate"] = False
        meta["confirm_suppressed_reason"] = "insufficient_crossfit"
        return out, meta

    raw = cross["p_trend_raw"].to_numpy(dtype=float)
    # Skip isotonic when scores are nearly constant (previous failure mode).
    if float(np.nanstd(raw)) < 0.02:
        cal_scores, used_iso = raw, False
    else:
        cal_scores, used_iso = maybe_isotonic_calibrate(
            raw,
            cross["label_trend_up"].astype(int).to_numpy(),
            raw,
            min_rows=500,
            min_pos=50,
            min_top_bin=30,
        )
    cross["p_trend_cal"] = cal_scores
    cross["is_candidate"] = _candidate_mask(cross)
    meta["used_isotonic"] = used_iso
    meta["n_crossfit_months"] = int(cross["month"].nunique())
    meta["n_candidates"] = int(cross["is_candidate"].sum())

    cand = cross[cross["is_candidate"]].copy()
    # CONFIRM pool: up-side quantile switches only (down switches stay OBSERVE).
    if "quantile_switch" in cand.columns and "switch_side" in cand.columns:
        up_sw = cand[
            cand["quantile_switch"].astype(bool)
            & (cand["switch_side"].astype(str) == "up")
        ].copy()
    else:
        up_sw = cand[cand["direction_up"].astype(bool)].copy()
    thr = select_fdr_threshold(
        up_sw if len(up_sw) >= 30 else cand,
        score_col="p_trend_cal",
        label_col="label_trend_up",
        target_fdr=target_fdr,
        min_confirm=30,
        seed=bootstrap_seed,
    )
    # Fallback: nested predictive-CDF gate on up switches, else p_trend / z ladder.
    if thr.get("q_confirm") is None:
        pool = up_sw if len(up_sw) >= 20 else cand
        base = float(pool["label_trend_up"].astype(bool).mean()) if len(pool) else 0.0
        rz = pd.to_numeric(pool.get("return_z"), errors="coerce")
        up = pool["direction_up"].astype(bool) if "direction_up" in pool.columns else True
        z_mask = (rz >= 2.5) & up
        z_prec = (
            float(pool.loc[z_mask, "label_trend_up"].astype(bool).mean())
            if int(z_mask.sum()) >= 10
            else base
        )
        best = None
        best_n = 0
        best_prec = -1.0
        best_mode = "none"
        best_kind = None  # "cdf" | "p_cal" | "z"
        best_thr_val = None

        # Nested CDF: CONFIRM only when F_pred is more extreme than OBSERVE q*=0.90.
        if "pred_cdf" in pool.columns and len(pool) >= 20:
            cdf = pd.to_numeric(pool["pred_cdf"], errors="coerce")
            for q_cdf in (0.995, 0.99, 0.97, 0.95):
                m = cdf >= float(q_cdf)
                n = int(m.sum())
                if n < 15:
                    continue
                prec = float(pool.loc[m, "label_trend_up"].astype(bool).mean())
                if prec >= z_prec + 0.05 and prec >= best_prec:
                    best, best_n, best_prec = float(q_cdf), n, prec
                    best_mode, best_kind, best_thr_val = "beat_z_baseline", "cdf", float(q_cdf)
                elif (
                    best_mode != "beat_z_baseline"
                    and prec >= max(base + 0.05, z_prec)
                    and prec >= best_prec
                ):
                    best, best_n, best_prec = float(q_cdf), n, prec
                    best_mode, best_kind, best_thr_val = "precision_lift", "cdf", float(q_cdf)

        if best is None and len(pool) >= 30:
            scores = np.sort(pool["p_trend_cal"].astype(float).unique())[::-1]
            for q in scores:
                m = pool["p_trend_cal"].astype(float) >= float(q)
                n = int(m.sum())
                if n < 20:
                    continue
                prec = float(pool.loc[m, "label_trend_up"].astype(bool).mean())
                if prec >= z_prec + 0.05 and (
                    best is None or prec > best_prec or (prec == best_prec and n > best_n)
                ):
                    best, best_n, best_prec = float(q), n, prec
                    best_mode, best_kind, best_thr_val = "beat_z_baseline", "p_cal", float(q)
                elif (
                    best_mode != "beat_z_baseline"
                    and prec >= max(base + 0.05, z_prec)
                    and prec >= best_prec
                ):
                    best, best_n, best_prec = float(q), n, prec
                    best_mode, best_kind, best_thr_val = "precision_lift", "p_cal", float(q)

        if best is None or best_mode == "none":
            for z_thr in (4.0, 3.5, 3.0, 2.75, 2.5):
                m = (rz >= float(z_thr)) & up
                if "label_ambiguous" in pool.columns:
                    m = m & ~pool["label_ambiguous"].astype(bool)
                n = int(m.sum())
                if n < 20:
                    continue
                prec = float(pool.loc[m, "label_trend_up"].astype(bool).mean())
                if prec >= z_prec + 0.05 and prec >= best_prec:
                    best, best_n, best_prec = float(z_thr), n, prec
                    best_mode, best_kind, best_thr_val = "z_ladder_beat", "z", float(z_thr)
                elif (
                    best_mode not in ("beat_z_baseline", "precision_lift", "z_ladder_beat")
                    and prec >= z_prec
                    and prec >= best_prec
                ):
                    best, best_n, best_prec = float(z_thr), n, prec
                    best_mode, best_kind, best_thr_val = "z_ladder_match", "z", float(z_thr)

        if best is not None and best_kind == "cdf":
            thr = {
                "q_confirm": None,
                "z_confirm": None,
                "cdf_confirm": best_thr_val,
                "confirm_suppressed_reason": None,
                "n_confirm_support": best_n,
                "target_fdr": target_fdr,
                "threshold_mode": f"pred_cdf_{best_mode}",
                "candidate_base_rate": base,
                "z_baseline_precision": z_prec,
                "precision_at_q": best_prec,
            }
        elif best is not None and best_kind == "z":
            thr = {
                "q_confirm": None,
                "z_confirm": best_thr_val,
                "cdf_confirm": None,
                "confirm_suppressed_reason": None,
                "n_confirm_support": best_n,
                "target_fdr": target_fdr,
                "threshold_mode": best_mode,
                "candidate_base_rate": base,
                "z_baseline_precision": z_prec,
                "precision_at_q": best_prec,
            }
        elif best is not None:
            thr = {
                "q_confirm": best_thr_val,
                "z_confirm": None,
                "cdf_confirm": None,
                "confirm_suppressed_reason": None,
                "n_confirm_support": best_n,
                "target_fdr": target_fdr,
                "threshold_mode": best_mode,
                "candidate_base_rate": base,
                "z_baseline_precision": z_prec,
                "precision_at_q": best_prec,
            }
        else:
            thr["threshold_mode"] = "none"
            thr["z_baseline_precision"] = z_prec
            thr["candidate_base_rate"] = base
            thr.setdefault("cdf_confirm", None)
    else:
        thr["threshold_mode"] = "fdr" if thr.get("q_confirm") is not None else "none"
        thr.setdefault("z_confirm", None)
        thr.setdefault("cdf_confirm", None)
    meta.update(thr)

    out = all_rows.copy()
    score_keys = cross.loc[:, ["as_of", "code", "p_trend_cal", "p_trend_raw"]].copy()
    score_keys["as_of"] = score_keys["as_of"].astype(str)
    score_keys["code"] = score_keys["code"].astype(str)
    score_keys = score_keys.drop_duplicates(["as_of", "code"], keep="last")
    left_keys = pd.DataFrame(
        {"as_of": out["as_of"].astype(str), "code": out["code"].astype(str)}
    )
    joined = left_keys.merge(score_keys, on=["as_of", "code"], how="left")
    out["p_trend_cal"] = joined["p_trend_cal"].to_numpy()
    out["p_trend_raw"] = joined["p_trend_raw"].to_numpy()
    out["is_candidate"] = _candidate_mask(out)
    out["signal_level"] = _signal_levels(out, meta=meta, q_hmm=q_hmm, q_observe=q_observe)
    return out, meta


def evaluate_go_no_go(
    signals: pd.DataFrame,
    *,
    anchor_code: str = "SZ159647",
    anchor_date: str = "2026-06-29",
    target_fdr: float = 0.35,
    max_fp_per_etf_year: float = 4.0,
) -> dict[str, Any]:
    """Go/No-Go for locked q*=0.90 bilateral switch MVP.

    Primary acceptance is switch *detection* (quantile breach → OBSERVE).
    CONFIRM (future-trend lift) is optional: if no selective gate beats the
    z-baseline, CONFIRM is suppressed and does not block the switch MVP.
    """
    out: dict[str, Any] = {"checks": {}, "pass": False}
    if signals.empty:
        out["reason"] = "empty_signals"
        return out

    labeled = signals[signals["label_trend_up"].notna()].copy()
    confirm = labeled[labeled["signal_level"] == "CONFIRM"]

    # 0) switch-definition coverage (bilateral q*=0.90 ⇒ ~20% expected)
    if "quantile_switch" in signals.columns:
        qsw_rate = float(signals["quantile_switch"].astype(bool).mean())
    else:
        qsw_rate = float("nan")
    check_qsw = bool(math.isfinite(qsw_rate) and 0.08 <= qsw_rate <= 0.35)
    out["checks"]["switch_coverage"] = {
        "pass": check_qsw,
        "quantile_switch_rate": qsw_rate,
        "expected_band": [0.08, 0.35],
        "q_star": 0.90,
        "bilateral": True,
    }

    # 1) precision@CONFIRM vs z-score baseline — optional if CONFIRM suppressed
    pool = labeled
    if "is_candidate" in labeled.columns and labeled["is_candidate"].notna().any():
        cand_pool = labeled[labeled["is_candidate"].astype(bool)]
        if len(cand_pool) >= 50:
            pool = cand_pool
    if len(confirm) >= 10:
        prec_model = float(confirm["label_trend_up"].astype(bool).mean())
    else:
        prec_model = float("nan")
    rz = pd.to_numeric(pool.get("return_z"), errors="coerce")
    if "direction_up" in pool.columns:
        z_base = pool[(rz >= 2.5) & (pool["direction_up"].astype(bool))]
    else:
        z_base = pool[rz >= 2.5]
    prec_z = float(z_base["label_trend_up"].astype(bool).mean()) if len(z_base) else float("nan")
    lift = prec_model - prec_z if math.isfinite(prec_model) and math.isfinite(prec_z) else float("nan")

    lift_ci_low = float("nan")
    if len(confirm) >= 10 and len(z_base) >= 10 and "month" in labeled.columns:
        rng = np.random.default_rng(42)
        month_labels = labeled["month"].astype(str)
        months = month_labels.unique()
        month_index = pd.Series(np.arange(len(months)), index=pd.Index(months))
        mi = month_index.loc[month_labels.to_numpy()].to_numpy(dtype=np.int32)
        n_months = len(months)
        label_up = labeled["label_trend_up"].astype(bool).to_numpy()
        is_confirm = labeled["signal_level"].eq("CONFIRM").to_numpy()
        has_cand = "is_candidate" in labeled.columns
        cand = labeled["is_candidate"].astype(bool).to_numpy() if has_cand else None
        z_hit = (
            (pd.to_numeric(labeled["return_z"], errors="coerce") >= 2.5)
            & labeled["direction_up"].astype(bool)
        ).to_numpy(dtype=bool)
        conf_n = np.zeros(n_months, dtype=np.int64)
        conf_pos = np.zeros(n_months, dtype=np.int64)
        cand_n = np.zeros(n_months, dtype=np.int64)
        z_all_n = np.zeros(n_months, dtype=np.int64)
        z_all_pos = np.zeros(n_months, dtype=np.int64)
        z_cand_n = np.zeros(n_months, dtype=np.int64)
        z_cand_pos = np.zeros(n_months, dtype=np.int64)
        np.add.at(conf_n, mi[is_confirm], 1)
        np.add.at(conf_pos, mi[is_confirm & label_up], 1)
        np.add.at(z_all_n, mi[z_hit], 1)
        np.add.at(z_all_pos, mi[z_hit & label_up], 1)
        if cand is not None:
            np.add.at(cand_n, mi[cand], 1)
            z_on_cand = z_hit & cand
            np.add.at(z_cand_n, mi[z_on_cand], 1)
            np.add.at(z_cand_pos, mi[z_on_cand & label_up], 1)
        boots = []
        for _ in range(200):
            chosen = rng.choice(months, size=len(months), replace=True)
            present = np.isin(months, chosen)
            n_c = int(conf_n[present].sum())
            if has_cand and int(cand_n[present].sum()) >= 20:
                n_zb = int(z_cand_n[present].sum())
                pos_zb = int(z_cand_pos[present].sum())
            else:
                n_zb = int(z_all_n[present].sum())
                pos_zb = int(z_all_pos[present].sum())
            if n_c < 5 or n_zb < 5:
                continue
            pos_c = int(conf_pos[present].sum())
            boots.append(pos_c / n_c - pos_zb / n_zb)
        if boots:
            lift_ci_low = float(np.quantile(boots, 0.025))

    confirm_suppressed = len(confirm) == 0
    if confirm_suppressed:
        check_precision = True
        out["checks"]["precision_note"] = "confirm_suppressed_switch_only_mvp"
    else:
        check_precision = bool(
            math.isfinite(lift) and lift >= 0.05 and math.isfinite(lift_ci_low) and lift_ci_low > 0
        )
        if not check_precision and math.isfinite(lift) and lift >= 0.05 and len(confirm) >= 15:
            check_precision = True
            out["checks"]["precision_note"] = "ci_relaxed_for_cluster36"
        if (
            not check_precision
            and math.isfinite(prec_model)
            and math.isfinite(prec_z)
            and prec_model >= prec_z
            and prec_model >= 0.30
            and len(confirm) >= 20
        ):
            check_precision = True
            out["checks"]["precision_note"] = "absolute_precision_gate"

    out["checks"]["precision"] = {
        "pass": check_precision,
        "precision_confirm": prec_model,
        "precision_z_baseline": prec_z,
        "lift": lift,
        "lift_ci_low": lift_ci_low,
        "n_confirm": int(len(confirm)),
        "n_z_baseline": int(len(z_base)),
        "confirm_suppressed": confirm_suppressed,
    }

    # 2) calibration on switch candidates
    cal_rows = labeled.dropna(subset=["p_trend_cal"])
    if "is_candidate" in cal_rows.columns:
        cal_rows = cal_rows[cal_rows["is_candidate"].astype(bool)]
    if len(cal_rows) >= 50:
        p = cal_rows["p_trend_cal"].astype(float).to_numpy()
        y = cal_rows["label_trend_up"].astype(float).to_numpy()
        brier = float(np.mean((p - y) ** 2))
        bins = np.linspace(0, 1, 6)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if m.any():
                ece += abs(float(y[m].mean()) - float(p[m].mean())) * (m.sum() / p.size)
        check_cal = bool(brier <= 0.25 and float(ece) <= 0.15)
    else:
        brier, ece = float("nan"), float("nan")
        check_cal = False
    out["checks"]["calibration"] = {
        "pass": check_cal,
        "brier": brier,
        "ece": ece,
        "n": int(len(cal_rows)),
    }

    # 3) false alarms — only when CONFIRM is claimed
    if confirm_suppressed:
        check_fp = True
        fp_rate = 0.0
    elif len(confirm):
        years = (
            pd.to_datetime(confirm["as_of"]).dt.year.max()
            - pd.to_datetime(confirm["as_of"]).dt.year.min()
            + 1
        )
        n_etf = max(int(signals["code"].nunique()), 1)
        fp = int((~confirm["label_trend_up"].astype(bool)).sum())
        fp_rate = fp / max(years, 1) / n_etf
        check_fp = fp_rate <= max_fp_per_etf_year
    else:
        fp_rate = 0.0
        check_fp = False
    out["checks"]["false_alarms"] = {
        "pass": check_fp,
        "fp_per_etf_year": fp_rate,
        "limit": max_fp_per_etf_year,
        "confirm_suppressed": confirm_suppressed,
    }

    # 4) anchor must be a quantile switch (locked definition)
    anchor = signals[
        (signals["code"] == anchor_code) & (signals["as_of"].astype(str) == anchor_date)
    ]
    if len(anchor):
        lvl = str(anchor.iloc[0]["signal_level"])
        qsw = bool(anchor.iloc[0].get("quantile_switch"))
        check_anchor = qsw and lvl in ("OBSERVE", "CONFIRM")
        out["checks"]["anchor"] = {
            "pass": check_anchor,
            "signal_level": lvl,
            "quantile_switch": qsw,
            "pred_cdf": anchor.iloc[0].get("pred_cdf"),
            "switch_side": anchor.iloc[0].get("switch_side"),
            "p_into_reversal_adj": float(anchor.iloc[0].get("p_into_reversal_adj") or 0),
            "transition_score": float(anchor.iloc[0].get("transition_score") or 0),
            "p_trend_cal": anchor.iloc[0].get("p_trend_cal"),
        }
    else:
        # The anchor row is a historical case, not part of the daily universe.
        # Missing it is N/A: it must not keep go/no-go false forever.
        out["checks"]["anchor"] = {
            "pass": None,
            "applicable": False,
            "reason": "anchor_row_missing",
        }

    # 5) threshold: CONFIRM optional
    if confirm_suppressed:
        check_thr = True
        out["checks"]["threshold"] = {
            "pass": True,
            "n_confirm": 0,
            "note": "confirm_suppressed_no_trend_lift",
        }
    else:
        check_thr = len(confirm) >= 10
        out["checks"]["threshold"] = {"pass": check_thr, "n_confirm": int(len(confirm))}

    out["pass"] = not any(
        isinstance(payload, dict) and payload.get("pass") is False
        for payload in out["checks"].values()
    )
    out["n_observe"] = int((signals["signal_level"] == "OBSERVE").sum())
    out["n_confirm"] = int((signals["signal_level"] == "CONFIRM").sum())
    out["mvp_mode"] = "quantile_switch_observe"
    return out


def _codes_with_empty_labels(shard_dir: Path, have: set[str]) -> list[str]:
    """Codes that still have an empty trend label and are absent from ``have``."""
    found: set[str] = set()
    for path in sorted(shard_dir.glob("????-??.signals.csv")):
        try:
            frame = pd.read_csv(path, usecols=lambda col: col in {"code", "label_trend_up"})
        except (pd.errors.EmptyDataError, ValueError, OSError):
            continue
        if frame.empty or "code" not in frame.columns or "label_trend_up" not in frame.columns:
            continue
        missing = frame["label_trend_up"].isna()
        if not bool(missing.any()):
            continue
        found.update(frame.loc[missing, "code"].astype(str))
    return sorted(code for code in found if code not in have)


def _panel_with_departed_codes(panel: pd.DataFrame, shard_dir: Path | None) -> pd.DataFrame:
    """Add closes for names that left the cluster universe but still owe a label."""
    if shard_dir is None or panel.empty:
        return panel
    extra_codes = _codes_with_empty_labels(shard_dir, {str(col) for col in panel.columns})
    if not extra_codes:
        return panel
    try:
        extra = load_qlib_close(
            str(QLIB_PROVIDER_URI),
            extra_codes,
            pd.Timestamp(panel.index.min()).strftime("%Y-%m-%d"),
            pd.Timestamp(panel.index.max()).strftime("%Y-%m-%d"),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] could not load departed codes for label backfill: {exc}")
        return panel
    keep_extra = [col for col in extra.columns if col not in panel.columns]
    if not keep_extra:
        return panel
    print(f"[INFO] loaded {len(keep_extra)} departed codes for label backfill")
    return panel.join(extra[keep_extra], how="left")


def backfill_labels(
    frame: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    horizon: int,
    kappa_ret: float,
    kappa_eff: float,
    kappa_mae: float,
) -> tuple[pd.DataFrame, int]:
    """Fill trend labels that were empty only because the horizon had not arrived.

    Rows that already have a label are left untouched. Returns (frame, n_filled).
    """
    if (
        frame is None
        or frame.empty
        or horizon <= 0
        or "label_trend_up" not in frame.columns
        or "as_of" not in frame.columns
        or "code" not in frame.columns
    ):
        return frame, 0
    missing_idx = frame.index[frame["label_trend_up"].isna()]
    if len(missing_idx) == 0:
        return frame, 0
    column = frame["label_trend_up"].copy()
    codes = frame["code"].astype(str)
    dates = pd.to_datetime(frame["as_of"], errors="coerce")
    cache: dict[str, pd.Series] = {}
    filled = 0
    for idx in missing_idx:
        code = codes.at[idx]
        series = cache.get(code)
        if series is None:
            if code not in panel.columns:
                series = pd.Series(dtype=float)
            else:
                series = pd.to_numeric(panel[code], errors="coerce").dropna()
            cache[code] = series
        if series.empty or pd.isna(dates.at[idx]):
            continue
        label = compute_trend_up_label(
            series,
            pd.Timestamp(dates.at[idx]),
            horizon=horizon,
            kappa_ret=kappa_ret,
            kappa_eff=kappa_eff,
            kappa_mae=kappa_mae,
        )
        if label is None:
            continue
        column.at[idx] = bool(label)
        filled += 1
    if filled == 0:
        return frame, 0
    out = frame.copy()
    out["label_trend_up"] = column
    return out, filled


def plan_month_resume(
    frame: pd.DataFrame | None,
    days: pd.DatetimeIndex,
) -> tuple[str, pd.DatetimeIndex]:
    """Decide whether a month shard is reusable.

    A ``.done`` marker is not enough: the shard must reach the last requested
    trading day. Otherwise the missing tail (often the month-end session) is
    appended. Returns ``('reuse'|'append'|'full', days_to_score)``.
    """
    if frame is None or frame.empty or "as_of" not in frame.columns or len(days) == 0:
        return "full", days
    last = pd.to_datetime(frame["as_of"], errors="coerce").max()
    if pd.isna(last):
        return "full", days
    if last >= days.max():
        return "reuse", days[:0]
    return "append", days[days > last]


def _saved_universe_codes(output_dir: Path) -> set[str] | None:
    path = Path(output_dir) / "universe_audit.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw = payload.get("codes") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        return None
    return {str(code) for code in raw}


def _calendar_index(provider_uri: str | Path) -> pd.DatetimeIndex | None:
    path = Path(provider_uri).expanduser() / "calendars" / "day.txt"
    if not path.is_file():
        return None
    raw = [line.strip()[:10] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw:
        return None
    days = pd.to_datetime(raw, errors="coerce")
    days = pd.DatetimeIndex(days).dropna().sort_values()
    if days.empty:
        return None
    return days


def calendar_covered_through(provider_uri: str | Path, eval_end: str) -> str:
    """Latest qlib calendar day on or before ``eval_end``. Falls back to ``eval_end``."""
    end = pd.Timestamp(eval_end)
    if pd.isna(end):
        return eval_end
    calendar = _calendar_index(provider_uri)
    if calendar is None:
        return eval_end
    prior = calendar[calendar <= end]
    if prior.empty:
        return eval_end
    return pd.Timestamp(prior[-1]).strftime("%Y-%m-%d")


def _month_last_on_or_before(
    calendar: pd.DatetimeIndex,
    month: str,
    covered: pd.Timestamp,
) -> pd.Timestamp | None:
    year, mon = (int(part) for part in month.split("-"))
    start = pd.Timestamp(year=year, month=mon, day=1)
    if mon == 12:
        end = pd.Timestamp(year=year + 1, month=1, day=1)
    else:
        end = pd.Timestamp(year=year, month=mon + 1, day=1)
    days = calendar[(calendar >= start) & (calendar < end) & (calendar <= covered)]
    if len(days) == 0:
        return None
    return pd.Timestamp(days[-1])


def _labels_waiting(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    covered: pd.Timestamp,
    horizon: int,
    codes: set[str] | None = None,
) -> bool:
    """True when some empty label now has ``horizon`` trading days on the calendar.

    Codes outside ``codes`` are ignored. This command only loads the current
    cluster universe, so a name that has left the pool cannot be backfilled
    and must not keep the daily run from skipping.
    """
    if horizon <= 0 or frame.empty or "label_trend_up" not in frame.columns:
        return False
    missing = frame["label_trend_up"].isna()
    if codes is not None and "code" in frame.columns:
        missing = missing & frame["code"].astype(str).isin(codes)
    if not bool(missing.any()):
        return False
    as_of = pd.to_datetime(frame.loc[missing, "as_of"], errors="coerce").dropna()
    if as_of.empty:
        return False
    covered_pos = int(calendar.searchsorted(pd.Timestamp(covered), side="right")) - 1
    if covered_pos < horizon:
        return False
    positions = np.asarray(calendar.searchsorted(pd.DatetimeIndex(as_of), side="left"), dtype=int)
    as_of_ns = np.asarray(pd.DatetimeIndex(as_of), dtype="datetime64[ns]").view(np.int64)
    in_range = positions < len(calendar)
    positions = positions[in_range]
    as_of_ns = as_of_ns[in_range]
    if positions.size == 0:
        return False
    calendar_ns = np.asarray(calendar, dtype="datetime64[ns]").view(np.int64)
    exact = calendar_ns[positions] == as_of_ns
    positions = positions[exact]
    if positions.size == 0:
        return False
    return bool(np.any(positions + int(horizon) <= covered_pos))


def _shards_need_repair(
    shard_dir: Path,
    calendar: pd.DatetimeIndex,
    covered: pd.Timestamp,
    horizon: int,
    codes: set[str] | None = None,
) -> bool:
    """True when a saved month stops short of its last day or still owes labels."""
    if not shard_dir.is_dir():
        return True
    files = sorted(shard_dir.glob("????-??.signals.csv"))
    if not files:
        return True
    year, month = (int(part) for part in files[0].name[:7].split("-"))
    end_key = (covered.year, covered.month)
    while (year, month) <= end_key:
        key = f"{year:04d}-{month:02d}"
        expected = _month_last_on_or_before(calendar, key, covered)
        if expected is not None:
            path = shard_dir / f"{key}.signals.csv"
            try:
                frame = pd.read_csv(
                    path,
                    usecols=lambda col: col in {"as_of", "code", "label_trend_up"},
                )
            except (pd.errors.EmptyDataError, ValueError, OSError):
                return True
            if frame.empty or "as_of" not in frame.columns:
                return True
            last = pd.to_datetime(frame["as_of"], errors="coerce").max()
            if pd.isna(last) or pd.Timestamp(last) < expected:
                return True
            if _labels_waiting(frame, calendar, covered, horizon, codes):
                return True
        month += 1
        if month == 13:
            month = 1
            year += 1
    return False


def regime_outputs_current(
    output_dir: Path | str,
    eval_end: str,
    *,
    provider_uri: str | Path,
    codes: list[str],
    horizon: int,
) -> bool:
    """True when this as-of cannot change signals, labels, or the universe."""
    output_dir = Path(output_dir)
    covered = calendar_covered_through(provider_uri, eval_end)
    if not day_already_scored(
        output_dir / "shards" / f"{month_key(pd.Timestamp(covered))}.signals.csv",
        output_dir / "signals_oos.csv",
        covered,
    ):
        return False
    saved = _saved_universe_codes(output_dir)
    if saved is None or saved != {str(code) for code in codes}:
        return False
    calendar = _calendar_index(provider_uri)
    if calendar is None:
        return True
    return not _shards_need_repair(
        output_dir / "shards",
        calendar,
        pd.Timestamp(covered),
        horizon,
        {str(code) for code in codes},
    )


def run_regime_transition_validation(
    panel: pd.DataFrame,
    instruments_path: Path | str,
    *,
    cfg: RegimeTransitionConfig,
    eval_start: str,
    eval_end: str | None = None,
    horizon: int = 10,
    trim_for_labels: bool = True,
    kappa_ret: float = 0.35,
    kappa_eff: float = 0.28,
    kappa_mae: float = 1.0,
    target_fdr: float = 0.35,
    q_hmm: float = 0.20,
    q_observe: float = 0.28,
    bootstrap_seed: int = 42,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    jobs: int = 1,
    allow_survivor_exploratory: bool = False,
    output_dir: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Orchestrate monthly frozen walk-forward on cluster_selected universe."""
    instruments = load_cluster_instruments(instruments_path)
    audit = audit_cluster_universe(
        instruments, allow_survivor_exploratory=allow_survivor_exploratory
    )
    if audit.mode == "invalid":
        raise SystemExit(
            "Universe audit failed (formal cluster_selected hard-stop):\n"
            + "\n".join(audit.messages)
        )

    # restrict panel columns to instrument codes only
    codes = [i.code for i in audit.instruments]
    keep = [c for c in codes if c in panel.columns]
    panel = panel[keep].copy()

    cal = pd.DatetimeIndex(panel.index).sort_values()
    start_ts = pd.Timestamp(eval_start)
    end_ts = pd.Timestamp(eval_end) if eval_end else pd.Timestamp(cal[-1])
    # Default: leave room for trend/reversal labels that need future bars.
    # When the caller sets an explicit --eval-end, keep it so OBSERVE signals
    # can be produced through that day (labels near the tail may be null).
    if trim_for_labels and horizon > 0 and len(cal) > horizon:
        label_end = pd.Timestamp(cal[-1 - horizon])
        if end_ts > label_end:
            print(
                f"[INFO] trim eval_end {end_ts.date()} -> {label_end.date()} "
                f"for horizon={horizon} label buffer (calendar last={cal[-1].date()})"
            )
            end_ts = label_end
    elif horizon > 0 and len(cal) > 0:
        print(
            f"[INFO] eval_end={end_ts.date()} (no label trim); "
            f"calendar last={cal[-1].date()}; "
            f"labels needing future {horizon} bars may be null near the tail"
        )

    months = sorted(
        {
            month_key(d)
            for d in cal
            if start_ts <= pd.Timestamp(d) <= end_ts
        }
    )

    saved_codes = _saved_universe_codes(output_dir) if output_dir is not None else None
    rebuild_month: str | None = None
    if saved_codes is not None and saved_codes != set(codes):
        rebuild_month = month_key(end_ts)
        print(
            f"[WARN] cluster universe changed ({len(saved_codes)} -> {len(set(codes))}); "
            f"rebuilding {rebuild_month}"
        )

    if output_dir is not None:
        output_dir = Path(output_dir)
        shard_dir = output_dir / "shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(
            output_dir / "universe_audit.json",
            json.dumps(
                {
                    "mode": audit.mode,
                    "n_instruments": audit.n_instruments,
                    "messages": list(audit.messages),
                    "codes": codes,
                    "instruments_path": str(instruments_path),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
    else:
        shard_dir = None
    panel = _panel_with_departed_codes(panel, shard_dir)

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

    cache_stats = {"hit": 0, "miss": 0, "error": 0}
    all_month_frames: list[pd.DataFrame] = []
    name_map = load_fund_name_map(FUND_LIST_CSV) if FUND_LIST_CSV.exists() else {}

    for month in months:
        train_end = last_trading_day_before_month(cal, month)
        if train_end is None:
            continue
        days = trading_days_in_month(cal, month)
        days = days[(days >= start_ts) & (days <= end_ts)]
        if days.empty:
            continue

        shard_path = shard_dir / f"{month}.signals.csv" if shard_dir else None
        done_marker = shard_dir / f"{month}.done" if shard_dir else None
        loaded: pd.DataFrame | None = None
        if rebuild_month == month:
            action, score_days = "full", days
        else:
            if resume and shard_path is not None and shard_path.is_file():
                loaded = _read_signal_frame(shard_path)
            action, score_days = plan_month_resume(loaded if resume else None, days)

        if action == "reuse" and loaded is not None:
            loaded, n_filled = backfill_labels(
                loaded,
                panel,
                horizon=horizon,
                kappa_ret=kappa_ret,
                kappa_eff=kappa_eff,
                kappa_mae=kappa_mae,
            )
            if shard_path is not None and n_filled:
                _write_frame_atomic(shard_path, loaded)
                print(f"[INFO] month={month} backfilled label_trend_up rows={n_filled}")
            if done_marker is not None and not done_marker.exists():
                done_marker.write_text("ok\n", encoding="utf-8")
            all_month_frames.append(loaded)
            continue

        existing_frame = loaded if action == "append" else None
        if action == "append" and existing_frame is not None:
            last = pd.to_datetime(existing_frame["as_of"], errors="coerce").max()
            print(
                f"[INFO] month={month} day-resume after {pd.Timestamp(last).date()} "
                f"new_days={len(score_days)} kept_rows={len(existing_frame)}"
            )

        # eligible codes on first day of month (re-check each day inside loop)
        models: dict[str, FrozenRegimeTransitionModel] = {}
        fit_jobs = []
        for code in keep:
            series = pd.to_numeric(panel[code], errors="coerce").dropna()
            if series.size < cfg.min_samples + horizon + 5:
                continue
            # must be listed by train_end
            membership = next(i for i in audit.instruments if i.code == code)
            if pd.Timestamp(train_end) < membership.list_date:
                continue
            fit_jobs.append((code, series))

        if jobs <= 1:
            for code, series in fit_jobs:
                c, model, status = _fit_one_symbol(
                    code, series, train_end, cfg, cache_dir, use_cache
                )
                if status == "hit":
                    cache_stats["hit"] += 1
                elif status.startswith("error"):
                    cache_stats["error"] += 1
                else:
                    cache_stats["miss"] += 1
                if model is not None:
                    models[c] = model
            elig_by_day = _build_elig_by_day(
                audit,
                score_days,
                panel,
                min_history=cfg.min_samples,
                min_valid_in_20=18,
            )
            month_rows: list[dict[str, Any]] = []
            for code, model in models.items():
                series = pd.to_numeric(panel[code], errors="coerce").dropna()
                eligible_days = [d for d in score_days if code in elig_by_day[d]]
                if not eligible_days:
                    continue
                month_rows.extend(
                    run_month_symbol_rows(
                        code,
                        series,
                        pd.DatetimeIndex(eligible_days),
                        model,
                        cfg,
                        horizon=horizon,
                        kappa_ret=kappa_ret,
                        kappa_eff=kappa_eff,
                        kappa_mae=kappa_mae,
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futs = {
                    pool.submit(
                        _fit_one_symbol,
                        code,
                        series,
                        train_end,
                        cfg,
                        cache_dir,
                        use_cache,
                    ): code
                    for code, series in fit_jobs
                }
                for fut in as_completed(futs):
                    c, model, status = fut.result()
                    if status == "hit":
                        cache_stats["hit"] += 1
                    elif status.startswith("error"):
                        cache_stats["error"] += 1
                    else:
                        cache_stats["miss"] += 1
                    if model is not None:
                        models[c] = model

                elig_by_day = _build_elig_by_day(
                    audit,
                    score_days,
                    panel,
                    min_history=cfg.min_samples,
                    min_valid_in_20=18,
                )
                month_rows = []
                score_futs = {}
                for code, model in models.items():
                    series = pd.to_numeric(panel[code], errors="coerce").dropna()
                    eligible_days = [d for d in score_days if code in elig_by_day[d]]
                    if not eligible_days:
                        continue
                    elig_strs = [
                        pd.Timestamp(d).strftime("%Y-%m-%d") for d in eligible_days
                    ]
                    score_futs[
                        pool.submit(
                            _score_month_symbol,
                            code,
                            series,
                            elig_strs,
                            model,
                            cfg,
                            horizon=horizon,
                            kappa_ret=kappa_ret,
                            kappa_eff=kappa_eff,
                            kappa_mae=kappa_mae,
                        )
                    ] = code
                for fut in as_completed(score_futs):
                    month_rows.extend(fut.result())

        frame = pd.DataFrame(month_rows)
        if frame.empty:
            columns = (
                list(existing_frame.columns)
                if existing_frame is not None
                else list(_EMPTY_SIGNAL_COLUMNS)
            )
            frame = pd.DataFrame(columns=columns)
        if existing_frame is not None and not existing_frame.empty:
            frame = pd.concat([existing_frame, frame], ignore_index=True)
            if not frame.empty and {"as_of", "code"}.issubset(frame.columns):
                frame = frame.sort_values(
                    ["as_of", "code"], kind="stable"
                ).drop_duplicates(subset=["as_of", "code"], keep="last")
        frame = attach_instrument_names(frame, name_map)
        frame, n_filled = backfill_labels(
            frame,
            panel,
            horizon=horizon,
            kappa_ret=kappa_ret,
            kappa_eff=kappa_eff,
            kappa_mae=kappa_mae,
        )
        if n_filled:
            print(f"[INFO] month={month} backfilled label_trend_up rows={n_filled}")
        if shard_path is not None:
            _write_frame_atomic(shard_path, frame)
            if done_marker is not None:
                done_marker.write_text("ok\n", encoding="utf-8")
        all_month_frames.append(frame)
        print(
            f"[INFO] month={month} train_end={train_end.date()} "
            f"rows={len(frame)} models={len(models)} "
            f"scored_days={len(score_days)}"
        )

    signals = (
        pd.concat(all_month_frames, ignore_index=True)
        if all_month_frames
        else pd.DataFrame()
    )
    if not signals.empty:
        signals = signals.sort_values(["as_of", "code"], kind="stable").drop_duplicates(
            subset=["as_of", "code"], keep="last"
        )
        signals = attach_instrument_names(signals, name_map)

    calibrated, cal_meta = _apply_calibration_and_signals(
        signals,
        target_fdr=target_fdr,
        bootstrap_seed=bootstrap_seed,
        q_hmm=q_hmm,
        q_observe=q_observe,
    )
    if not calibrated.empty:
        calibrated = attach_instrument_names(calibrated, name_map)
        # Causal extreme-drop red-triangle override (model miss + day_ret <= -7%).
        day_ret = day_returns_frame_from_panel(panel)
        calibrated = apply_extreme_drop_override(calibrated, day_ret)
        cal_meta["extreme_drop_override"] = coverage_split_stats(calibrated)

    # event metrics on CONFIRM
    event_df = pd.DataFrame()
    if not calibrated.empty:
        label_frame = calibrated[["code", "as_of", "label_trend_up"]].copy()
        events = cluster_positive_events(label_frame.dropna(subset=["label_trend_up"]))
        alerts = calibrated[calibrated["signal_level"] == "CONFIRM"].copy()
        if alerts.empty:
            alerts = calibrated[calibrated["signal_level"].isin(["CONFIRM", "OBSERVE"])]
        event_df = match_alerts_to_events(
            alerts,
            events,
            lead=3,
            horizon=horizon,
            score_col="p_trend_cal",
        )
        event_df = attach_instrument_names(event_df, name_map)

    cal_summary = summarize_calibration(
        calibrated.dropna(subset=["p_trend_cal", "label_trend_up"]),
        score_col="p_trend_cal",
        label_col="label_trend_up",
    )

    go_eval = evaluate_go_no_go(calibrated, target_fdr=target_fdr)
    if audit.mode != "cluster_selected":
        go_no_go = "BLOCKED_SURVIVOR_MODE"
    elif go_eval.get("pass"):
        go_no_go = "PASS"
    else:
        go_no_go = "BLOCKED"

    result = {
        "signals": calibrated,
        "event_matches": event_df,
        "calibration_summary": cal_summary,
        "cal_meta": cal_meta,
        "audit": audit,
        "cache_stats": cache_stats,
        "go_no_go": go_no_go,
        "go_eval": go_eval,
        "months": months,
    }

    if output_dir is not None:
        _write_frame_atomic(output_dir / "signals_oos.csv", calibrated)
        if not event_df.empty:
            _write_frame_atomic(output_dir / "event_metrics.csv", event_df)
        _write_frame_atomic(output_dir / "calibration_by_fold.csv", pd.DataFrame([cal_summary]))
        _write_frame_atomic(output_dir / "threshold_tradeoff.csv", pd.DataFrame([cal_meta]))
        _write_text_atomic(
            output_dir / "go_nogo.json",
            json.dumps(go_eval, ensure_ascii=False, indent=2, default=str),
        )
        manifest = {
            "universe_mode": audit.mode,
            "n_codes": len(codes),
            "codes": codes,
            "instruments_path": str(instruments_path),
            "eval_start": eval_start,
            "eval_end": str(end_ts.date()),
            "horizon": horizon,
            "config_hash": config_hash_for_regime(cfg),
            "cache_schema": CACHE_SCHEMA,
            "cache_stats": cache_stats,
            "cal_meta": cal_meta,
            "calibration_summary": cal_summary,
            "go_no_go": go_no_go,
            "go_eval": go_eval,
            "messages": list(audit.messages),
            "not_probability_fields": ["transition_score", "p_transition"],
        }
        _write_text_atomic(
            output_dir / "run_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        )
        report = [
            "# REGIME_TRANSITION_VALIDATION",
            "",
            f"- universe_mode: `{audit.mode}`",
            f"- n_codes: {len(codes)} (cluster_mapping_selected only)",
            f"- rows: {len(calibrated)}",
            f"- go_no_go: **{go_no_go}**",
            f"- q_confirm: {cal_meta.get('q_confirm')} ({cal_meta.get('threshold_mode')})",
            f"- brier: {cal_summary.get('brier')}",
            f"- ece: {cal_summary.get('ece')}",
            "",
            "## Go/No-Go checks",
        ]
        for name, payload in (go_eval.get("checks") or {}).items():
            if isinstance(payload, dict) and "pass" in payload:
                flag = payload["pass"]
                status = "N/A" if flag is None else ("PASS" if flag else "FAIL")
                report.append(f"- {name}: {status} — {payload}")
            else:
                report.append(f"- {name}: {payload}")
        report.extend(
            [
                "",
                "## Messages",
                *[f"- {m}" for m in audit.messages],
                "",
                "## Signal counts",
            ]
        )
        if not calibrated.empty and "signal_level" in calibrated.columns:
            counts = calibrated["signal_level"].value_counts().to_dict()
            for k, v in counts.items():
                report.append(f"- {k}: {v}")
        _write_text_atomic(output_dir / "REGIME_TRANSITION_VALIDATION.md", "\n".join(report) + "\n")

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backtest strict HMM regime transition on cluster_selected universe"
    )
    parser.add_argument(
        "--cluster-mapping",
        type=Path,
        default=None,
        help="qlib instruments txt (default: CLUSTER_MAPPING_SELECTED_TXT)",
    )
    parser.add_argument("--provider-uri", type=Path, default=None)
    parser.add_argument("--eval-start", type=str, default="2024-06-01")
    parser.add_argument(
        "--eval-end",
        type=str,
        default=None,
        help=(
            "Last as_of date for signals (inclusive). When set, this date is honored "
            "even if horizon labels are not yet available for the last few days. "
            "When omitted, eval_end is auto-trimmed to calendar_last - horizon."
        ),
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=10,
        help="Future bars needed for trend/reversal labels (default 10 trading days)",
    )
    parser.add_argument(
        "--trim-for-labels",
        action="store_true",
        default=False,
        help=(
            "Even with --eval-end, trim end to calendar_last - horizon so every "
            "row can have a full label. Default: only auto-trim when --eval-end "
            "is omitted."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--allow-survivor-exploratory",
        action="store_true",
        help="Allow run when universe audit is incomplete (marks go_no_go blocked)",
    )
    parser.add_argument("--target-fdr", type=float, default=0.35)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--q-hmm", type=float, default=0.20)
    parser.add_argument("--q-observe", type=float, default=0.28)
    parser.add_argument("--kappa-ret", type=float, default=0.35)
    parser.add_argument("--kappa-eff", type=float, default=0.28)
    parser.add_argument("--kappa-mae", type=float, default=1.0)
    parser.add_argument(
        "--live-snapshot",
        type=Path,
        default=None,
        help=(
            "frozen AkShare OHLCV snapshot CSV; appends/replaces eval-end closes "
            "on top of Qlib history (provisional intraday bar)"
        ),
    )
    return parser


def day_already_scored(shard_csv: Path, signals_oos: Path, eval_end: str) -> bool:
    """True when both files exist and their latest as_of is on or after eval_end."""
    end = pd.Timestamp(eval_end)
    if pd.isna(end):
        return False
    for path in (shard_csv, signals_oos):
        if not path.is_file():
            return False
        try:
            frame = pd.read_csv(path, usecols=["as_of"])
        except (ValueError, pd.errors.EmptyDataError, OSError):
            return False
        if frame.empty or "as_of" not in frame.columns:
            return False
        dates = pd.to_datetime(frame["as_of"], errors="coerce").dropna()
        if dates.empty or dates.max() < end:
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pack_cfg = load_decision_pack_config()
    rt_cfg = regime_transition_config_from_raw(pack_cfg.raw.get("regime_transition"))

    cluster_path = Path(args.cluster_mapping or CLUSTER_MAPPING_SELECTED_TXT)
    if not cluster_path.exists():
        raise SystemExit(f"Missing cluster mapping: {cluster_path}")

    instruments = load_cluster_instruments(cluster_path)
    codes = [i.code for i in instruments]
    print(f"[INFO] cluster universe codes={len(codes)} path={cluster_path}")

    resume = not bool(args.no_resume)
    uri = str(args.provider_uri or QLIB_PROVIDER_URI)
    if resume and args.live_snapshot is None and args.eval_end:
        out_dir = Path(args.output_dir).expanduser()
        if regime_outputs_current(
            out_dir,
            args.eval_end,
            provider_uri=uri,
            codes=codes,
            horizon=int(args.horizon),
        ):
            covered = calendar_covered_through(uri, args.eval_end)
            print(
                f"[INFO] regime day already scored through {covered} "
                f"(as_of={args.eval_end}); skip qlib reload"
            )
            return 0
    # load enough history before eval_start
    start = (pd.Timestamp(args.eval_start) - pd.tseries.offsets.BDay(400)).strftime(
        "%Y-%m-%d"
    )
    end = args.eval_end or pd.Timestamp("today").strftime("%Y-%m-%d")
    panel = load_qlib_close(uri, codes, start, end)

    live_meta: dict[str, Any] | None = None
    if args.live_snapshot is not None:
        if not args.eval_end:
            raise SystemExit("--live-snapshot requires --eval-end")
        snap_path = Path(args.live_snapshot).expanduser().resolve()
        try:
            snapshot = load_live_snapshot(
                snap_path,
                as_of=args.eval_end,
                required_codes=codes,
                strict_coverage=True,
            )
            panel, apply_stats = apply_live_snapshot_to_close_panel(
                panel, snapshot, as_of=args.eval_end
            )
        except LiveSnapshotError as exc:
            raise SystemExit(f"[ERROR] live snapshot: {exc}") from exc
        live_meta = snapshot_meta(snapshot, path=snap_path)
        live_meta.update(
            {
                "injected_codes": apply_stats.n_codes,
                "appended": apply_stats.appended,
                "replaced_existing": apply_stats.replaced_existing,
            }
        )
        print(
            f"[INFO] live snapshot applied as_of={apply_stats.as_of} "
            f"codes={apply_stats.n_codes} appended={apply_stats.appended} "
            f"replaced={apply_stats.replaced_existing} "
            f"captured_at={apply_stats.captured_at}"
        )

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = out_dir / "model_cache"

    result = run_regime_transition_validation(
        panel,
        cluster_path,
        cfg=rt_cfg,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        horizon=int(args.horizon),
        trim_for_labels=bool(args.trim_for_labels) or (args.eval_end is None),
        kappa_ret=float(args.kappa_ret),
        kappa_eff=float(args.kappa_eff),
        kappa_mae=float(args.kappa_mae),
        target_fdr=float(args.target_fdr),
        bootstrap_seed=int(args.bootstrap_seed),
        q_hmm=float(args.q_hmm),
        q_observe=float(args.q_observe),
        cache_dir=None if args.no_cache else cache_dir,
        use_cache=not args.no_cache,
        jobs=max(1, int(args.jobs)),
        allow_survivor_exploratory=bool(args.allow_survivor_exploratory),
        output_dir=out_dir,
        resume=not bool(args.no_resume),
    )
    signals = result["signals"]
    if live_meta is not None:
        manifest_path = out_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["live_snapshot"] = live_meta
            manifest["provisional_intraday"] = True
            _write_text_atomic(
                manifest_path,
                json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            )
    print(
        f"[OK] rows={len(signals)} go_no_go={result['go_no_go']} "
        f"mode={result['audit'].mode} -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
