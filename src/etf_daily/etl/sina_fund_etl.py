import argparse
import importlib.util
import inspect
import logging
import logging.handlers
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import akshare as ak
import chardet
import pandas as pd
import py_mini_racer
import requests
from akshare.stock.cons import hk_js_decode
try:  # py-mini-racer <= 0.6
    from py_mini_racer.py_mini_racer import MiniRacerBaseException
except ModuleNotFoundError:  # mini-racer >= 0.7 (via akshare)
    from py_mini_racer._exc import MiniRacerBaseException
from requests.adapters import HTTPAdapter

PROJECT_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()), Path.cwd())
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from etf_daily.etl.sina_helpers import (
    build_update_stage,
    calendars_day_exists,
    choose_dump_mode,
    csv_max_date,
    finish_etl,
    merge_ohlcv,
    polite_delay_seconds,
    prepare_ohlcv_frame,
    resolve_as_of,
    should_skip_fund,
    verify_bins,
    write_csv_atomic,
)
from etf_daily.paths import FUND_CRAWLER_LOG_DIR, FUND_LIST_CSV, QLIB_CHANGE_CSV_DIR, QLIB_PROVIDER_URI, QLIB_SCRIPTS_DIR

REFERENCE_SYMBOL = "sh510300"
# Connect is 10s: this network often fails a 5s handshake on the first call.
# Read is 30s: a full history is only ~40KB but Sina sometimes stalls past 15s.
HTTP_TIMEOUT = (10, 30)
FETCH_ATTEMPTS = 5
LIST_ATTEMPTS = 3
RETRY_WORKERS = 2
BACKOFF_FACTOR = 1.5
_HIST_URL_FALLBACK = "https://finance.sina.com.cn/realstock/company/{symbol}/hisdata/klc_kl.js"
_thread_local = threading.local()


class RetryableFetchError(Exception):
    """Network, payload, or decode failure that should be retried."""


def normalize_path(p: str) -> str:
    """Normalize configured paths.

    - Replace a leading literal "$home" with the user's home directory.
    - Convert backslashes to the OS path separator.
    - Normalize the final path.
    """
    if not isinstance(p, str):
        return p
    p = p.replace("\\", os.sep)
    p = p.replace("/", os.sep)
    if p.startswith("$home" + os.sep) or p == "$home" or p.startswith("$home"):
        p = p.replace("$home", os.path.expanduser("~"), 1)
    return os.path.normpath(p)


def resolve_dump_bin_path(qlib_scripts_path: str) -> str:
    dump_bin_path = os.path.join(qlib_scripts_path, "dump_bin.py")
    if not os.path.exists(dump_bin_path):
        raise FileNotFoundError(
            "未找到 QLib 转换脚本："
            f"{dump_bin_path}。请检查 configs/paths.json "
            "中的 paths.qlib_scripts_dir 是否指向本机 qlib 源码目录。"
        )
    return dump_bin_path


def setup_logger():
    """配置日志系统（含滚动日志功能）"""
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    log_dir = normalize_path(str(FUND_CRAWLER_LOG_DIR))
    os.makedirs(log_dir, exist_ok=True)

    error_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "error.log"),
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.WARNING)
    error_handler.setFormatter(formatter)
    logger.addHandler(error_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "fund_crawler.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


logger = setup_logger()


def _hist_url_template() -> str:
    """Use the same Sina endpoint as the installed ``fund_etf_hist_sina``."""
    try:
        source = inspect.getsource(ak.fund_etf_hist_sina)
    except (OSError, TypeError):
        return _HIST_URL_FALLBACK
    match = re.search(
        r"https://finance\.sina\.com\.cn/realstock/company/\{symbol\}/[A-Za-z0-9_./]+",
        source,
    )
    if not match:
        return _HIST_URL_FALLBACK
    return match.group(0)


_HIST_URL = _hist_url_template()


def _js_context() -> py_mini_racer.MiniRacer:
    ctx = getattr(_thread_local, "ctx", None)
    if ctx is None:
        ctx = py_mini_racer.MiniRacer()
        ctx.eval(hk_js_decode)
        _thread_local.ctx = ctx
    return ctx


def make_session(pool_size: int) -> requests.Session:
    session = requests.Session()
    size = max(1, int(pool_size))
    adapter = HTTPAdapter(pool_connections=size, pool_maxsize=size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch_sina_etf_daily(symbol: str, session: requests.Session) -> pd.DataFrame:
    """Unadjusted Sina daily bars. Same decode path as ``ak.fund_etf_hist_sina``."""
    url = _HIST_URL.format(symbol=symbol)
    try:
        response = session.get(url, timeout=HTTP_TIMEOUT)
        # A missing symbol is an empty listing, not a transient failure.
        # Retrying 404 just burns the backoff on funds Sina does not carry.
        if response.status_code == 404:
            return pd.DataFrame()
        response.raise_for_status()
        payload = response.text.split("=", 1)[1].split(";", 1)[0].replace('"', "")
        decoded = _js_context().call("d", payload)
        frame = pd.DataFrame(decoded)
        if frame.empty:
            return frame
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.tz_localize(None)
        for column in ("open", "high", "low", "close", "volume"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["date"] = frame["date"].dt.date
        return frame.sort_values(by="date", ascending=True)
    except (requests.RequestException, IndexError, ValueError, TypeError, KeyError, MiniRacerBaseException) as exc:
        raise RetryableFetchError(f"{symbol}: {exc}") from exc


def fetch_with_retry(
    symbol: str,
    session: requests.Session,
    *,
    max_retries: int = FETCH_ATTEMPTS,
    sleep=time.sleep,
    jitter=random.random,
    fetch=fetch_sina_etf_daily,
) -> pd.DataFrame:
    """Retry network, parse, and JS-decode failures with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fetch(symbol, session)
        except RetryableFetchError as exc:
            last_error = exc
            if attempt == max_retries - 1:
                break
            delay = BACKOFF_FACTOR**attempt + float(jitter())
            logger.warning("基金 %s 第 %s 次抓取失败，%.1fs 后重试: %s", symbol, attempt + 1, delay, exc)
            sleep(delay)
    assert last_error is not None
    raise last_error


def _call_with_retry(fn, *, attempts: int, sleep, jitter, what: str):
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            last_error = exc
            if attempt == attempts - 1:
                break
            delay = BACKOFF_FACTOR**attempt + float(jitter())
            logger.warning("%s 第 %s 次失败，%.1fs 后重试: %s", what, attempt + 1, delay, exc)
            sleep(delay)
    assert last_error is not None
    raise last_error


def fetch_fund_list(*, max_retries: int = LIST_ATTEMPTS, sleep=time.sleep, jitter=random.random) -> pd.DataFrame:
    return _call_with_retry(
        ak.fund_exchange_rank_em,
        attempts=max_retries,
        sleep=sleep,
        jitter=jitter,
        what="基金列表",
    )


def _prefix_fund_code(code: str) -> str:
    text = str(code).strip()
    if text.startswith(("sz", "sh")):
        return text
    if text.startswith("1"):
        return "sz" + text
    if text.startswith("5"):
        return "sh" + text
    return text


def _reference_max_date(frame: pd.DataFrame) -> str | None:
    if frame is None or frame.empty or "date" not in frame.columns:
        return None
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    if dates.empty:
        return None
    return dates.max().strftime("%Y-%m-%d")


@dataclass
class FetchCounts:
    total: int = 0
    ok: int = 0
    skipped: int = 0
    empty: int = 0
    failed: list[str] = field(default_factory=list)

    def record(self, code: str, result: str) -> None:
        if result == "skipped":
            self.skipped += 1
        elif result == "empty":
            self.empty += 1
        elif result == "ok":
            self.ok += 1
        else:
            self.failed.append(code)


def process_single_fund(
    code,
    dir_name,
    session: requests.Session,
    *,
    as_of: str,
    full: bool = False,
    polite_delay: bool = False,
    cached_frame: pd.DataFrame | None = None,
    fetch=fetch_with_retry,
):
    """处理单只基金。返回 ``ok`` / ``skipped`` / ``empty``。"""
    file_path = os.path.join(dir_name, f"{code}.csv")
    try:
        if not full:
            local_max = csv_max_date(file_path)
            if should_skip_fund(local_max, as_of):
                return "skipped"

        fund_df = cached_frame if cached_frame is not None else fetch(code, session)
        if fund_df is None or fund_df.empty:
            logger.warning("基金 %s 无有效数据", code)
            return "empty"

        fund_df = prepare_ohlcv_frame(fund_df, code)
        if fund_df.empty:
            logger.warning("基金 %s 无有效数据", code)
            return "empty"

        if not full and os.path.isfile(file_path):
            try:
                old_df = pd.read_csv(file_path)
                fund_df = merge_ohlcv(old_df, fund_df)
            except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
                logger.warning("基金 %s 合并旧 CSV 失败，改为全量覆盖: %s", code, exc)

        write_csv_atomic(fund_df, file_path)
        return "ok"
    finally:
        delay = polite_delay_seconds(polite_delay)
        if delay > 0:
            time.sleep(delay)


def _collect(futures: dict, counts: FetchCounts) -> None:
    done = counts.ok + counts.skipped + counts.empty + len(counts.failed)
    for future in as_completed(futures):
        code = futures[future]
        done += 1
        try:
            counts.record(code, future.result())
        except Exception:
            logger.exception("基金 %s 处理失败", code)
            counts.failed.append(code)
        if done % 50 == 0 or done == counts.total:
            logger.info(
                "进度 %s/%s ok=%s skipped=%s empty=%s failed=%s",
                done,
                counts.total,
                counts.ok,
                counts.skipped,
                counts.empty,
                len(counts.failed),
            )


def fetch_and_save_data_parallel(
    dir_name,
    *,
    as_of: str,
    full: bool = False,
    workers: int = 8,
    polite_delay: bool = False,
    session: requests.Session,
    cached_frames: dict[str, pd.DataFrame] | None = None,
    fetch=fetch_with_retry,
    list_fetcher=fetch_fund_list,
) -> FetchCounts:
    """并行抓取。默认跳过本地 CSV 已覆盖 as_of 的基金。失败代码再低并发补抓一轮。"""
    logger.info("开始获取基金列表")
    listed = list_fetcher()
    listed["基金代码"] = listed["基金代码"].map(_prefix_fund_code)
    file_name = normalize_path(str(FUND_LIST_CSV))
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    write_csv_atomic(listed, file_name)
    logger.info("基金列表已保存至：%s", file_name)

    dir_name = normalize_path(dir_name)
    os.makedirs(dir_name, exist_ok=True)
    codes = listed["基金代码"].tolist()
    counts = FetchCounts(total=len(codes))
    max_workers = max(1, int(workers))
    cached_frames = cached_frames or {}
    logger.info(
        "抓取模式: %s as_of=%s workers=%s polite_delay=%s",
        "full" if full else "incremental",
        as_of,
        max_workers,
        polite_delay,
    )

    def submit(pool: ThreadPoolExecutor, batch: list[str]) -> dict:
        return {
            pool.submit(
                process_single_fund,
                code,
                dir_name,
                session,
                as_of=as_of,
                full=full,
                polite_delay=polite_delay,
                cached_frame=cached_frames.get(code),
                fetch=fetch,
            ): code
            for code in batch
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        _collect(submit(executor, codes), counts)

    if counts.failed:
        retry_codes = list(counts.failed)
        counts.failed.clear()
        logger.info("补抓 %s 只失败基金，workers=%s", len(retry_codes), min(RETRY_WORKERS, max_workers))
        with ThreadPoolExecutor(max_workers=min(RETRY_WORKERS, max_workers)) as executor:
            _collect(submit(executor, retry_codes), counts)

    logger.info(
        "任务完成：total=%s ok=%s skipped=%s empty=%s failed=%s",
        counts.total,
        counts.ok,
        counts.skipped,
        counts.empty,
        len(counts.failed),
    )
    if counts.failed:
        logger.warning("失败基金代码列表：%s", counts.failed)
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sina ETF ETL → CSV + qlib dump_bin")
    parser.add_argument(
        "--as-of",
        default=None,
        help="Skip funds whose local CSV max date >= this (YYYY-MM-DD). "
        "Default: min(today, latest bar of sh510300).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Re-fetch and overwrite all funds; use dump_all.",
    )
    parser.add_argument("--workers", type=int, default=8, help="ThreadPool workers (default 8).")
    parser.add_argument(
        "--polite-delay",
        action="store_true",
        help="Opt-in 1–3s sleep after each fund (default off).",
    )
    parser.add_argument(
        "--skip-dump",
        action="store_true",
        help="Fetch/write CSVs only; skip qlib dump_bin.",
    )
    return parser.parse_args(argv)


def resolve_run_as_of(
    explicit: str | None,
    session: requests.Session,
    *,
    today: str | None = None,
    fetch=fetch_with_retry,
) -> tuple[str, dict[str, pd.DataFrame]]:
    """Return ``(as_of, prefetched frames)``. Explicit ``--as-of`` skips the reference fetch."""
    if explicit:
        return resolve_as_of(today or date.today().isoformat(), None, explicit), {}
    today_text = today or date.today().isoformat()
    cached: dict[str, pd.DataFrame] = {}
    reference_max = None
    try:
        frame = fetch(REFERENCE_SYMBOL, session)
        reference_max = _reference_max_date(frame)
        if reference_max is not None:
            cached[REFERENCE_SYMBOL] = frame
    except RetryableFetchError as exc:
        logger.warning("参照基金 %s 抓取失败，as_of 回退到今天: %s", REFERENCE_SYMBOL, exc)
    as_of = resolve_as_of(today_text, reference_max, None)
    logger.info("as_of=%s（参照 %s 最新 %s）", as_of, REFERENCE_SYMBOL, reference_max)
    return as_of, cached


def run_dump_bin(*, csv_path: str, qlib_dir: str, dump_mode: str) -> list[str]:
    """Dump, then return codes whose close bins disagree with the calendar.

    ``dump_update`` reads a staging directory of new rows only. An empty stage
    skips dump. The stage directory is removed afterwards.
    """
    if QLIB_SCRIPTS_DIR is None:
        raise SystemExit("qlib_scripts_dir is unset. Set paths.qlib_scripts_dir in the local json.")
    qlib_scripts_path = normalize_path(str(QLIB_SCRIPTS_DIR))
    dump_bin_path = resolve_dump_bin_path(qlib_scripts_path)

    for path in [csv_path, qlib_dir]:
        if not os.path.exists(path):
            logger.warning("路径不存在：%s", path)

    python_exe = sys.executable
    if importlib.util.find_spec("fire") is None:
        logger.error(
            "缺少依赖模块 'fire'。请在运行脚本的 Python 环境中安装它，例如：\n%s -m pip install fire",
            python_exe,
        )
        raise RuntimeError("缺少依赖模块 'fire'，已在日志中给出安装命令。")

    stage_dir: Path | None = None
    data_path = csv_path
    try:
        if dump_mode == "dump_update":
            stage_dir = Path(qlib_dir) / "_etl_update_stage"
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            staged = build_update_stage(csv_path, qlib_dir, stage_dir)
            if not staged.codes:
                logger.info("无新增行情，跳过 dump_bin")
                return []
            logger.info("增量暂存 %s 只基金，补齐无成交日 %s 行", len(staged.codes), staged.gap_rows)
            data_path = str(stage_dir)

        command = [
            python_exe,
            dump_bin_path,
            dump_mode,
            "--data_path",
            data_path,
            "--qlib_dir",
            qlib_dir,
            "--symbol_field_name",
            "code",
            "--date_field_name",
            "date",
            "--include_fields",
            "open,high,low,close,volume",
        ]
        logger.info("运行 dump_bin: %s", dump_mode)
        try:
            subprocess.run(command, check=True, capture_output=True)
            logger.info("命令执行成功！")
        except subprocess.CalledProcessError as exc:
            detected_encoding = chardet.detect(exc.stderr)["encoding"] or "utf-8"
            decoded_stderr = exc.stderr.decode(detected_encoding, errors="replace")
            logger.error("命令执行失败，错误码：%s", exc.returncode)
            logger.error("错误信息：")
            logger.error("%s", decoded_stderr)
            raise
        except KeyboardInterrupt:
            logger.warning("程序被用户中断（Ctrl+C）")
            raise
        return verify_bins(qlib_dir)
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    session = make_session(args.workers)
    try:
        logger.info("程序启动")
        csv_path = normalize_path(str(QLIB_CHANGE_CSV_DIR))
        qlib_dir = normalize_path(str(QLIB_PROVIDER_URI))
        as_of, cached = resolve_run_as_of(args.as_of, session)
        counts = fetch_and_save_data_parallel(
            csv_path,
            as_of=as_of,
            full=args.full,
            workers=args.workers,
            polite_delay=args.polite_delay,
            session=session,
            cached_frames=cached,
        )
        run_dump, exit_code = finish_etl(len(counts.failed), counts.total)
        if not run_dump:
            logger.error(
                "失败 %s/%s 超过阈值，跳过 dump_bin",
                len(counts.failed),
                counts.total,
            )
            return exit_code
        if args.skip_dump:
            logger.info("--skip-dump: 跳过 qlib dump_bin")
        else:
            dump_mode = choose_dump_mode(args.full, calendars_day_exists(qlib_dir))
            mismatches = run_dump_bin(csv_path=csv_path, qlib_dir=qlib_dir, dump_mode=dump_mode)
            if mismatches:
                shown = ",".join(mismatches[:30])
                logger.error("close bin 与 instruments 不一致（%s 只）: %s", len(mismatches), shown)
                return 1
        if exit_code != 0:
            logger.error("补抓后仍有 %s 只失败", len(counts.failed))
        else:
            logger.info("程序正常退出")
        return exit_code
    except SystemExit:
        raise
    except KeyboardInterrupt:
        logger.warning("程序被用户中断（Ctrl+C）")
        raise
    except Exception as exc:
        logger.exception("未捕获的全局异常")
        raise SystemExit(1) from exc
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
