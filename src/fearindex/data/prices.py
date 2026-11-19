"""Daily OHLC prices via yfinance (Yahoo Finance), with an immutable per-ticker raw snapshot.

Yahoo data is for personal use: raw prices stay under data/ and are never redistributed; only
derived statistics (returns, volatility, backtest results) are published.

Look-ahead note: `adj_close` is adjusted for dividends/splits as of the download date, so it
embeds later corporate actions. Daily ratios of it are total returns (the factor cancels between
dividends); its level is never a point-in-time input. OHLC (split-adjusted, not
dividend-adjusted) feeds the volatility estimators.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from fearindex.data.cache import write_parquet_durable

Downloader = Callable[[str, date, date], pd.DataFrame]
COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
RENAME = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


STALE_DAYS = 7  # last row must be within this many calendar days of the requested end


class EmptyPriceData(RuntimeError):
    """The downloader returned no rows for a ticker."""


class BadPriceData(ValueError):
    """A snapshot failed a sanity check (missing closes, or history ends too early)."""


def validate(frame: pd.DataFrame, ticker: str, end: date) -> None:
    if frame["close"].isna().any():
        raise BadPriceData(f"{ticker}: {int(frame['close'].isna().sum())} missing close values")
    last = frame["date"].max().date()
    if (end - last).days > STALE_DAYS:
        raise BadPriceData(f"{ticker}: history ends {last}, expected near {end}")


def yfinance_download(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Unadjusted OHLC plus Adj Close; `end` is inclusive here (yfinance's is exclusive)."""
    import yfinance as yf  # imported lazily: heavy, and tests inject a fake downloader

    return yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        actions=False,
    )


def normalise(ticker: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Flat, typed, timezone-naive frame with the standard columns."""
    if raw.empty:
        raise EmptyPriceData(f"no price rows for {ticker}")
    frame = raw.rename(columns=RENAME).reset_index()
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    dates = pd.to_datetime(frame[date_col])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    missing = [c for c in RENAME.values() if c not in frame.columns]
    if missing:
        raise EmptyPriceData(f"{ticker}: missing columns {missing}")
    out = frame.assign(ticker=ticker, date=dates.dt.normalize())
    return out[COLUMNS].sort_values("date").reset_index(drop=True)


def snapshot_path(raw_dir: Path, ticker: str, start: date, end: date) -> Path:
    safe = ticker.replace("^", "IDX_")
    return raw_dir / "prices" / f"{safe}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"


@dataclass(frozen=True)
class PriceResult:
    ticker: str
    status: str  # "cached" | "fetched" | "error"
    n_rows: int = 0
    first: str | None = None
    error: str | None = None


def load_ticker(
    raw_dir: Path, ticker: str, start: date, end: date, download: Downloader
) -> tuple[pd.DataFrame | None, PriceResult]:
    """Read the immutable snapshot if present; otherwise download once and write it."""
    path = snapshot_path(raw_dir, ticker, start, end)
    if path.exists():
        frame = pd.read_parquet(path)
        try:
            validate(frame, ticker, end)
        except BadPriceData as exc:  # never silently overwrite an immutable snapshot
            return None, PriceResult(ticker, "error", error=f"cached {path.name}: {exc}")
        return frame, PriceResult(ticker, "cached", len(frame), str(frame["date"].min().date()))
    try:
        frame = normalise(ticker, download(ticker, start, end))
        validate(frame, ticker, end)
    except Exception as exc:  # network/parse/sanity errors are reported per ticker, not swallowed
        return None, PriceResult(ticker, "error", error=f"{type(exc).__name__}: {exc}"[:200])
    write_parquet_durable(frame, path)
    return frame, PriceResult(ticker, "fetched", len(frame), str(frame["date"].min().date()))


def load_prices(
    raw_dir: Path,
    tickers: Iterable[str],
    start: date,
    end: date,
    download: Downloader = yfinance_download,
) -> tuple[pd.DataFrame, list[PriceResult]]:
    frames: list[pd.DataFrame] = []
    results: list[PriceResult] = []
    for ticker in tickers:
        frame, result = load_ticker(raw_dir, ticker, start, end, download)
        results.append(result)
        if frame is not None:
            frames.append(frame)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return table, results
