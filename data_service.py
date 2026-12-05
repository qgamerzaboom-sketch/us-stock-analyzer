from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


DEFAULT_WATCHLIST: list[str] = ["NVDA", "RKLB", "ONDS", "QQQ", "IREN", "EOSE"]

PERIOD_FETCH_MAP: dict[str, tuple[str, int | None]] = {
    "3M": ("2y", 63),
    "6M": ("2y", 126),
    "1Y": ("3y", 252),
    "2Y": ("5y", 504),
    "5Y": ("10y", 1260),
    "MAX": ("max", None),
}

INTERVAL_MAP: dict[str, str] = {
    "รายวัน (1D)": "1d",
    "รายสัปดาห์ (1W)": "1wk",
    "รายเดือน (1M)": "1mo",
}


def format_volume_short(val: float | int | None) -> str:
    """Format volume numbers cleanly using K / M / B suffixes (e.g. 26.8M)."""
    if val is None or pd.isna(val):
        return "N/A"
    v = float(val)
    abs_v = abs(v)
    sign = "-" if v < 0 else ""
    if abs_v >= 1e9:
        return f"{sign}{abs_v / 1e9:,.2f}B"
    if abs_v >= 1e6:
        return f"{sign}{abs_v / 1e6:,.1f}M"
    if abs_v >= 1e3:
        return f"{sign}{abs_v / 1e3:,.1f}K"
    return f"{sign}{abs_v:,.0f}"


def classify_ema_trend(
    price: float | None,
    ema20: float | None,
    ema50: float | None,
    ema200: float | None,
) -> str:
    """Classify EMA trend alignment into clear Thai labels."""
    if price is None or pd.isna(price):
        return "ไม่มีข้อมูล"

    has_20 = ema20 is not None and pd.notna(ema20)
    has_50 = ema50 is not None and pd.notna(ema50)
    has_200 = ema200 is not None and pd.notna(ema200)

    if has_20 and has_50 and has_200:
        if price > ema20 > ema50 > ema200:
            return "ขาขึ้นแข็งแกร่ง"
        if price < ema20 < ema50 < ema200:
            return "ขาลงชัดเจน"
        if price > ema200:
            return "ขาขึ้นระยะยาว"
        if price > ema20:
            return "รีบาวด์ใต้ EMA200"
        return "ขาลงระยะยาว"

    if has_20 and has_50:
        if price > ema20 > ema50:
            return "ขาขึ้นระยะสั้น"
        if price < ema20 < ema50:
            return "ขาลงระยะสั้น"
        return "แกว่งตัวออกข้าง"

    return "ข้อมูลไม่พอ"


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance OHLCV DataFrame (handles MultiIndex columns & timezones)."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] for col in out.columns]

    out = out.loc[:, ~out.columns.duplicated()]
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in out.columns:
            return pd.DataFrame()

    out = out[required].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if hasattr(out.index, "tz") and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out.sort_index()
    return out


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate EMA 20/50/200, RSI (14), and MACD (12, 26, 9)."""
    if df.empty:
        return df

    out = df.copy()
    close = out["Close"].astype(float)

    # EMAs
    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["EMA200"] = close.ewm(span=200, adjust=False).mean()

    # RSI (14) using Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["RSI"] = 100.0 - (100.0 / (1.0 + rs))
    out.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100.0
    out.loc[(avg_gain == 0) & (avg_loss == 0), "RSI"] = 50.0

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    return out


def _pick_row(df: pd.DataFrame | None, candidates: list[str]) -> pd.Series | None:
    """Return the first matching row from a yfinance financial statement DataFrame."""
    if df is None or df.empty:
        return None
    normalized_index = {str(idx).strip().lower(): idx for idx in df.index}
    for name in candidates:
        key = name.strip().lower()
        if key in normalized_index:
            return df.loc[normalized_index[key]]
    return None


def _get_close_near_date(price_history: pd.DataFrame, target_date: pd.Timestamp) -> float | None:
    """Get the closing price on or just before target_date (with a small forward fallback)."""
    if price_history is None or price_history.empty:
        return None

    target = pd.Timestamp(target_date).tz_localize(None)
    prior = price_history.loc[price_history.index <= target, "Close"]
    if not prior.empty:
        return float(prior.iloc[-1])

    after = price_history.loc[price_history.index >= target, "Close"]
    if not after.empty:
        return float(after.iloc[0])
    return None


def _build_financial_table(
    income_stmt: pd.DataFrame | None,
    balance_sheet: pd.DataFrame | None,
    cashflow: pd.DataFrame | None,
    price_history: pd.DataFrame,
    quarterly: bool = False,
) -> pd.DataFrame:
    """Assemble historical financial metrics: Revenue, Net Income, EPS, P/E, FCF, Debt/Equity."""
    all_dates: set[pd.Timestamp] = set()
    for stmt in (income_stmt, balance_sheet, cashflow):
        if stmt is not None and not stmt.empty:
            for col in stmt.columns:
                try:
                    all_dates.add(pd.Timestamp(col).tz_localize(None))
                except Exception:
                    continue

    if not all_dates:
        return pd.DataFrame()

    sorted_dates = sorted(all_dates)

    def _align_cols(stmt: pd.DataFrame | None) -> pd.DataFrame | None:
        if stmt is None or stmt.empty:
            return None
        renamed = stmt.copy()
        renamed.columns = [pd.Timestamp(c).tz_localize(None) for c in renamed.columns]
        return renamed

    inc = _align_cols(income_stmt)
    bs = _align_cols(balance_sheet)
    cf = _align_cols(cashflow)

    rev_row = _pick_row(inc, ["Total Revenue", "Operating Revenue", "Revenue"])
    ni_row = _pick_row(
        inc,
        [
            "Net Income",
            "Net Income Common Stockholders",
            "Net Income Continuous Operations",
            "Net Income Including Noncontrolling Interests",
        ],
    )
    eps_row = _pick_row(inc, ["Diluted EPS", "Basic EPS"])

    fcf_row = _pick_row(cf, ["Free Cash Flow"])
    ocf_row = _pick_row(
        cf,
        [
            "Operating Cash Flow",
            "Cash Flow From Continuing Operating Activities",
            "Total Cash From Operating Activities",
        ],
    )
    capex_row = _pick_row(cf, ["Capital Expenditure", "Capital Expenditures"])

    debt_row = _pick_row(
        bs,
        [
            "Total Debt",
            "Long Term Debt And Capital Lease Obligation",
            "Long Term Debt",
            "Total Liabilities Net Minority Interest",
        ],
    )
    equity_row = _pick_row(
        bs,
        [
            "Stockholders Equity",
            "Common Stock Equity",
            "Total Equity Gross Minority Interest",
        ],
    )

    def _val(row: pd.Series | None, dt: pd.Timestamp) -> float | None:
        if row is None or dt not in row.index:
            return None
        v = row[dt]
        if pd.isna(v):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    records: list[dict[str, Any]] = []
    for dt in sorted_dates:
        rev = _val(rev_row, dt)
        ni = _val(ni_row, dt)
        eps = _val(eps_row, dt)

        fcf = _val(fcf_row, dt)
        if fcf is None:
            ocf = _val(ocf_row, dt)
            capex = _val(capex_row, dt)
            if ocf is not None and capex is not None:
                fcf = ocf + capex if capex < 0 else ocf - capex

        debt = _val(debt_row, dt)
        equity = _val(equity_row, dt)
        de_ratio = None
        if debt is not None and equity is not None and equity != 0:
            de_ratio = debt / equity

        price_at_period = _get_close_near_date(price_history, dt)

        label = f"{dt.year} Q{(dt.month - 1) // 3 + 1}" if quarterly else str(dt.year)
        records.append(
            {
                "Date": dt,
                "Period": label,
                "Revenue": rev,
                "Net Income": ni,
                "Net Margin (%)": (ni / rev * 100.0) if (rev and ni is not None and rev != 0) else None,
                "EPS": eps,
                "Close_At_Period": price_at_period,
                "Free Cash Flow": fcf,
                "Total Debt": debt,
                "Stockholders Equity": equity,
                "Debt / Equity": de_ratio,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    core_cols = ["Revenue", "Net Income", "EPS", "Free Cash Flow", "Debt / Equity"]
    df = df.dropna(subset=core_cols, how="all").reset_index(drop=True)

    if quarterly:
        ttm_eps = df["EPS"].rolling(window=4, min_periods=4).sum()
        eps_for_pe = ttm_eps.fillna(df["EPS"] * 4.0)
    else:
        eps_for_pe = df["EPS"]

    pe_values: list[float | None] = []
    for price, e in zip(df["Close_At_Period"], eps_for_pe):
        if pd.notna(price) and pd.notna(e) and e > 0:
            pe = float(price) / float(e)
            pe_values.append(pe if pe < 500 else None)
        else:
            pe_values.append(None)

    df["P/E"] = pe_values
    return df


def _extract_analyst_targets(ticker: yf.Ticker, info: dict[str, Any]) -> dict[str, Any]:
    """Extract Analyst Price Targets (Low / Mean / Median / High) + consensus metadata."""
    raw: dict[str, Any] = {}
    try:
        apt = ticker.analyst_price_targets
        if isinstance(apt, dict):
            raw = apt
    except Exception:
        raw = {}

    low = raw.get("low") if raw.get("low") is not None else info.get("targetLowPrice")
    mean = raw.get("mean") if raw.get("mean") is not None else info.get("targetMeanPrice")
    median = raw.get("median") if raw.get("median") is not None else info.get("targetMedianPrice")
    high = raw.get("high") if raw.get("high") is not None else info.get("targetHighPrice")

    def _to_float(x: Any) -> float | None:
        if x is None or pd.isna(x):
            return None
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    return {
        "low": _to_float(low),
        "mean": _to_float(mean),
        "median": _to_float(median),
        "high": _to_float(high),
        "num_analysts": info.get("numberOfAnalystOpinions"),
        "recommendation": info.get("recommendationKey"),
    }


def _extract_next_earnings(ticker: yf.Ticker, info: dict[str, Any]) -> dict[str, Any]:
    """Extract next earnings date, days remaining, and consensus EPS/Revenue estimates."""
    cal: dict[str, Any] = {}
    try:
        raw_cal = ticker.calendar
        if isinstance(raw_cal, dict):
            cal = raw_cal
    except Exception:
        cal = {}

    today = date.today()
    parsed_dates: list[date] = []

    raw_dates = cal.get("Earnings Date")
    if isinstance(raw_dates, (list, tuple)):
        for item in raw_dates:
            if isinstance(item, datetime):
                parsed_dates.append(item.date())
            elif isinstance(item, date):
                parsed_dates.append(item)
    elif isinstance(raw_dates, datetime):
        parsed_dates.append(raw_dates.date())
    elif isinstance(raw_dates, date):
        parsed_dates.append(raw_dates)

    # Fallback to info timestamps
    if not parsed_dates:
        for key in ("earningsTimestampStart", "earningsTimestamp"):
            ts = info.get(key)
            if ts:
                try:
                    parsed_dates.append(datetime.fromtimestamp(int(ts), tz=timezone.utc).date())
                    break
                except Exception:
                    pass

    date_str: str | None = None
    days_until: int | None = None
    if parsed_dates:
        parsed_dates.sort()
        first_d = parsed_dates[0]
        if len(parsed_dates) >= 2 and parsed_dates[-1] != first_d:
            date_str = f"{first_d.strftime('%d %b %Y')} - {parsed_dates[-1].strftime('%d %b %Y')}"
        else:
            date_str = first_d.strftime("%d %b %Y")
        days_until = (first_d - today).days

    return {
        "date_str": date_str,
        "days_until": days_until,
        "eps_estimate": cal.get("Earnings Average"),
        "eps_low": cal.get("Earnings Low"),
        "eps_high": cal.get("Earnings High"),
        "rev_estimate": cal.get("Revenue Average"),
    }


def _extract_latest_news(ticker: yf.Ticker, limit: int = 5) -> list[dict[str, str]]:
    """Extract latest news items from yfinance (supports both v1.x nested content and legacy schema)."""
    try:
        raw_news = ticker.news or []
    except Exception:
        return []

    articles: list[dict[str, str]] = []
    for item in raw_news:
        if not isinstance(item, dict):
            continue

        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = content.get("title") or item.get("title")
        if not title:
            continue

        # URL
        url = ""
        click_url = content.get("clickThroughUrl")
        canon_url = content.get("canonicalUrl")
        if isinstance(click_url, dict) and click_url.get("url"):
            url = str(click_url["url"])
        elif isinstance(canon_url, dict) and canon_url.get("url"):
            url = str(canon_url["url"])
        elif item.get("link"):
            url = str(item["link"])

        # Publisher
        provider = content.get("provider")
        if isinstance(provider, dict) and provider.get("displayName"):
            publisher = str(provider["displayName"])
        else:
            publisher = str(item.get("publisher") or "Yahoo Finance")

        # Published time
        published_str = ""
        pub_raw = content.get("pubDate") or content.get("displayTime")
        if isinstance(pub_raw, str) and pub_raw:
            try:
                dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00")).astimezone()
                published_str = dt.strftime("%d %b %Y %H:%M")
            except Exception:
                published_str = pub_raw[:16]
        elif item.get("providerPublishTime"):
            try:
                dt = datetime.fromtimestamp(int(item["providerPublishTime"]), tz=timezone.utc).astimezone()
                published_str = dt.strftime("%d %b %Y %H:%M")
            except Exception:
                published_str = ""

        summary = str(content.get("summary") or content.get("description") or "").strip()

        articles.append(
            {
                "title": str(title).strip(),
                "publisher": publisher,
                "published_str": published_str,
                "url": url,
                "summary": summary,
            }
        )
        if len(articles) >= limit:
            break

    return articles


@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_bundle(
    symbol: str,
    period_key: str = "1Y",
    interval: str = "1d",
) -> dict[str, Any]:
    """Fetch price history, indicators, info, targets, earnings, news, and financials."""
    clean_symbol = symbol.strip().upper()
    ticker = yf.Ticker(clean_symbol)

    fetch_period, display_bars = PERIOD_FETCH_MAP.get(period_key, ("3y", 252))
    if interval == "1wk":
        fetch_period = "max"
        display_bars = max(display_bars // 5, 16) if display_bars else None
    elif interval == "1mo":
        fetch_period = "max"
        display_bars = max(display_bars // 21, 12) if display_bars else None

    raw_hist = ticker.history(period=fetch_period, interval=interval, auto_adjust=False)
    full_df = _normalize_ohlcv(raw_hist)
    if full_df.empty:
        raise ValueError(f"ไม่พบข้อมูลราคาของหุ้น '{clean_symbol}' กรุณาตรวจสอบชื่อย่อหุ้นสหรัฐฯ อีกครั้ง")

    full_df = compute_indicators(full_df)
    if display_bars is not None and len(full_df) > display_bars:
        chart_df = full_df.iloc[-display_bars:].copy()
    else:
        chart_df = full_df.copy()

    if interval == "1d" and fetch_period == "max":
        daily_max = full_df[["Close"]]
    else:
        raw_daily = ticker.history(period="max", interval="1d", auto_adjust=False)
        daily_max = _normalize_ohlcv(raw_daily)[["Close"]] if not raw_daily.empty else full_df[["Close"]]

    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    try:
        annual_fin = _build_financial_table(
            ticker.income_stmt,
            ticker.balance_sheet,
            ticker.cashflow,
            daily_max,
            quarterly=False,
        )
    except Exception:
        annual_fin = pd.DataFrame()

    try:
        quarterly_fin = _build_financial_table(
            ticker.quarterly_income_stmt,
            ticker.quarterly_balance_sheet,
            ticker.quarterly_cashflow,
            daily_max,
            quarterly=True,
        )
    except Exception:
        quarterly_fin = pd.DataFrame()

    analyst_targets = _extract_analyst_targets(ticker, info)
    next_earnings = _extract_next_earnings(ticker, info)
    latest_news = _extract_latest_news(ticker, limit=5)

    return {
        "symbol": clean_symbol,
        "chart_df": chart_df,
        "full_df": full_df,
        "info": info,
        "annual_financials": annual_fin,
        "quarterly_financials": quarterly_fin,
        "analyst_targets": analyst_targets,
        "next_earnings": next_earnings,
        "news": latest_news,
        "fetched_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _scan_single_ticker(symbol: str) -> dict[str, Any]:
    """Fetch 2Y daily data for one ticker and compute scanner snapshot metrics."""
    clean_sym = symbol.strip().upper()
    try:
        ticker = yf.Ticker(clean_sym)
        raw = ticker.history(period="2y", interval="1d", auto_adjust=False)
        df = _normalize_ohlcv(raw)
        if df.empty:
            return {"Ticker": clean_sym, "Error": "ไม่พบข้อมูล"}

        df = compute_indicators(df)
        latest = df.iloc[-1]
        close = float(latest["Close"])
        prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else close
        pct_change = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0

        # 52-week high over trailing ~252 trading sessions
        recent_52w = df.tail(252)
        high_52w = float(recent_52w["High"].max()) if not recent_52w.empty else close
        pct_from_high = ((close - high_52w) / high_52w * 100.0) if high_52w else 0.0

        ema20 = float(latest["EMA20"]) if pd.notna(latest["EMA20"]) else None
        ema50 = float(latest["EMA50"]) if pd.notna(latest["EMA50"]) else None
        ema200 = float(latest["EMA200"]) if pd.notna(latest["EMA200"]) else None
        rsi = float(latest["RSI"]) if pd.notna(latest["RSI"]) else None
        vol = float(latest["Volume"]) if pd.notna(latest["Volume"]) else None

        return {
            "Ticker": clean_sym,
            "ราคา ($)": close,
            "%Change": pct_change,
            "Volume": vol,
            "RSI (14)": rsi,
            "แนวโน้ม EMA": classify_ema_trend(close, ema20, ema50, ema200),
            "52W High ($)": high_52w,
            "% จาก 52W High": pct_from_high,
            "Error": None,
        }
    except Exception as exc:
        return {"Ticker": clean_sym, "Error": str(exc)}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_watchlist_scan(symbols: tuple[str, ...]) -> pd.DataFrame:
    """Concurrently scan all symbols in the watchlist and return a summary DataFrame."""
    clean_symbols: list[str] = []
    seen: set[str] = set()
    for sym in symbols:
        s = sym.strip().upper()
        if s and s not in seen:
            seen.add(s)
            clean_symbols.append(s)

    if not clean_symbols:
        return pd.DataFrame()

    results_by_sym: dict[str, dict[str, Any]] = {}
    max_workers = min(8, len(clean_symbols))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(_scan_single_ticker, s): s for s in clean_symbols}
        for future in as_completed(future_map):
            sym = future_map[future]
            try:
                results_by_sym[sym] = future.result()
            except Exception as exc:
                results_by_sym[sym] = {"Ticker": sym, "Error": str(exc)}

    ordered = [results_by_sym[s] for s in clean_symbols if s in results_by_sym]
    return pd.DataFrame(ordered)
