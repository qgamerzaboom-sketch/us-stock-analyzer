from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import yfinance as yf


PORTFOLIO_CSV_PATH = Path("portfolio.csv")
PORTFOLIO_COLUMNS = ["Ticker", "Shares", "AvgCost"]


def load_portfolio() -> pd.DataFrame:
    """Load saved portfolio holdings from relative portfolio.csv (cloud-safe)."""
    if not PORTFOLIO_CSV_PATH.exists():
        cached = st.session_state.get("_portfolio_fallback")
        if isinstance(cached, pd.DataFrame) and not cached.empty:
            return cached.copy().reset_index(drop=True)
        return pd.DataFrame(columns=PORTFOLIO_COLUMNS)

    try:
        if PORTFOLIO_CSV_PATH.stat().st_size == 0:
            return pd.DataFrame(columns=PORTFOLIO_COLUMNS)
        df = pd.read_csv(PORTFOLIO_CSV_PATH)
    except Exception:
        cached = st.session_state.get("_portfolio_fallback")
        if isinstance(cached, pd.DataFrame):
            return cached.copy().reset_index(drop=True)
        return pd.DataFrame(columns=PORTFOLIO_COLUMNS)

    for col in PORTFOLIO_COLUMNS:
        if col not in df.columns:
            return pd.DataFrame(columns=PORTFOLIO_COLUMNS)

    df = df[PORTFOLIO_COLUMNS].copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce")
    df["AvgCost"] = pd.to_numeric(df["AvgCost"], errors="coerce")
    df = df.dropna(subset=["Ticker", "Shares", "AvgCost"])
    df = df[(df["Ticker"] != "") & (df["Shares"] > 0) & (df["AvgCost"] >= 0)]
    return df.reset_index(drop=True)


def save_portfolio(df: pd.DataFrame) -> None:
    """Save portfolio holdings cleanly to relative portfolio.csv (with session fallback)."""
    clean = df[PORTFOLIO_COLUMNS].copy() if not df.empty else pd.DataFrame(columns=PORTFOLIO_COLUMNS)
    if not clean.empty:
        clean["Ticker"] = clean["Ticker"].astype(str).str.strip().str.upper()
        clean["Shares"] = pd.to_numeric(clean["Shares"], errors="coerce")
        clean["AvgCost"] = pd.to_numeric(clean["AvgCost"], errors="coerce")
        clean = clean.dropna(subset=PORTFOLIO_COLUMNS)
        clean = clean[(clean["Ticker"] != "") & (clean["Shares"] > 0) & (clean["AvgCost"] >= 0)]
    clean = clean.reset_index(drop=True)
    st.session_state["_portfolio_fallback"] = clean.copy()
    try:
        PORTFOLIO_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(PORTFOLIO_CSV_PATH, index=False, encoding="utf-8-sig")
    except OSError:
        pass


def upsert_holding(
    df: pd.DataFrame,
    ticker: str,
    shares: float,
    avg_cost: float,
    merge_dca: bool = True,
) -> pd.DataFrame:
    """Add a new holding or update an existing ticker (DCA weighted average or replace)."""
    sym = ticker.strip().upper()
    if not sym or shares <= 0 or avg_cost < 0:
        return df

    out = df.copy()
    if out.empty:
        out = pd.DataFrame(columns=PORTFOLIO_COLUMNS)

    mask = out["Ticker"] == sym
    if mask.any():
        idx = out.index[mask][0]
        if merge_dca:
            old_shares = float(out.loc[idx, "Shares"])
            old_cost = float(out.loc[idx, "AvgCost"])
            new_shares = old_shares + shares
            new_avg_cost = ((old_shares * old_cost) + (shares * avg_cost)) / new_shares
            out.loc[idx, "Shares"] = round(new_shares, 6)
            out.loc[idx, "AvgCost"] = round(new_avg_cost, 4)
        else:
            out.loc[idx, "Shares"] = round(shares, 6)
            out.loc[idx, "AvgCost"] = round(avg_cost, 4)
    else:
        new_row = pd.DataFrame(
            [{"Ticker": sym, "Shares": round(shares, 6), "AvgCost": round(avg_cost, 4)}]
        )
        out = pd.concat([out, new_row], ignore_index=True)

    save_portfolio(out)
    return out.reset_index(drop=True)


def delete_holding(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Remove a ticker from the portfolio and auto-save."""
    sym = ticker.strip().upper()
    out = df[df["Ticker"] != sym].reset_index(drop=True)
    save_portfolio(out)
    return out


def _fetch_one_latest_price(symbol: str) -> tuple[str, float | None, float | None]:
    """Return (symbol, latest_close, day_change_pct) for a single ticker."""
    sym = symbol.strip().upper()
    try:
        t = yf.Ticker(sym)
        hist = t.history(period="5d", interval="1d", auto_adjust=False)
        if hist is None or hist.empty:
            return sym, None, None
        closes = hist["Close"].dropna()
        if closes.empty:
            return sym, None, None
        latest = float(closes.iloc[-1])
        prev = float(closes.iloc[-2]) if len(closes) >= 2 else latest
        pct = ((latest - prev) / prev * 100.0) if prev else 0.0
        return sym, latest, pct
    except Exception:
        return sym, None, None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_portfolio_prices(symbols: tuple[str, ...]) -> dict[str, dict[str, float | None]]:
    """Concurrently fetch latest prices for all portfolio tickers."""
    unique = tuple(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if not unique:
        return {}

    prices: dict[str, dict[str, float | None]] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(unique))) as executor:
        futures = [executor.submit(_fetch_one_latest_price, sym) for sym in unique]
        for fut in as_completed(futures):
            sym, price, day_pct = fut.result()
            prices[sym] = {"price": price, "day_pct": day_pct}
    return prices


def build_portfolio_summary(
    holdings: pd.DataFrame,
    price_map: dict[str, dict[str, float | None]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-holding and aggregate portfolio valuation and P&L metrics."""
    if holdings.empty:
        return pd.DataFrame(), {
            "total_cost": 0.0,
            "total_value": 0.0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "count": 0,
        }

    rows: list[dict[str, Any]] = []
    for _, row in holdings.iterrows():
        sym = str(row["Ticker"])
        shares = float(row["Shares"])
        avg_cost = float(row["AvgCost"])
        cost_basis = shares * avg_cost

        info = price_map.get(sym, {})
        price = info.get("price")
        day_pct = info.get("day_pct")

        if price is not None and pd.notna(price):
            market_value = shares * float(price)
            pnl_usd = market_value - cost_basis
            pnl_pct = (pnl_usd / cost_basis * 100.0) if cost_basis > 0 else 0.0
        else:
            market_value = None
            pnl_usd = None
            pnl_pct = None

        rows.append(
            {
                "Ticker": sym,
                "จำนวนหุ้น": shares,
                "ต้นทุนเฉลี่ย ($)": avg_cost,
                "ราคาล่าสุด ($)": price,
                "วันนี้ (%)": day_pct,
                "ต้นทุนรวม ($)": cost_basis,
                "มูลค่าปัจจุบัน ($)": market_value,
                "กำไร/ขาดทุน ($)": pnl_usd,
                "กำไร/ขาดทุน (%)": pnl_pct,
            }
        )

    summary_df = pd.DataFrame(rows)
    total_cost = float(summary_df["ต้นทุนรวม ($)"].sum())
    valid_values = summary_df["มูลค่าปัจจุบัน ($)"].dropna()
    total_value = float(valid_values.sum()) if not valid_values.empty else 0.0

    # Calculate weights using current market value (fallback to cost basis if price missing)
    effective_val = summary_df["มูลค่าปัจจุบัน ($)"].fillna(summary_df["ต้นทุนรวม ($)"])
    denom = float(effective_val.sum())
    summary_df["สัดส่วนพอร์ต (%)"] = (effective_val / denom * 100.0) if denom > 0 else 0.0

    valid_cost_for_pnl = float(summary_df.loc[summary_df["มูลค่าปัจจุบัน ($)"].notna(), "ต้นทุนรวม ($)"].sum())
    total_pnl = total_value - valid_cost_for_pnl
    total_pnl_pct = (total_pnl / valid_cost_for_pnl * 100.0) if valid_cost_for_pnl > 0 else 0.0

    summary_df = summary_df.sort_values(by="มูลค่าปัจจุบัน ($)", ascending=False, na_position="last").reset_index(
        drop=True
    )

    totals = {
        "total_cost": total_cost,
        "total_value": total_value,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "count": len(summary_df),
    }
    return summary_df, totals
