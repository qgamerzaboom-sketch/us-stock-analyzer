from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from data_service import _normalize_ohlcv


BACKTEST_PERIOD_MAP: dict[str, tuple[str, int | None]] = {
    "6M": ("2y", 126),
    "1Y": ("3y", 252),
    "2Y": ("5y", 504),
    "3Y": ("5y", 756),
    "5Y": ("10y", 1260),
    "MAX": ("max", None),
}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_backtest_history(symbol: str, period_key: str = "2Y") -> tuple[pd.DataFrame, int | None]:
    """Fetch daily OHLCV with extra warm-up bars for indicator calculation."""
    clean_symbol = symbol.strip().upper()
    fetch_period, display_bars = BACKTEST_PERIOD_MAP.get(period_key, ("5y", 504))
    ticker = yf.Ticker(clean_symbol)
    raw = ticker.history(period=fetch_period, interval="1d", auto_adjust=False)
    df = _normalize_ohlcv(raw)
    if df.empty:
        raise ValueError(f"ไม่พบข้อมูลราคาย้อนหลังของหุ้น '{clean_symbol}'")
    return df, display_bars


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
    return rsi


def run_backtest(
    full_df: pd.DataFrame,
    display_bars: int | None,
    strategy: str,
    initial_capital: float = 10000.0,
    fee_pct: float = 0.10,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a long-only backtest with realistic fee accounting and Buy & Hold benchmark."""
    if full_df is None or full_df.empty:
        raise ValueError("ไม่มีข้อมูลราคาเพียงพอสำหรับทำ Backtest")

    params = params or {}
    df = full_df.copy()
    close = df["Close"].astype(float)
    indicator_meta: dict[str, Any] = {"strategy": strategy}

    # --- 1. Compute strategy indicators & raw buy/sell conditions on full warm-up data ---
    if strategy == "EMA Crossover":
        fast = int(params.get("fast", 20))
        slow = int(params.get("slow", 50))
        if fast >= slow:
            raise ValueError("ค่า Fast EMA ต้องน้อยกว่า Slow EMA")

        df["IND_FAST"] = close.ewm(span=fast, adjust=False).mean()
        df["IND_SLOW"] = close.ewm(span=slow, adjust=False).mean()

        prev_fast = df["IND_FAST"].shift(1)
        prev_slow = df["IND_SLOW"].shift(1)
        df["RAW_BUY"] = (prev_fast <= prev_slow) & (df["IND_FAST"] > df["IND_SLOW"])
        df["RAW_SELL"] = (prev_fast >= prev_slow) & (df["IND_FAST"] < df["IND_SLOW"])
        indicator_meta.update({"fast": fast, "slow": slow})

    elif strategy == "RSI Mean Reversion":
        rsi_period = int(params.get("rsi_period", 14))
        buy_th = float(params.get("buy_threshold", 30.0))
        sell_th = float(params.get("sell_threshold", 70.0))
        if buy_th >= sell_th:
            raise ValueError("ค่า RSI Buy Threshold ต้องน้อยกว่า Sell Threshold")

        df["IND_RSI"] = _compute_rsi(close, period=rsi_period)
        df["RAW_BUY"] = df["IND_RSI"] <= buy_th
        df["RAW_SELL"] = df["IND_RSI"] >= sell_th
        indicator_meta.update(
            {"rsi_period": rsi_period, "buy_threshold": buy_th, "sell_threshold": sell_th}
        )

    elif strategy == "MACD Crossover":
        macd_fast = int(params.get("macd_fast", 12))
        macd_slow = int(params.get("macd_slow", 26))
        macd_sig = int(params.get("macd_signal", 9))
        if macd_fast >= macd_slow:
            raise ValueError("ค่า MACD Fast ต้องน้อยกว่า MACD Slow")

        ema_f = close.ewm(span=macd_fast, adjust=False).mean()
        ema_s = close.ewm(span=macd_slow, adjust=False).mean()
        df["IND_MACD"] = ema_f - ema_s
        df["IND_SIGNAL"] = df["IND_MACD"].ewm(span=macd_sig, adjust=False).mean()
        df["IND_HIST"] = df["IND_MACD"] - df["IND_SIGNAL"]

        prev_m = df["IND_MACD"].shift(1)
        prev_s = df["IND_SIGNAL"].shift(1)
        df["RAW_BUY"] = (prev_m <= prev_s) & (df["IND_MACD"] > df["IND_SIGNAL"])
        df["RAW_SELL"] = (prev_m >= prev_s) & (df["IND_MACD"] < df["IND_SIGNAL"])
        indicator_meta.update({"macd_fast": macd_fast, "macd_slow": macd_slow, "macd_signal": macd_sig})
    else:
        raise ValueError(f"ไม่รู้จักกลยุทธ์: {strategy}")

    # Slice to target evaluation window after warm-up indicators are ready
    if display_bars is not None and len(df) > display_bars:
        bt = df.iloc[-display_bars:].copy()
    else:
        bt = df.copy()

    if len(bt) < 5:
        raise ValueError("ข้อมูลในช่วงเวลาที่เลือกมีน้อยเกินไปสำหรับจำลองการเทรด")

    # --- 2. Simulate trades chronologically ---
    fee_rate = max(0.0, float(fee_pct)) / 100.0
    cash = float(initial_capital)
    shares = 0.0

    # Buy & Hold benchmark (buy at bar 0 close paying entry fee)
    first_close = float(bt["Close"].iloc[0])
    bh_shares = (float(initial_capital) * (1.0 - fee_rate)) / first_close if first_close > 0 else 0.0

    strategy_equity: list[float] = []
    bh_equity: list[float] = []
    executed_buys: list[float] = []
    executed_sells: list[float] = []
    trades: list[dict[str, Any]] = []

    open_trade: dict[str, Any] | None = None

    for dt, row in bt.iterrows():
        price = float(row["Close"])
        want_buy = bool(row["RAW_BUY"]) if pd.notna(row["RAW_BUY"]) else False
        want_sell = bool(row["RAW_SELL"]) if pd.notna(row["RAW_SELL"]) else False

        did_buy = np.nan
        did_sell = np.nan

        if shares == 0.0 and want_buy and price > 0:
            buy_fee = cash * fee_rate
            invest_cash = cash - buy_fee
            shares = invest_cash / price
            open_trade = {
                "entry_date": dt,
                "entry_price": price,
                "shares": shares,
                "entry_capital": cash,
                "buy_fee": buy_fee,
            }
            cash = 0.0
            did_buy = price

        elif shares > 0.0 and want_sell and price > 0:
            gross_proceeds = shares * price
            sell_fee = gross_proceeds * fee_rate
            net_proceeds = gross_proceeds - sell_fee
            cash = net_proceeds

            if open_trade is not None:
                pnl_usd = net_proceeds - open_trade["entry_capital"]
                pnl_pct = (pnl_usd / open_trade["entry_capital"] * 100.0) if open_trade["entry_capital"] > 0 else 0.0
                hold_days = int((dt - open_trade["entry_date"]).days)
                trades.append(
                    {
                        "ไม้ที่": len(trades) + 1,
                        "วันที่ซื้อ": open_trade["entry_date"].strftime("%Y-%m-%d"),
                        "ราคาซื้อ ($)": open_trade["entry_price"],
                        "วันที่ขาย": dt.strftime("%Y-%m-%d"),
                        "ราคาขาย ($)": price,
                        "จำนวนหุ้น": open_trade["shares"],
                        "ถือครอง (วัน)": hold_days,
                        "ค่าธรรมเนียม ($)": open_trade["buy_fee"] + sell_fee,
                        "กำไร/ขาดทุน ($)": pnl_usd,
                        "ผลตอบแทน (%)": pnl_pct,
                        "สถานะ": "ปิดแล้ว",
                    }
                )
            shares = 0.0
            open_trade = None
            did_sell = price

        current_eq = cash + (shares * price)
        strategy_equity.append(current_eq)
        bh_equity.append(bh_shares * price)
        executed_buys.append(did_buy)
        executed_sells.append(did_sell)

    # Record still-open position at end of period as unrealized row in Trade Log
    if open_trade is not None and shares > 0.0:
        last_dt = bt.index[-1]
        last_price = float(bt["Close"].iloc[-1])
        est_value = shares * last_price
        pnl_usd = est_value - open_trade["entry_capital"]
        pnl_pct = (pnl_usd / open_trade["entry_capital"] * 100.0) if open_trade["entry_capital"] > 0 else 0.0
        hold_days = int((last_dt - open_trade["entry_date"]).days)
        trades.append(
            {
                "ไม้ที่": len(trades) + 1,
                "วันที่ซื้อ": open_trade["entry_date"].strftime("%Y-%m-%d"),
                "ราคาซื้อ ($)": open_trade["entry_price"],
                "วันที่ขาย": f"{last_dt.strftime('%Y-%m-%d')} (ล่าสุด)",
                "ราคาขาย ($)": last_price,
                "จำนวนหุ้น": open_trade["shares"],
                "ถือครอง (วัน)": hold_days,
                "ค่าธรรมเนียม ($)": open_trade["buy_fee"],
                "กำไร/ขาดทุน ($)": pnl_usd,
                "ผลตอบแทน (%)": pnl_pct,
                "สถานะ": "ถืออยู่ (Open)",
            }
        )

    bt["Strategy_Equity"] = strategy_equity
    bt["BH_Equity"] = bh_equity
    bt["Buy_Marker"] = executed_buys
    bt["Sell_Marker"] = executed_sells

    # --- 3. Compute summary performance metrics ---
    final_equity = float(bt["Strategy_Equity"].iloc[-1])
    bh_final = float(bt["BH_Equity"].iloc[-1])

    total_return_pct = ((final_equity - initial_capital) / initial_capital * 100.0) if initial_capital > 0 else 0.0
    bh_return_pct = ((bh_final - initial_capital) / initial_capital * 100.0) if initial_capital > 0 else 0.0

    strat_dd = (bt["Strategy_Equity"] / bt["Strategy_Equity"].cummax() - 1.0) * 100.0
    bh_dd = (bt["BH_Equity"] / bt["BH_Equity"].cummax() - 1.0) * 100.0
    max_drawdown_pct = float(strat_dd.min()) if not strat_dd.empty else 0.0
    bh_max_drawdown_pct = float(bh_dd.min()) if not bh_dd.empty else 0.0

    trade_log_df = pd.DataFrame(trades)
    closed_trades = trade_log_df[trade_log_df["สถานะ"] == "ปิดแล้ว"] if not trade_log_df.empty else pd.DataFrame()
    total_trade_count = len(trade_log_df)
    closed_count = len(closed_trades)

    if closed_count > 0:
        wins = int((closed_trades["กำไร/ขาดทุน ($)"] > 0).sum())
        win_rate_pct: float | None = wins / closed_count * 100.0
    elif total_trade_count > 0:
        wins = int((trade_log_df["กำไร/ขาดทุน ($)"] > 0).sum())
        win_rate_pct = wins / total_trade_count * 100.0
    else:
        win_rate_pct = None

    metrics = {
        "initial_capital": float(initial_capital),
        "final_equity": final_equity,
        "bh_final": bh_final,
        "total_return_pct": total_return_pct,
        "bh_return_pct": bh_return_pct,
        "alpha_pct": total_return_pct - bh_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "bh_max_drawdown_pct": bh_max_drawdown_pct,
        "win_rate_pct": win_rate_pct,
        "total_trades": total_trade_count,
        "closed_trades": closed_count,
        "has_open_position": open_trade is not None,
        "start_date": bt.index[0].strftime("%Y-%m-%d"),
        "end_date": bt.index[-1].strftime("%Y-%m-%d"),
    }

    return {
        "bt_df": bt,
        "trade_log": trade_log_df,
        "metrics": metrics,
        "indicator_meta": indicator_meta,
    }
