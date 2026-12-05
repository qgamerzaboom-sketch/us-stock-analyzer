from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from data_service import _normalize_ohlcv


def _fetch_close_series(symbol: str, period: str = "1y") -> tuple[str, pd.Series | None]:
    """Fetch adjusted/close daily series for one ticker."""
    sym = symbol.strip().upper()
    try:
        t = yf.Ticker(sym)
        raw = t.history(period=period, interval="1d", auto_adjust=True)
        df = _normalize_ohlcv(raw)
        if df.empty:
            return sym, None
        series = df["Close"].astype(float)
        series.name = sym
        return sym, series
    except Exception:
        return sym, None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_close_matrix(symbols: tuple[str, ...], period: str = "1y") -> pd.DataFrame:
    """Concurrently fetch daily close prices for multiple tickers and align by date."""
    clean = tuple(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if not clean:
        return pd.DataFrame()

    series_map: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(clean))) as executor:
        futures = [executor.submit(_fetch_close_series, sym, period) for sym in clean]
        for fut in as_completed(futures):
            sym, s = fut.result()
            if s is not None and not s.empty:
                series_map[sym] = s

    ordered_cols = [series_map[s] for s in clean if s in series_map]
    if not ordered_cols:
        return pd.DataFrame()

    price_df = pd.concat(ordered_cols, axis=1).sort_index()
    # Forward-fill tiny single-day calendar gaps, then drop leading NaNs
    price_df = price_df.ffill().dropna(how="any")
    return price_df


def compute_correlation_analysis(price_df: pd.DataFrame) -> dict[str, Any]:
    """Compute daily return correlation matrix and extract high/low correlation pairs."""
    if price_df is None or price_df.empty or price_df.shape[1] < 2:
        raise ValueError("ต้องมีหุ้นอย่างน้อย 2 ตัวที่มีข้อมูลครบเพื่อคำนวณ Correlation Matrix")

    returns = price_df.pct_change().dropna(how="any")
    if len(returns) < 10:
        raise ValueError("ข้อมูลวันทำการที่ตรงกันมีน้อยเกินไปสำหรับคำนวณ Correlation")

    corr_matrix = returns.corr()
    tickers = list(corr_matrix.columns)

    pairs: list[dict[str, Any]] = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            val = float(corr_matrix.iloc[i, j])
            if pd.notna(val):
                pairs.append({"pair": f"{tickers[i]} - {tickers[j]}", "a": tickers[i], "b": tickers[j], "corr": val})

    pairs.sort(key=lambda x: x["corr"], reverse=True)
    high_risk_pairs = [p for p in pairs if p["corr"] >= 0.70]
    moderate_pairs = [p for p in pairs if 0.50 <= p["corr"] < 0.70]
    avg_corr = float(np.mean([p["corr"] for p in pairs])) if pairs else 0.0

    return {
        "corr_matrix": corr_matrix,
        "pairs_sorted": pairs,
        "high_risk_pairs": high_risk_pairs,
        "moderate_pairs": moderate_pairs,
        "lowest_pair": pairs[-1] if pairs else None,
        "highest_pair": pairs[0] if pairs else None,
        "avg_corr": avg_corr,
        "num_days": len(returns),
    }


def run_monte_carlo_gbm(
    daily_returns: pd.Series,
    initial_capital: float = 10000.0,
    years: int = 3,
    num_simulations: int = 1000,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run Geometric Brownian Motion Monte Carlo simulation from historical daily simple returns."""
    clean_ret = daily_returns.dropna().astype(float)
    # Guard against impossible <= -100% simple returns
    clean_ret = clean_ret[clean_ret > -0.99]
    if len(clean_ret) < 20:
        raise ValueError("ข้อมูลผลตอบแทนย้อนหลังไม่เพียงพอ (ต้องมีอย่างน้อย 20 วันทำการ)")

    # Log returns already incorporate Ito's -0.5 * sigma^2 adjustment
    log_returns = np.log1p(clean_ret.to_numpy())
    daily_drift = float(np.mean(log_returns))
    daily_vol = float(np.std(log_returns, ddof=1))

    trading_days = int(years) * 252
    rng = np.random.default_rng(seed)

    # Generate Z ~ N(0, 1) of shape (trading_days, num_simulations)
    z = rng.standard_normal(size=(trading_days, int(num_simulations)))
    step_log_returns = daily_drift + daily_vol * z
    cum_log_returns = np.vstack([np.zeros((1, int(num_simulations))), np.cumsum(step_log_returns, axis=0)])
    paths = float(initial_capital) * np.exp(cum_log_returns)

    # Percentile trajectories across simulations at each time step
    p10_path = np.percentile(paths, 10, axis=1)
    p50_path = np.percentile(paths, 50, axis=1)
    p90_path = np.percentile(paths, 90, axis=1)
    mean_path = np.mean(paths, axis=1)

    final_values = paths[-1, :]
    p10_final = float(p10_path[-1])
    p50_final = float(p50_path[-1])
    p90_final = float(p90_path[-1])
    mean_final = float(np.mean(final_values))
    prob_loss_pct = float(np.mean(final_values < initial_capital) * 100.0)
    prob_double_pct = float(np.mean(final_values >= initial_capital * 2.0) * 100.0)

    # Build future business-day date axis
    start_day = pd.Timestamp.today().normalize()
    future_dates = pd.bdate_range(start=start_day, periods=trading_days + 1)

    # Select up to 60 representative sample paths for fast, smooth plotting
    max_display_paths = min(60, int(num_simulations))
    sample_indices = np.linspace(0, int(num_simulations) - 1, max_display_paths, dtype=int)
    sample_paths = paths[:, sample_indices]

    # Annualized stats for transparency
    ann_return_pct = (np.exp((daily_drift + 0.5 * (daily_vol ** 2)) * 252.0) - 1.0) * 100.0
    ann_vol_pct = daily_vol * np.sqrt(252.0) * 100.0

    return {
        "dates": future_dates,
        "sample_paths": sample_paths,
        "p10_path": p10_path,
        "p50_path": p50_path,
        "p90_path": p90_path,
        "mean_path": mean_path,
        "final_values": final_values,
        "metrics": {
            "initial_capital": float(initial_capital),
            "years": int(years),
            "num_simulations": int(num_simulations),
            "p10_final": p10_final,
            "p50_final": p50_final,
            "p90_final": p90_final,
            "mean_final": mean_final,
            "p10_ret_pct": (p10_final / initial_capital - 1.0) * 100.0,
            "p50_ret_pct": (p50_final / initial_capital - 1.0) * 100.0,
            "p90_ret_pct": (p90_final / initial_capital - 1.0) * 100.0,
            "mean_ret_pct": (mean_final / initial_capital - 1.0) * 100.0,
            "prob_loss_pct": prob_loss_pct,
            "prob_double_pct": prob_double_pct,
            "ann_return_pct": float(ann_return_pct),
            "ann_vol_pct": float(ann_vol_pct),
            "hist_days": len(clean_ret),
        },
    }
