from __future__ import annotations

from datetime import date
import html
import math

import pandas as pd
import streamlit as st

from ai_service import (
    DEFAULT_GEMINI_MODEL,
    analyze_stock_with_gemini,
    build_stock_ai_context,
    resolve_gemini_api_key,
)
from backtest_service import BACKTEST_PERIOD_MAP, fetch_backtest_history, run_backtest
from charts import (
    build_backtest_signals_chart,
    build_correlation_heatmap,
    build_de_chart,
    build_eps_pe_chart,
    build_equity_curve_chart,
    build_fcf_chart,
    build_monte_carlo_chart,
    build_monte_carlo_hist_chart,
    build_portfolio_pie_chart,
    build_price_target_chart,
    build_revenue_net_income_chart,
    build_risk_reward_chart,
    build_technical_chart,
)
from data_service import (
    DEFAULT_WATCHLIST,
    INTERVAL_MAP,
    PERIOD_FETCH_MAP,
    classify_ema_trend,
    fetch_stock_bundle,
    fetch_watchlist_scan,
    format_volume_short,
)
from journal_service import (
    JOURNAL_CSV_PATH,
    add_journal_entry,
    delete_journal_entry,
    load_journal,
    to_csv_bytes,
    to_excel_bytes,
)
from portfolio_service import (
    PORTFOLIO_CSV_PATH,
    build_portfolio_summary,
    delete_holding,
    fetch_portfolio_prices,
    load_portfolio,
    upsert_holding,
)
from quant_service import (
    compute_correlation_analysis,
    fetch_close_matrix,
    run_monte_carlo_gbm,
)


st.set_page_config(
    page_title="US Stock Analyzer | วิเคราะห์หุ้นสหรัฐฯ",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
        .stock-header {
            background: linear-gradient(135deg, #161B22 0%, #1C2333 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-bottom: 0.25rem;
            background-color: rgba(41, 98, 255, 0.18);
            color: #90CAF9;
            border: 1px solid rgba(41, 98, 255, 0.35);
        }
        .badge-earnings {
            background-color: rgba(255, 167, 38, 0.16);
            color: #FFCA28;
            border: 1px solid rgba(255, 167, 38, 0.4);
        }
        .info-card {
            background-color: #161B22;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .news-card {
            background-color: #161B22;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-left: 3px solid #2962FF;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.65rem;
        }
        .news-title {
            color: #F0F6FC !important;
            text-decoration: none;
            font-weight: 600;
            font-size: 0.98rem;
        }
        .news-title:hover {
            color: #90CAF9 !important;
            text-decoration: underline;
        }
        .news-meta {
            color: #8B949E;
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }
        .news-summary {
            color: #C9D1D9;
            font-size: 0.86rem;
            margin-top: 0.4rem;
            line-height: 1.45;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_large_usd(val: float | int | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1e12:
        return f"{sign}${abs_val / 1e12:,.2f}T"
    if abs_val >= 1e9:
        return f"{sign}${abs_val / 1e9:,.2f}B"
    if abs_val >= 1e6:
        return f"{sign}${abs_val / 1e6:,.2f}M"
    return f"{sign}${abs_val:,.2f}"


def fmt_num(val: float | int | None, suffix: str = "", prefix: str = "", digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{prefix}{val:,.{digits}f}{suffix}"


def latest_non_null(series: pd.Series) -> tuple[float | None, float | None]:
    valid = series.dropna()
    if valid.empty:
        return None, None
    latest = float(valid.iloc[-1])
    prev = float(valid.iloc[-2]) if len(valid) >= 2 else None
    return latest, prev


def calc_pct_change(latest: float | None, prev: float | None) -> str | None:
    if latest is None or prev is None or prev == 0:
        return None
    pct = (latest - prev) / abs(prev) * 100.0
    return f"{pct:+.1f}% vs งวดก่อน"


def _style_pct_change(val: object) -> str:
    if pd.isna(val) or not isinstance(val, (int, float)):
        return ""
    if val > 0:
        return "color: #26A69A; background-color: rgba(38, 166, 154, 0.14); font-weight: 600;"
    if val < 0:
        return "color: #EF5350; background-color: rgba(239, 83, 80, 0.14); font-weight: 600;"
    return "color: #C9D1D9;"


def _style_rsi(val: object) -> str:
    if pd.isna(val) or not isinstance(val, (int, float)):
        return ""
    if val >= 70:
        return "color: #EF5350; background-color: rgba(239, 83, 80, 0.18); font-weight: 700;"
    if val <= 30:
        return "color: #26A69A; background-color: rgba(38, 166, 154, 0.18); font-weight: 700;"
    if val >= 60:
        return "color: #FFCA28;"
    if val <= 40:
        return "color: #64B5F6;"
    return "color: #C9D1D9;"


def _style_ema_trend(val: object) -> str:
    if not isinstance(val, str):
        return ""
    if "ขาขึ้นแข็งแกร่ง" in val:
        return "color: #26A69A; background-color: rgba(38, 166, 154, 0.18); font-weight: 600;"
    if "ขาขึ้น" in val:
        return "color: #64B5F6; background-color: rgba(41, 182, 246, 0.15); font-weight: 600;"
    if "รีบาวด์" in val:
        return "color: #FFA726; background-color: rgba(255, 167, 38, 0.15); font-weight: 600;"
    if "ขาลง" in val:
        return "color: #EF5350; background-color: rgba(239, 83, 80, 0.18); font-weight: 600;"
    return "color: #C9D1D9;"


def _style_drawdown(val: object) -> str:
    if pd.isna(val) or not isinstance(val, (int, float)):
        return ""
    if val >= -5:
        return "color: #26A69A; background-color: rgba(38, 166, 154, 0.14); font-weight: 600;"
    if val >= -15:
        return "color: #FFCA28; background-color: rgba(255, 202, 40, 0.12);"
    return "color: #EF5350; background-color: rgba(239, 83, 80, 0.16); font-weight: 600;"


def _style_trade_side(val: object) -> str:
    if not isinstance(val, str):
        return ""
    if val.upper() == "BUY":
        return "color: #26A69A; background-color: rgba(38, 166, 154, 0.16); font-weight: 700;"
    if val.upper() == "SELL":
        return "color: #EF5350; background-color: rgba(239, 83, 80, 0.16); font-weight: 700;"
    return ""


def render_export_buttons(
    df: pd.DataFrame,
    filename_base: str,
    sheet_name: str,
    key_prefix: str,
) -> None:
    """Render side-by-side Download CSV and Download Excel (.xlsx) buttons with safe CSV fallback."""
    if df is None or df.empty:
        return
    csv_data = to_csv_bytes(df)
    ec1, ec2, _ = st.columns([1.2, 1.3, 2.5])
    ec1.download_button(
        label="📥 ดาวน์โหลด CSV",
        data=csv_data,
        file_name=f"{filename_base}.csv",
        mime="text/csv",
        width="stretch",
        key=f"{key_prefix}_csv",
    )
    try:
        excel_data = to_excel_bytes(df, sheet_name=sheet_name)
        ec2.download_button(
            label="📊 ดาวน์โหลด Excel (.xlsx)",
            data=excel_data,
            file_name=f"{filename_base}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key=f"{key_prefix}_xlsx",
        )
    except Exception:
        ec2.download_button(
            label="📥 ดาวน์โหลด CSV (สำรอง)",
            data=csv_data,
            file_name=f"{filename_base}_fallback.csv",
            mime="text/csv",
            width="stretch",
            key=f"{key_prefix}_xlsx_fallback",
        )


# --- Session State ---
if "ticker" not in st.session_state:
    st.session_state["ticker"] = DEFAULT_WATCHLIST[0]
if "watchlist_text" not in st.session_state:
    st.session_state["watchlist_text"] = ", ".join(DEFAULT_WATCHLIST)


# --- Sidebar Controls ---
with st.sidebar:
    st.title("📈 US Stock Analyzer")
    st.caption("วิเคราะห์หุ้นสหรัฐฯ แบบเรียลไทม์ด้วยข้อมูลจาก Yahoo Finance")

    ticker_input = st.text_input(
        "ชื่อย่อหุ้นสหรัฐฯ (Ticker)",
        value=st.session_state["ticker"],
        placeholder="เช่น NVDA, RKLB, ONDS, QQQ",
    ).strip().upper()

    if ticker_input:
        st.session_state["ticker"] = ticker_input

    st.caption("หุ้นที่ดูประจำ (คลิกเลือกด่วน)")
    p_cols = st.columns(2)
    for idx, sym in enumerate(DEFAULT_WATCHLIST):
        if p_cols[idx % 2].button(sym, width="stretch", key=f"pop_{sym}"):
            st.session_state["ticker"] = sym
            st.rerun()

    st.divider()

    period_key = st.selectbox(
        "ช่วงเวลาย้อนหลัง (Period)",
        options=list(PERIOD_FETCH_MAP.keys()),
        index=2,  # 1Y
    )
    interval_label = st.selectbox(
        "กรอบเวลาแท่งเทียน (Interval)",
        options=list(INTERVAL_MAP.keys()),
        index=0,  # 1d
    )
    interval = INTERVAL_MAP[interval_label]

    st.subheader("อินดิเคเตอร์กราฟ")
    c1, c2 = st.columns(2)
    show_ema20 = c1.checkbox("EMA 20", value=True)
    show_ema50 = c2.checkbox("EMA 50", value=True)
    show_ema200 = c1.checkbox("EMA 200", value=True)
    show_volume = c2.checkbox("Volume", value=True)
    show_rsi = c1.checkbox("RSI (14)", value=True)
    show_macd = c2.checkbox("MACD", value=True)

    st.divider()
    st.subheader("🤖 Gemini AI")
    sidebar_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="วาง API Key ที่นี่ (หรือตั้งค่า st.secrets / ENV)",
        help="รองรับการอ่านอัตโนมัติจาก st.secrets['GEMINI_API_KEY'] และ environment variable GEMINI_API_KEY",
        key="gemini_api_key_input",
    )
    resolved_api_key, key_source = resolve_gemini_api_key(sidebar_api_key)
    if resolved_api_key:
        st.caption(f"🟢 พร้อมใช้งาน AI (Key จาก: `{key_source}` | โมเดล `{DEFAULT_GEMINI_MODEL}`)")
    else:
        st.caption("⚪ ยังไม่ได้ตั้งค่า Gemini API Key")

    st.divider()
    if st.button("🔄 รีเฟรชข้อมูลล่าสุด", type="primary", width="stretch"):
        st.cache_data.clear()
        st.toast("กำลังดึงข้อมูลล่าสุดจาก Yahoo Finance...", icon="🔄")
        st.rerun()


# --- Load Stock Data ---
active_symbol = st.session_state["ticker"]
if not active_symbol:
    st.info("กรุณาพิมพ์ชื่อย่อหุ้นสหรัฐฯ ทางแถบด้านซ้าย เช่น NVDA, RKLB, QQQ")
    st.stop()

with st.spinner(f"กำลังโหลดข้อมูลหุ้น {active_symbol} ..."):
    try:
        bundle = fetch_stock_bundle(active_symbol, period_key=period_key, interval=interval)
    except Exception as exc:
        st.error(f"ไม่สามารถดึงข้อมูลหุ้น `{active_symbol}` ได้: {exc}")
        st.stop()

chart_df: pd.DataFrame = bundle["chart_df"]
info: dict = bundle["info"]
annual_fin: pd.DataFrame = bundle["annual_financials"]
quarterly_fin: pd.DataFrame = bundle["quarterly_financials"]
analyst_targets: dict = bundle.get("analyst_targets") or {}
next_earnings: dict = bundle.get("next_earnings") or {}
latest_news: list[dict] = bundle.get("news") or []
fetched_at: str = bundle["fetched_at"]


# --- Top Company Header ---
latest_row = chart_df.iloc[-1]
prev_close = float(chart_df["Close"].iloc[-2]) if len(chart_df) >= 2 else float(latest_row["Close"])
current_price = float(latest_row["Close"])
price_diff = current_price - prev_close
price_pct = (price_diff / prev_close * 100.0) if prev_close else 0.0

company_name = html.escape(str(info.get("longName") or info.get("shortName") or active_symbol))
exchange = html.escape(str(info.get("exchange") or "US"))
sector = html.escape(str(info.get("sector") or "N/A"))
industry = html.escape(str(info.get("industry") or "N/A"))
currency = info.get("currency") or "USD"

earnings_badge_html = ""
if next_earnings.get("date_str"):
    days = next_earnings.get("days_until")
    days_txt = f" (อีก {days} วัน)" if isinstance(days, int) and days >= 0 else ""
    earnings_badge_html = (
        f'<span class="badge badge-earnings">📅 งบถัดไป: '
        f'{html.escape(str(next_earnings["date_str"]))}{days_txt}</span>'
    )

header_left, header_right = st.columns([4, 1])
with header_left:
    st.markdown(
        f"""
        <div class="stock-header">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px;">
                <div>
                    <h2 style="margin:0; padding:0;">{company_name} <span style="color:#90CAF9;">({html.escape(active_symbol)})</span></h2>
                    <div style="margin-top:6px;">
                        <span class="badge">{exchange}</span>
                        <span class="badge">{sector}</span>
                        <span class="badge">{industry}</span>
                        {earnings_badge_html}
                        <span style="color:#8B949E; font-size:0.82rem;">อัปเดตล่าสุด: {fetched_at}</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with header_right:
    st.write("")
    if st.button("🔄 รีเฟรชล่าสุด", width="stretch", key="top_refresh"):
        st.cache_data.clear()
        st.rerun()

# Key Overview Metrics
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(
    label=f"ราคาล่าสุด ({currency})",
    value=f"${current_price:,.2f}",
    delta=f"{price_diff:+.2f} ({price_pct:+.2f}%)",
)
m2.metric(label="Market Cap", value=fmt_large_usd(info.get("marketCap")))
m3.metric(
    label="Trailing P/E",
    value=fmt_num(info.get("trailingPE"), suffix="x"),
    delta=f"Fwd P/E: {fmt_num(info.get('forwardPE'), suffix='x')}" if info.get("forwardPE") else None,
    delta_color="off",
)
m4.metric(
    label="52W High / Low",
    value=f"${info.get('fiftyTwoWeekHigh', 0):,.2f}" if info.get("fiftyTwoWeekHigh") else "N/A",
    delta=f"Low: ${info.get('fiftyTwoWeekLow', 0):,.2f}" if info.get("fiftyTwoWeekLow") else None,
    delta_color="off",
)
div_yield = info.get("dividendYield")
if div_yield is not None and div_yield > 0:
    div_display = f"{div_yield:.2f}%" if div_yield > 0.2 else f"{div_yield * 100:.2f}%"
else:
    div_display = "N/A"
m5.metric(label="Dividend Yield", value=div_display)


# --- Main Tabs ---
tab_tech, tab_fin, tab_scanner, tab_portfolio, tab_backtest, tab_quant, tab_journal = st.tabs(
    [
        "📊 กราฟเทคนิค & ข้อมูลหุ้น",
        "📑 งบการเงินย้อนหลัง (Financials)",
        "🔎 Watchlist Scanner",
        "💼 พอร์ตและบริหารความเสี่ยง (Portfolio & Risk)",
        "🧪 ทดสอบกลยุทธ์ (Backtester)",
        "📐 Correlation & Monte Carlo",
        "📓 บันทึกการเทรด (Trading Journal)",
    ]
)


# ================= TAB 1: TECHNICAL + TARGETS + EARNINGS + NEWS =================
with tab_tech:
    fig_tech = build_technical_chart(
        chart_df,
        symbol=active_symbol,
        interval=interval,
        show_ema20=show_ema20,
        show_ema50=show_ema50,
        show_ema200=show_ema200,
        show_volume=show_volume,
        show_rsi=show_rsi,
        show_macd=show_macd,
    )
    st.plotly_chart(fig_tech, width="stretch", theme=None)

    # Latest Indicator Snapshot
    st.subheader("สรุปสัญญาณอินดิเคเตอร์ล่าสุด")
    ema20_val = float(latest_row["EMA20"]) if pd.notna(latest_row["EMA20"]) else None
    ema50_val = float(latest_row["EMA50"]) if pd.notna(latest_row["EMA50"]) else None
    ema200_val = float(latest_row["EMA200"]) if pd.notna(latest_row["EMA200"]) else None
    rsi_val = float(latest_row["RSI"]) if pd.notna(latest_row["RSI"]) else None
    macd_val = float(latest_row["MACD"]) if pd.notna(latest_row["MACD"]) else None
    sig_val = float(latest_row["MACD_Signal"]) if pd.notna(latest_row["MACD_Signal"]) else None
    vol_val = float(latest_row["Volume"]) if pd.notna(latest_row["Volume"]) else None

    if rsi_val is None:
        rsi_status = "N/A"
    elif rsi_val >= 70:
        rsi_status = "Overbought (ซื้อมากเกินไป)"
    elif rsi_val <= 30:
        rsi_status = "Oversold (ขายมากเกินไป)"
    else:
        rsi_status = "Neutral (ปกติ)"

    if macd_val is not None and sig_val is not None:
        macd_status = "Bullish (MACD > Signal)" if macd_val >= sig_val else "Bearish (MACD < Signal)"
    else:
        macd_status = "N/A"

    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric(
        "EMA 20",
        fmt_num(ema20_val, prefix="$"),
        delta=f"{((current_price - ema20_val) / ema20_val * 100):+.2f}% จากราคา" if ema20_val else None,
        delta_color="off",
    )
    t2.metric(
        "EMA 50",
        fmt_num(ema50_val, prefix="$"),
        delta=f"{((current_price - ema50_val) / ema50_val * 100):+.2f}% จากราคา" if ema50_val else None,
        delta_color="off",
    )
    t3.metric(
        "EMA 200",
        fmt_num(ema200_val, prefix="$"),
        delta=f"{((current_price - ema200_val) / ema200_val * 100):+.2f}% จากราคา" if ema200_val else None,
        delta_color="off",
    )
    t4.metric("RSI (14)", fmt_num(rsi_val), delta=rsi_status, delta_color="off")
    t5.metric("MACD", fmt_num(macd_val), delta=macd_status, delta_color="off")
    t6.metric("Volume ล่าสุด", format_volume_short(vol_val))

    trend_label = classify_ema_trend(current_price, ema20_val, ema50_val, ema200_val)
    if trend_label == "ขาขึ้นแข็งแกร่ง":
        st.success("แนวโน้ม EMA: ขาขึ้นแข็งแกร่ง (ราคา > EMA20 > EMA50 > EMA200)")
    elif trend_label == "ขาลงชัดเจน":
        st.error("แนวโน้ม EMA: ขาลงชัดเจน (ราคา < EMA20 < EMA50 < EMA200)")
    elif "ขาขึ้น" in trend_label:
        st.info(f"แนวโน้ม EMA: {trend_label} (ราคาอยู่เหนือ EMA200)")
    else:
        st.warning(f"แนวโน้ม EMA: {trend_label} (ราคาอยู่ต่ำกว่า EMA200)")

    st.divider()

    # --- AI Stock Analysis (Gemini) ---
    ai_head_col, ai_btn_col = st.columns([3, 1.3])
    with ai_head_col:
        st.subheader(f"🤖 AI วิเคราะห์หุ้น {active_symbol} (Gemini)")
        st.caption(
            f"รวบรวมข้อมูลราคา, EMA/RSI/MACD, งบการเงินหลัก และข่าวล่าสุด 5 ข่าว ส่งให้โมเดล `{DEFAULT_GEMINI_MODEL}` สรุปเป็นภาษาไทย"
        )
    with ai_btn_col:
        st.write("")
        run_ai_clicked = st.button(
            "✨ ให้ AI สรุปวิเคราะห์หุ้นนี้",
            type="primary",
            width="stretch",
            key=f"run_ai_btn_{active_symbol}",
        )

    if "ai_analyses" not in st.session_state:
        st.session_state["ai_analyses"] = {}

    if run_ai_clicked:
        if not resolved_api_key:
            st.warning(
                "กรุณากรอก **Gemini API Key** ในช่องด้านซ้าย (Sidebar) หรือตั้งค่าผ่าน `st.secrets['GEMINI_API_KEY']` / "
                "Environment Variable `GEMINI_API_KEY` ก่อนกดวิเคราะห์ครับ"
            )
        else:
            with st.spinner(f"🤖 Gemini ({DEFAULT_GEMINI_MODEL}) กำลังวิเคราะห์ข้อมูลหุ้น {active_symbol} ..."):
                try:
                    ai_report = analyze_stock_with_gemini(
                        api_key=resolved_api_key,
                        bundle=bundle,
                        model=DEFAULT_GEMINI_MODEL,
                    )
                    st.session_state["ai_analyses"][active_symbol] = {
                        "report": ai_report,
                        "fetched_at": fetched_at,
                        "model": DEFAULT_GEMINI_MODEL,
                    }
                except Exception as exc:
                    st.error(f"ไม่สามารถเรียกใช้งาน Gemini AI ได้: {exc}")

    saved_ai = st.session_state["ai_analyses"].get(active_symbol)
    if saved_ai:
        with st.container(border=True):
            st.caption(f"วิเคราะห์ด้วยโมเดล `{saved_ai['model']}` | อ้างอิงข้อมูล ณ {saved_ai['fetched_at']}")
            st.markdown(saved_ai["report"])
            st.warning(
                "⚠️ หมายเหตุ: บทวิเคราะห์นี้สร้างโดย AI จากข้อมูลตลาดและข่าวสารสาธารณะเพื่อประกอบการศึกษาเท่านั้น "
                "ไม่ใช่คำแนะนำการลงทุน (Not Financial Advice)"
            )
    else:
        st.info(
            "กดปุ่ม **✨ ให้ AI สรุปวิเคราะห์หุ้นนี้** ด้านขวาบน เพื่อให้ Gemini ช่วยสรุปแนวโน้มเทคนิค, "
            "จุดแข็ง/จุดเสี่ยงจากงบการเงิน, ประเด็นข่าวล่าสุด และข้อควรระวัง"
        )

    with st.expander("ดูชุดข้อมูลสรุปที่จะส่งให้ AI วิเคราะห์"):
        st.code(build_stock_ai_context(bundle), language="text")

    st.divider()

    # --- Analyst Price Target & Next Earnings Date ---
    col_target, col_earnings = st.columns([3, 2])

    with col_target:
        st.subheader("🎯 เป้าหมายราคานักวิเคราะห์ (Analyst Price Target)")
        t_low = analyst_targets.get("low")
        t_mean = analyst_targets.get("mean")
        t_high = analyst_targets.get("high")
        num_analysts = analyst_targets.get("num_analysts")
        rec_key = analyst_targets.get("recommendation")

        if any(v is not None for v in (t_low, t_mean, t_high)):
            upside_low = ((t_low - current_price) / current_price * 100.0) if (t_low and current_price) else None
            upside_mean = ((t_mean - current_price) / current_price * 100.0) if (t_mean and current_price) else None
            upside_high = ((t_high - current_price) / current_price * 100.0) if (t_high and current_price) else None

            pt1, pt2, pt3 = st.columns(3)
            pt1.metric(
                "Target Low",
                fmt_num(t_low, prefix="$"),
                delta=f"{upside_low:+.1f}% จากราคาปัจจุบัน" if upside_low is not None else None,
            )
            pt2.metric(
                "Target Mean",
                fmt_num(t_mean, prefix="$"),
                delta=f"{upside_mean:+.1f}% จากราคาปัจจุบัน" if upside_mean is not None else None,
            )
            pt3.metric(
                "Target High",
                fmt_num(t_high, prefix="$"),
                delta=f"{upside_high:+.1f}% จากราคาปัจจุบัน" if upside_high is not None else None,
            )

            st.plotly_chart(
                build_price_target_chart(current_price, t_low, t_mean, t_high),
                width="stretch",
                theme=None,
            )

            meta_parts: list[str] = []
            if num_analysts:
                meta_parts.append(f"จำนวนนักวิเคราะห์: **{num_analysts} ราย**")
            if rec_key:
                meta_parts.append(f"คำแนะนำเฉลี่ย: **{str(rec_key).replace('_', ' ').upper()}**")
            if meta_parts:
                st.caption(" | ".join(meta_parts))
        else:
            st.info(f"ไม่มีข้อมูล Analyst Price Target สำหรับ `{active_symbol}` (เช่น ETF หรือหุ้นที่ยังไม่มีนักวิเคราะห์ประเมิน)")

    with col_earnings:
        st.subheader("📅 วันประกาศงบถัดไป (Next Earnings)")
        e_date = next_earnings.get("date_str")
        e_days = next_earnings.get("days_until")
        eps_est = next_earnings.get("eps_estimate")
        rev_est = next_earnings.get("rev_estimate")

        if e_date:
            if isinstance(e_days, int):
                countdown = f"อีก {e_days} วัน" if e_days > 0 else ("วันนี้!" if e_days == 0 else f"ผ่านมาแล้ว {abs(e_days)} วัน")
            else:
                countdown = None

            st.metric("วันประกาศงบถัดไป", e_date, delta=countdown, delta_color="off")

            ec1, ec2 = st.columns(2)
            ec1.metric("คาดการณ์ EPS เฉลี่ย", fmt_num(eps_est, prefix="$"))
            ec2.metric("คาดการณ์รายได้เฉลี่ย", fmt_large_usd(rev_est))
        else:
            st.info(f"ไม่มีกำหนดการประกาศงบสำหรับ `{active_symbol}` (เช่น ETF หรือยังไม่ได้ประกาศวัน)")

    st.divider()

    # --- Latest 5 News ---
    st.subheader(f"📰 ข่าวล่าสุดของ {active_symbol} (5 ข่าวล่าสุด)")
    if latest_news:
        for item in latest_news[:5]:
            title_safe = html.escape(item["title"])
            pub_safe = html.escape(item["publisher"])
            time_safe = html.escape(item["published_str"])
            summary_raw = item.get("summary") or ""
            if len(summary_raw) > 220:
                summary_raw = summary_raw[:217].rstrip() + "..."
            summary_safe = html.escape(summary_raw)
            url = item.get("url") or ""

            if url:
                title_html = f'<a class="news-title" href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{title_safe} ↗</a>'
            else:
                title_html = f'<span class="news-title">{title_safe}</span>'

            meta_line = f"{pub_safe}  •  {time_safe}" if time_safe else pub_safe
            summary_html = f'<div class="news-summary">{summary_safe}</div>' if summary_safe else ""

            st.markdown(
                f"""
                <div class="news-card">
                    <div>{title_html}</div>
                    <div class="news-meta">{meta_line}</div>
                    {summary_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info(f"ไม่พบข่าวล่าสุดสำหรับ `{active_symbol}` ในขณะนี้")

    with st.expander("ดูตารางข้อมูลราคาและอินดิเคเตอร์ล่าสุด (20 แท่งล่าสุด)"):
        recent_table = chart_df[
            ["Open", "High", "Low", "Close", "Volume", "EMA20", "EMA50", "EMA200", "RSI", "MACD", "MACD_Signal"]
        ].tail(20).sort_index(ascending=False)
        st.dataframe(
            recent_table.style.format(
                {
                    "Open": "${:,.2f}",
                    "High": "${:,.2f}",
                    "Low": "${:,.2f}",
                    "Close": "${:,.2f}",
                    "Volume": format_volume_short,
                    "EMA20": "${:,.2f}",
                    "EMA50": "${:,.2f}",
                    "EMA200": "${:,.2f}",
                    "RSI": "{:,.2f}",
                    "MACD": "{:,.3f}",
                    "MACD_Signal": "{:,.3f}",
                },
                na_rep="N/A",
            ),
            width="stretch",
        )


# ================= TAB 2: FINANCIALS =================
with tab_fin:
    fin_mode = st.radio(
        "เลือกช่วงงบการเงิน",
        options=["รายปี (Annual)", "รายไตรมาส (Quarterly)"],
        horizontal=True,
    )
    fin_df = annual_fin if fin_mode == "รายปี (Annual)" else quarterly_fin

    if fin_df is None or fin_df.empty:
        st.warning(f"ไม่พบข้อมูลงบการเงินสำหรับ `{active_symbol}` (อาจเป็น ETF หรือกองทุนที่ไม่มีงบการเงินบริษัท)")
    else:
        rev_latest, rev_prev = latest_non_null(fin_df["Revenue"])
        ni_latest, ni_prev = latest_non_null(fin_df["Net Income"])
        eps_latest, eps_prev = latest_non_null(fin_df["EPS"])
        pe_latest, _ = latest_non_null(fin_df["P/E"])
        fcf_latest, fcf_prev = latest_non_null(fin_df["Free Cash Flow"])
        de_latest, de_prev = latest_non_null(fin_df["Debt / Equity"])

        f1, f2, f3, f4, f5, f6 = st.columns(6)
        f1.metric("รายได้ล่าสุด (Revenue)", fmt_large_usd(rev_latest), delta=calc_pct_change(rev_latest, rev_prev))
        f2.metric("กำไรสุทธิ (Net Income)", fmt_large_usd(ni_latest), delta=calc_pct_change(ni_latest, ni_prev))
        f3.metric("EPS ล่าสุด", fmt_num(eps_latest, prefix="$"), delta=calc_pct_change(eps_latest, eps_prev))
        f4.metric(
            "P/E ล่าสุด",
            fmt_num(info.get("trailingPE") or pe_latest, suffix="x"),
            delta=f"งวดล่าสุด: {fmt_num(pe_latest, suffix='x')}" if pe_latest else None,
            delta_color="off",
        )
        f5.metric("กระแสเงินสดอิสระ (FCF)", fmt_large_usd(fcf_latest), delta=calc_pct_change(fcf_latest, fcf_prev))
        f6.metric(
            "หนี้สินต่อทุน (D/E)",
            fmt_num(de_latest, suffix="x"),
            delta=f"{(de_latest - de_prev):+.2f}x" if (de_latest is not None and de_prev is not None) else None,
            delta_color="inverse",
        )

        st.divider()

        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.plotly_chart(build_revenue_net_income_chart(fin_df), width="stretch", theme=None)
        with row1_col2:
            st.plotly_chart(build_eps_pe_chart(fin_df), width="stretch", theme=None)

        row2_col1, row2_col2 = st.columns(2)
        with row2_col1:
            st.plotly_chart(build_fcf_chart(fin_df), width="stretch", theme=None)
        with row2_col2:
            st.plotly_chart(build_de_chart(fin_df), width="stretch", theme=None)

        st.subheader("ตารางสรุปงบการเงินย้อนหลัง")
        display_df = pd.DataFrame(
            {
                "งวดบัญชี": fin_df["Period"],
                "รายได้ (Revenue)": fin_df["Revenue"].map(fmt_large_usd),
                "กำไรสุทธิ (Net Income)": fin_df["Net Income"].map(fmt_large_usd),
                "Net Margin (%)": fin_df["Net Margin (%)"].map(lambda x: fmt_num(x, suffix="%")),
                "EPS ($)": fin_df["EPS"].map(lambda x: fmt_num(x, prefix="$")),
                "P/E (เท่า)": fin_df["P/E"].map(lambda x: fmt_num(x, suffix="x")),
                "กระแสเงินสดอิสระ (FCF)": fin_df["Free Cash Flow"].map(fmt_large_usd),
                "หนี้สินต่อทุน (D/E)": fin_df["Debt / Equity"].map(lambda x: fmt_num(x, suffix="x")),
            }
        ).iloc[::-1].reset_index(drop=True)

        st.dataframe(display_df, width="stretch", hide_index=True)

        st.caption(
            "หมายเหตุ: P/E ย้อนหลังคำนวณจากราคาปิด ณ วันสิ้นงวดบัญชีหารด้วย EPS (หรือ TTM EPS สำหรับงบรายไตรมาส) "
            "และหนี้สินต่อทุน (D/E) คำนวณจาก Total Debt / Stockholders Equity"
        )

        export_fin_df = fin_df.drop(columns=["Close_At_Period"], errors="ignore")
        fin_suffix = "annual" if fin_mode.startswith("รายปี") else "quarterly"
        render_export_buttons(
            export_fin_df,
            filename_base=f"{active_symbol}_financials_{fin_suffix}",
            sheet_name=f"{active_symbol}_{fin_suffix}",
            key_prefix=f"dl_fin_{active_symbol}_{fin_suffix}",
        )


# ================= TAB 3: WATCHLIST SCANNER =================
with tab_scanner:
    st.subheader("🔎 Watchlist Scanner — สแกนหุ้นในลิสต์ประจำทั้งหมด")

    sc_col1, sc_col2 = st.columns([4, 1])
    with sc_col1:
        wl_input = st.text_input(
            "รายชื่อหุ้นที่ต้องการสแกน (คั่นด้วยเครื่องหมายจุลภาค)",
            value=st.session_state["watchlist_text"],
            key="scanner_input",
        )
        st.session_state["watchlist_text"] = wl_input
    with sc_col2:
        st.write("")
        st.write("")
        if st.button("🔄 สแกนใหม่", width="stretch", key="rescan_btn"):
            fetch_watchlist_scan.clear()
            st.rerun()

    scan_symbols = tuple(s.strip().upper() for s in wl_input.split(",") if s.strip())

    if not scan_symbols:
        st.info("กรุณาระบุชื่อย่อหุ้นอย่างน้อย 1 ตัว เช่น NVDA, RKLB, ONDS, QQQ, IREN, EOSE")
    else:
        with st.spinner("กำลังสแกนหุ้นทั้งหมดใน Watchlist ..."):
            scan_df = fetch_watchlist_scan(scan_symbols)

        valid_df = scan_df[scan_df["Error"].isna()].copy() if "Error" in scan_df.columns else scan_df.copy()
        err_df = scan_df[scan_df["Error"].notna()].copy() if "Error" in scan_df.columns else pd.DataFrame()

        if not valid_df.empty:
            up_count = int((valid_df["%Change"] > 0).sum())
            down_count = int((valid_df["%Change"] < 0).sum())
            bull_ema_count = int(valid_df["แนวโน้ม EMA"].str.contains("ขาขึ้น", na=False).sum())
            extreme_rsi_count = int(((valid_df["RSI (14)"] >= 70) | (valid_df["RSI (14)"] <= 30)).sum())

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("จำนวนหุ้นในลิสต์", f"{len(valid_df)} ตัว")
            s2.metric("บวก / ลบ วันนี้", f"{up_count} / {down_count}")
            s3.metric("แนวโน้มขาขึ้น (EMA)", f"{bull_ema_count} / {len(valid_df)}")
            s4.metric("RSI โซนสุดโต่ง (>=70 / <=30)", f"{extreme_rsi_count} ตัว")

            table_cols = [
                "Ticker",
                "ราคา ($)",
                "%Change",
                "Volume",
                "RSI (14)",
                "แนวโน้ม EMA",
                "52W High ($)",
                "% จาก 52W High",
            ]
            view_df = valid_df[table_cols].reset_index(drop=True)

            styled_scan = (
                view_df.style.format(
                    {
                        "ราคา ($)": "${:,.2f}",
                        "%Change": "{:+.2f}%",
                        "Volume": format_volume_short,
                        "RSI (14)": "{:.1f}",
                        "52W High ($)": "${:,.2f}",
                        "% จาก 52W High": "{:+.2f}%",
                    },
                    na_rep="N/A",
                )
                .map(_style_pct_change, subset=["%Change"])
                .map(_style_rsi, subset=["RSI (14)"])
                .map(_style_ema_trend, subset=["แนวโน้ม EMA"])
                .map(_style_drawdown, subset=["% จาก 52W High"])
            )

            st.dataframe(styled_scan, width="stretch", hide_index=True)

            st.caption(
                "คำอธิบายสี: "
                "%Change (เขียว=บวก, แดง=ลบ) | "
                "RSI (แดง >=70 Overbought, เขียว <=30 Oversold) | "
                "% จาก 52W High (เขียวใกล้จุดสูงสุดภายใน -5%, เหลือง -5% ถึง -15%, แดงต่ำกว่า -15%)"
            )

            # Quick buttons to jump directly to any scanned stock
            st.caption("คลิกเลือกหุ้นเพื่อดูกราฟและข้อมูลเชิงลึก:")
            jump_cols = st.columns(min(6, len(view_df)))
            for idx, sym in enumerate(view_df["Ticker"].tolist()):
                if jump_cols[idx % len(jump_cols)].button(f"📈 {sym}", width="stretch", key=f"jump_{sym}"):
                    st.session_state["ticker"] = sym
                    st.rerun()

        if not err_df.empty:
            failed_list = ", ".join(f"{r['Ticker']} ({r['Error']})" for _, r in err_df.iterrows())
            st.warning(f"ไม่สามารถดึงข้อมูลบางตัวได้: {failed_list}")


# ================= TAB 4: PORTFOLIO & RISK =================
with tab_portfolio:
    # ---------- PART 1: PORTFOLIO TRACKER ----------
    st.subheader("💼 Portfolio Tracker — ติดตามพอร์ตการลงทุน")
    st.caption(f"บันทึกข้อมูลอัตโนมัติลงไฟล์: `{PORTFOLIO_CSV_PATH}`")

    holdings_df = load_portfolio()

    form_col, del_col = st.columns([3, 1])
    with form_col:
        with st.form("add_holding_form", clear_on_submit=True):
            st.markdown("**เพิ่ม / อัปเดตรายการหุ้นที่ถือ**")
            fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1.3, 1.3])
            p_ticker = fc1.text_input("Ticker", placeholder="เช่น NVDA, QQQ").strip().upper()
            p_shares = fc2.number_input("จำนวนหุ้น", min_value=0.0001, value=10.0, step=1.0, format="%.4f")
            p_cost = fc3.number_input("ต้นทุนเฉลี่ย ($)", min_value=0.0, value=100.0, step=1.0, format="%.2f")
            p_mode = fc4.selectbox("หากมีหุ้นนี้อยู่แล้ว", options=["รวมเฉลี่ยต้นทุน (DCA)", "แทนที่ค่าเดิม"])
            submitted = st.form_submit_button("💾 บันทึกลงพอร์ต", type="primary", width="stretch")

            if submitted:
                if not p_ticker:
                    st.error("กรุณาระบุชื่อย่อหุ้น (Ticker)")
                else:
                    upsert_holding(
                        holdings_df,
                        ticker=p_ticker,
                        shares=float(p_shares),
                        avg_cost=float(p_cost),
                        merge_dca=(p_mode == "รวมเฉลี่ยต้นทุน (DCA)"),
                    )
                    st.toast(f"บันทึก {p_ticker} ลง portfolio.csv แล้ว", icon="💾")
                    st.rerun()

    with del_col:
        st.markdown("**จัดการรายการ**")
        if not holdings_df.empty:
            del_ticker = st.selectbox(
                "เลือกหุ้นที่ต้องการลบ",
                options=holdings_df["Ticker"].tolist(),
                key="delete_holding_select",
            )
            if st.button("🗑️ ลบหุ้นที่เลือก", width="stretch", key="delete_holding_btn"):
                delete_holding(holdings_df, del_ticker)
                st.toast(f"ลบ {del_ticker} ออกจากพอร์ตแล้ว", icon="🗑️")
                st.rerun()
            if st.button("🔄 อัปเดตราคาพอร์ต", width="stretch", key="refresh_portfolio_btn"):
                fetch_portfolio_prices.clear()
                st.rerun()
        else:
            st.info("ยังไม่มีหุ้นในพอร์ต")

    portfolio_total_val = 0.0
    if holdings_df.empty:
        st.info("ยังไม่มีรายการหุ้นในพอร์ต กรุณาเพิ่มหุ้นที่ถือด้านบน ระบบจะดึงราคาล่าสุดและบันทึกไฟล์ `portfolio.csv` ให้อัตโนมัติ")
    else:
        with st.spinner("กำลังดึงราคาล่าสุดของหุ้นในพอร์ต ..."):
            price_map = fetch_portfolio_prices(tuple(holdings_df["Ticker"].tolist()))

        summary_df, totals = build_portfolio_summary(holdings_df, price_map)
        portfolio_total_val = totals["total_value"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("มูลค่าพอร์ตรวม (Total Value)", f"${totals['total_value']:,.2f}")
        k2.metric("เงินต้นรวม (Total Cost)", f"${totals['total_cost']:,.2f}")
        k3.metric(
            "กำไร / ขาดทุนรวม (Total P&L)",
            f"${totals['total_pnl']:+,.2f}",
            delta=f"{totals['total_pnl_pct']:+.2f}%",
        )
        k4.metric("จำนวนหุ้นในพอร์ต", f"{totals['count']} ตัว")

        styled_port = (
            summary_df.style.format(
                {
                    "จำนวนหุ้น": "{:,.4g}",
                    "ต้นทุนเฉลี่ย ($)": "${:,.2f}",
                    "ราคาล่าสุด ($)": "${:,.2f}",
                    "วันนี้ (%)": "{:+.2f}%",
                    "ต้นทุนรวม ($)": "${:,.2f}",
                    "มูลค่าปัจจุบัน ($)": "${:,.2f}",
                    "กำไร/ขาดทุน ($)": "${:+,.2f}",
                    "กำไร/ขาดทุน (%)": "{:+.2f}%",
                    "สัดส่วนพอร์ต (%)": "{:.2f}%",
                },
                na_rep="N/A",
            )
            .map(_style_pct_change, subset=["วันนี้ (%)", "กำไร/ขาดทุน ($)", "กำไร/ขาดทุน (%)"])
        )
        st.dataframe(styled_port, width="stretch", hide_index=True)

        pie_col, export_col = st.columns([3, 1])
        with pie_col:
            st.plotly_chart(build_portfolio_pie_chart(summary_df), width="stretch", theme=None)
        with export_col:
            st.write("")
            st.markdown("**ส่งออกข้อมูลพอร์ต**")
            port_csv_data = to_csv_bytes(summary_df)
            st.download_button(
                label="📥 ดาวน์โหลด CSV",
                data=port_csv_data,
                file_name="portfolio_summary.csv",
                mime="text/csv",
                width="stretch",
                key="dl_port_csv",
            )
            try:
                port_xlsx_data = to_excel_bytes(summary_df, sheet_name="Portfolio")
                st.download_button(
                    label="📊 ดาวน์โหลด Excel (.xlsx)",
                    data=port_xlsx_data,
                    file_name="portfolio_summary.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                    key="dl_port_xlsx",
                )
            except Exception:
                st.download_button(
                    label="📥 ดาวน์โหลด CSV (สำรอง)",
                    data=port_csv_data,
                    file_name="portfolio_summary_fallback.csv",
                    mime="text/csv",
                    width="stretch",
                    key="dl_port_xlsx_fallback",
                )
            st.caption("คลิกดูกราฟหุ้นในพอร์ต:")
            for sym in summary_df["Ticker"].tolist():
                if st.button(f"📈 วิเคราะห์ {sym}", width="stretch", key=f"port_jump_{sym}"):
                    st.session_state["ticker"] = sym
                    st.rerun()

    st.divider()

    # ---------- PART 2: POSITION SIZING & RISK/REWARD CALCULATOR ----------
    st.subheader("⚖️ Position Sizing & Risk/Reward Calculator")

    # Initialize session defaults for calculator
    if "calc_capital" not in st.session_state:
        st.session_state["calc_capital"] = round(portfolio_total_val, 2) if portfolio_total_val > 0 else 10000.0
    if "calc_risk_pct" not in st.session_state:
        st.session_state["calc_risk_pct"] = 2.0
    if "calc_entry" not in st.session_state:
        st.session_state["calc_entry"] = round(current_price, 2)
    if "calc_sl" not in st.session_state:
        st.session_state["calc_sl"] = round(current_price * 0.95, 2)
    if "calc_tp" not in st.session_state:
        st.session_state["calc_tp"] = round(current_price * 1.15, 2)

    helper_c1, helper_c2, _ = st.columns([1.8, 1.8, 2])
    if helper_c1.button(f"📌 ดึงราคา {active_symbol} (${current_price:,.2f})", width="stretch", key="sync_calc_price"):
        st.session_state["calc_entry"] = round(current_price, 2)
        st.session_state["calc_sl"] = round(current_price * 0.95, 2)
        st.session_state["calc_tp"] = round(current_price * 1.15, 2)
        st.rerun()
    if portfolio_total_val > 0:
        if helper_c2.button(
            f"💰 ใช้มูลค่าพอร์ต (${portfolio_total_val:,.2f})",
            width="stretch",
            key="sync_calc_capital",
        ):
            st.session_state["calc_capital"] = round(portfolio_total_val, 2)
            st.rerun()

    in1, in2, in3, in4, in5 = st.columns(5)
    capital = in1.number_input("เงินทุนพอร์ต ($)", min_value=1.0, step=500.0, format="%.2f", key="calc_capital")
    risk_pct = in2.number_input(
        "% ความเสี่ยงต่อไม้ (%)",
        min_value=0.1,
        max_value=100.0,
        step=0.25,
        format="%.2f",
        key="calc_risk_pct",
    )
    entry_price = in3.number_input("ราคาเข้าซื้อ Entry ($)", min_value=0.01, step=1.0, format="%.2f", key="calc_entry")
    stop_loss = in4.number_input("Stop Loss ($)", min_value=0.01, step=1.0, format="%.2f", key="calc_sl")
    take_profit = in5.number_input("Take Profit ($)", min_value=0.01, step=1.0, format="%.2f", key="calc_tp")

    if abs(entry_price - stop_loss) < 1e-9:
        st.error("ราคา Entry และ Stop Loss ต้องไม่เท่ากัน กรุณาปรับราคา Stop Loss")
    else:
        is_long = entry_price > stop_loss
        direction_label = "Long (ซื้อขาขึ้น)" if is_long else "Short (ขายขาลง)"
        risk_per_share = abs(entry_price - stop_loss)
        reward_per_share = (take_profit - entry_price) if is_long else (entry_price - take_profit)

        max_risk_usd = capital * (risk_pct / 100.0)
        exact_shares = max_risk_usd / risk_per_share
        whole_shares = math.floor(exact_shares)
        position_value = exact_shares * entry_price
        whole_pos_value = whole_shares * entry_price
        position_pct = (position_value / capital * 100.0) if capital > 0 else 0.0
        sl_pct = (risk_per_share / entry_price * 100.0) if entry_price > 0 else 0.0
        tp_pct = (reward_per_share / entry_price * 100.0) if entry_price > 0 else 0.0

        rr_ratio = reward_per_share / risk_per_share if risk_per_share > 0 else 0.0
        potential_reward_usd = exact_shares * reward_per_share

        if reward_per_share <= 0:
            st.warning(
                f"ทิศทางปัจจุบันคือ **{direction_label}** แต่ราคา Take Profit (${take_profit:,.2f}) "
                f"ไม่ได้อยู่ในฝั่งทำกำไร กรุณาตรวจสอบราคา Take Profit อีกครั้ง"
            )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric(
            "จำนวนหุ้นที่ควรซื้อ",
            f"{whole_shares:,} หุ้น",
            delta=f"คำนวณละเอียด: {exact_shares:,.2f} หุ้น",
            delta_color="off",
        )
        r2.metric(
            "มูลค่าที่ใช้ซื้อ (Position Size)",
            f"${position_value:,.2f}",
            delta=f"{position_pct:.1f}% ของพอร์ต (เต็มหุ้น: ${whole_pos_value:,.2f})",
            delta_color="off",
        )
        r3.metric(
            "ขาดทุนสูงสุด (Max Risk)",
            f"-${max_risk_usd:,.2f}",
            delta=f"-${risk_per_share:,.2f}/หุ้น (-{sl_pct:.2f}%)",
            delta_color="inverse",
        )
        r4.metric(
            "Risk : Reward Ratio",
            f"1 : {rr_ratio:.2f}" if reward_per_share > 0 else "N/A",
            delta=f"กำไรเป้าหมาย +${potential_reward_usd:,.2f} (+{tp_pct:.2f}%)" if reward_per_share > 0 else None,
        )

        if position_value > capital:
            cash_max_shares = math.floor(capital / entry_price)
            cash_actual_risk = cash_max_shares * risk_per_share
            st.warning(
                f"มูลค่าที่ใช้ซื้อ (${position_value:,.2f}) สูงกว่าเงินทุนพอร์ต (${capital:,.2f}) เนื่องจากระยะ Stop Loss แคบ ({sl_pct:.2f}%) "
                f"— หากไม่ใช้มาร์จิ้น จะซื้อได้สูงสุด **{cash_max_shares:,} หุ้น** (ขาดทุนจริงเมื่อถึง SL: **-${cash_actual_risk:,.2f}**)"
            )

        if reward_per_share > 0:
            if rr_ratio >= 2.0:
                st.success(f"แผนเทรด {direction_label}: Risk:Reward = **1 : {rr_ratio:.2f}** (คุ้มค่ามาก — เกณฑ์มาตรฐาน >= 1:2)")
            elif rr_ratio >= 1.5:
                st.info(f"แผนเทรด {direction_label}: Risk:Reward = **1 : {rr_ratio:.2f}** (พอใช้ได้)")
            else:
                st.warning(f"แผนเทรด {direction_label}: Risk:Reward = **1 : {rr_ratio:.2f}** (ผลตอบแทนค่อนข้างน้อยเมื่อเทียบความเสี่ยง)")

            st.plotly_chart(
                build_risk_reward_chart(entry_price, stop_loss, take_profit),
                width="stretch",
                theme=None,
            )


# ================= TAB 5: BACKTESTER =================
with tab_backtest:
    st.subheader(f"🧪 ทดสอบกลยุทธ์ย้อนหลัง (Backtester) — {active_symbol}")
    st.caption(
        "จำลองการเทรดแบบ Long-only (ลงทุนเต็มพอร์ตต่อไม้เมื่อเกิดสัญญาณซื้อ และขายออกทั้งหมดเมื่อเกิดสัญญาณขาย โดยหักค่าธรรมเนียมทั้งขาซื้อและขาขาย)"
    )

    bc1, bc2, bc3, bc4 = st.columns([1.8, 1.0, 1.2, 1.0])
    strategy_choice = bc1.selectbox(
        "เลือกกลยุทธ์ (Strategy)",
        options=["EMA Crossover", "RSI Mean Reversion", "MACD Crossover"],
        key="bt_strategy",
    )
    bt_period = bc2.selectbox(
        "ช่วงเวลาทดสอบ",
        options=list(BACKTEST_PERIOD_MAP.keys()),
        index=2,  # 2Y
        key="bt_period",
    )
    bt_capital = bc3.number_input(
        "เงินทุนเริ่มต้น ($)",
        min_value=100.0,
        value=10000.0,
        step=1000.0,
        format="%.2f",
        key="bt_capital",
    )
    bt_fee = bc4.number_input(
        "ค่าธรรมเนียมต่อขา (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.10,
        step=0.05,
        format="%.2f",
        key="bt_fee",
    )

    # Strategy-specific parameter inputs
    bt_params: dict[str, float | int] = {}
    if strategy_choice == "EMA Crossover":
        p1, p2, _ = st.columns([1.2, 1.2, 2.6])
        fast_ema = p1.number_input("Fast EMA (วัน)", min_value=2, max_value=150, value=20, step=1, key="bt_ema_fast")
        slow_ema = p2.number_input("Slow EMA (วัน)", min_value=5, max_value=300, value=50, step=1, key="bt_ema_slow")
        bt_params = {"fast": int(fast_ema), "slow": int(slow_ema)}
    elif strategy_choice == "RSI Mean Reversion":
        p1, p2, p3, _ = st.columns([1.0, 1.2, 1.2, 1.6])
        rsi_len = p1.number_input("RSI Period", min_value=2, max_value=50, value=14, step=1, key="bt_rsi_len")
        rsi_buy = p2.number_input("Buy Threshold (ซื้อเมื่อ RSI <=)", min_value=5, max_value=49, value=30, step=1, key="bt_rsi_buy")
        rsi_sell = p3.number_input("Sell Threshold (ขายเมื่อ RSI >=)", min_value=51, max_value=95, value=70, step=1, key="bt_rsi_sell")
        bt_params = {"rsi_period": int(rsi_len), "buy_threshold": float(rsi_buy), "sell_threshold": float(rsi_sell)}
    else:
        p1, p2, p3, _ = st.columns([1.0, 1.0, 1.0, 2.0])
        m_fast = p1.number_input("MACD Fast", min_value=2, max_value=50, value=12, step=1, key="bt_macd_fast")
        m_slow = p2.number_input("MACD Slow", min_value=5, max_value=100, value=26, step=1, key="bt_macd_slow")
        m_sig = p3.number_input("Signal", min_value=2, max_value=50, value=9, step=1, key="bt_macd_sig")
        bt_params = {"macd_fast": int(m_fast), "macd_slow": int(m_slow), "macd_signal": int(m_sig)}

    try:
        with st.spinner(f"กำลังจำลองกลยุทธ์ {strategy_choice} สำหรับ {active_symbol} ..."):
            bt_hist_df, bt_bars = fetch_backtest_history(active_symbol, period_key=bt_period)
            bt_res = run_backtest(
                full_df=bt_hist_df,
                display_bars=bt_bars,
                strategy=strategy_choice,
                initial_capital=float(bt_capital),
                fee_pct=float(bt_fee),
                params=bt_params,
            )

        bt_df = bt_res["bt_df"]
        trade_log = bt_res["trade_log"]
        bm = bt_res["metrics"]
        ind_meta = bt_res["indicator_meta"]

        st.caption(
            f"ช่วงข้อมูลที่ทดสอบ: **{bm['start_date']}** ถึง **{bm['end_date']}** ({len(bt_df):,} วันทำการ)"
        )

        # 5 Summary Metric Cards
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Total Return (%)",
            f"{bm['total_return_pct']:+.2f}%",
            delta=f"${bm['final_equity']:,.2f} (vs B&H {bm['alpha_pct']:+.2f}%)",
        )
        k2.metric(
            "Buy & Hold Return (%)",
            f"{bm['bh_return_pct']:+.2f}%",
            delta=f"ปลายงวด ${bm['bh_final']:,.2f}",
            delta_color="off",
        )
        k3.metric(
            "Max Drawdown (%)",
            f"{bm['max_drawdown_pct']:.2f}%",
            delta=f"B&H DD: {bm['bh_max_drawdown_pct']:.2f}%",
            delta_color="off",
        )
        win_rate_display = f"{bm['win_rate_pct']:.1f}%" if bm["win_rate_pct"] is not None else "N/A"
        if bm["closed_trades"] > 0:
            win_count = int((trade_log.loc[trade_log["สถานะ"] == "ปิดแล้ว", "กำไร/ขาดทุน ($)"] > 0).sum())
            win_delta = f"ชนะ {win_count}/{bm['closed_trades']} ไม้ที่ปิดแล้ว"
        elif bm["total_trades"] > 0:
            win_delta = "กำลังถืออยู่ (ยังไม่ปิดไม้)"
        else:
            win_delta = "ยังไม่มีการเทรด"
        k4.metric("Win Rate (%)", win_rate_display, delta=win_delta, delta_color="off")

        trade_delta = (
            f"ปิดแล้ว {bm['closed_trades']} | ถืออยู่ 1"
            if bm["has_open_position"]
            else f"ปิดครบ {bm['closed_trades']} ไม้"
        )
        k5.metric("จำนวนครั้งที่เทรด", f"{bm['total_trades']} ครั้ง", delta=trade_delta, delta_color="off")

        # Equity Curve Chart
        st.plotly_chart(
            build_equity_curve_chart(bt_df, active_symbol, strategy_choice, float(bt_capital)),
            width="stretch",
            theme=None,
        )

        # Price + Buy/Sell Signal Markers Chart
        st.plotly_chart(
            build_backtest_signals_chart(bt_df, active_symbol, ind_meta),
            width="stretch",
            theme=None,
        )

        # Trade Log Table
        st.subheader("📋 ตารางประวัติการเทรด (Trade Log)")
        if trade_log.empty:
            st.info("ไม่พบสัญญาณซื้อ/ขายในช่วงเวลาและพารามิเตอร์ที่เลือก ลองปรับค่าพารามิเตอร์หรือขยายช่วงเวลาทดสอบครับ")
        else:
            styled_trades = (
                trade_log.style.format(
                    {
                        "ราคาซื้อ ($)": "${:,.2f}",
                        "ราคาขาย ($)": "${:,.2f}",
                        "จำนวนหุ้น": "{:,.4f}",
                        "ค่าธรรมเนียม ($)": "${:,.2f}",
                        "กำไร/ขาดทุน ($)": "${:+,.2f}",
                        "ผลตอบแทน (%)": "{:+.2f}%",
                    },
                    na_rep="N/A",
                )
                .map(_style_pct_change, subset=["กำไร/ขาดทุน ($)", "ผลตอบแทน (%)"])
            )
            st.dataframe(styled_trades, width="stretch", hide_index=True)

            bt_base = f"{active_symbol}_{strategy_choice.lower().replace(' ', '_')}_tradelog"
            render_export_buttons(
                trade_log,
                filename_base=bt_base,
                sheet_name="TradeLog",
                key_prefix=f"dl_bt_{active_symbol}",
            )
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error(f"เกิดข้อผิดพลาดระหว่างจำลองกลยุทธ์: {exc}")


# ================= TAB 6: CORRELATION & MONTE CARLO =================
with tab_quant:
    # ---------- PART 1: CORRELATION HEATMAP ----------
    st.subheader("🔥 Correlation Heatmap — วิเคราะห์ความสัมพันธ์และความเสี่ยงกระจุกตัว (ย้อนหลัง 1 ปี)")

    corr_source = st.radio(
        "เลือกชุดหุ้นที่ต้องการวิเคราะห์",
        options=["Watchlist ประจำ", "พอร์ตปัจจุบัน (portfolio.csv)"],
        horizontal=True,
        key="corr_source_radio",
    )

    quant_holdings = load_portfolio()
    if corr_source == "Watchlist ประจำ":
        corr_tickers = tuple(
            s.strip().upper()
            for s in st.session_state.get("watchlist_text", ", ".join(DEFAULT_WATCHLIST)).split(",")
            if s.strip()
        )
    else:
        corr_tickers = tuple(quant_holdings["Ticker"].tolist()) if not quant_holdings.empty else ()

    if len(corr_tickers) < 2:
        if corr_source == "พอร์ตปัจจุบัน (portfolio.csv)":
            st.info("พอร์ตปัจจุบันมีหุ้นน้อยกว่า 2 ตัว กรุณาเพิ่มหุ้นอย่างน้อย 2 ตัวในแท็บ 'พอร์ตและบริหารความเสี่ยง' หรือสลับไปดูจาก Watchlist ประจำครับ")
        else:
            st.info("กรุณามีหุ้นใน Watchlist อย่างน้อย 2 ตัวเพื่อคำนวณ Correlation Matrix")
    else:
        try:
            with st.spinner("กำลังดึงข้อมูลราคาปิดย้อนหลัง 1 ปีเพื่อคำนวณ Correlation ..."):
                close_mat_1y = fetch_close_matrix(corr_tickers, period="1y")
                corr_res = compute_correlation_analysis(close_mat_1y)

            hm_col, insight_col = st.columns([3, 2])
            with hm_col:
                st.plotly_chart(
                    build_correlation_heatmap(corr_res["corr_matrix"], source_label=corr_source),
                    width="stretch",
                    theme=None,
                )

            with insight_col:
                st.markdown("#### สรุปความสัมพันธ์และความเสี่ยงกระจุกตัว")
                c_m1, c_m2 = st.columns(2)
                c_m1.metric("ค่าเฉลี่ย Correlation", f"{corr_res['avg_corr']:+.2f}")
                c_m2.metric("จำนวนวันทำการที่เทียบ", f"{corr_res['num_days']} วัน")

                high_pairs = corr_res["high_risk_pairs"]
                if high_pairs:
                    lines = "\n".join(f"- **{p['pair']}** (`{p['corr']:+.2f}`)" for p in high_pairs[:6])
                    st.warning(
                        f"**คู่ที่เคลื่อนไหวตามกันสูง (เสี่ยงกระจุกตัว, Corr >= 0.70):**\n{lines}\n\n"
                        "หากตลาดปรับตัวลง หุ้นคู่เหล่านี้มีแนวโน้มลงพร้อมกัน ควรระวังการจัดสรรน้ำหนักพอร์ต"
                    )
                else:
                    highest = corr_res["highest_pair"]
                    if highest:
                        st.success(
                            f"ยังไม่พบคู่ที่มีความสัมพันธ์สูงมาก (>= 0.70) "
                            f"— คู่ที่เคลื่อนไหวตามกันมากที่สุดคือ **{highest['pair']}** (`{highest['corr']:+.2f}`)"
                        )

                mod_pairs = corr_res["moderate_pairs"]
                if mod_pairs:
                    mod_lines = ", ".join(f"**{p['pair']}** (`{p['corr']:+.2f}`)" for p in mod_pairs[:4])
                    st.info(f"**คู่ที่เคลื่อนไหวตามกันปานกลาง (0.50–0.69):** {mod_lines}")

                lowest = corr_res["lowest_pair"]
                if lowest:
                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div style="color:#8B949E; font-size:0.84rem;">คู่ที่ช่วยกระจายความเสี่ยงได้ดีที่สุด (Correlation ต่ำสุด)</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#26A69A; margin-top:4px;">
                                {html.escape(lowest['pair'])} ({lowest['corr']:+.2f})
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.caption(
                    "เกณฑ์อ่านค่า: ใกล้ **+1.00** = ขึ้น-ลงตามกันมาก (เสี่ยงกระจุกตัว) | "
                    "ใกล้ **0.00** = เคลื่อนไหวอิสระต่อกัน | "
                    "ติดลบ (**< 0**) = เคลื่อนไหวสวนทาง (ช่วยลดความผันผวนพอร์ต)"
                )
        except Exception as exc:
            st.warning(f"ไม่สามารถคำนวณ Correlation Heatmap ได้: {exc}")

    st.divider()

    # ---------- PART 2: MONTE CARLO SIMULATION (GBM) ----------
    st.subheader("🎲 Monte Carlo Simulation — จำลองเส้นทางอนาคต (Geometric Brownian Motion)")
    st.caption(
        "จำลองเส้นทางราคาในอนาคตจากค่าเฉลี่ยผลตอบแทนและความผันผวนในอดีต (Geometric Brownian Motion) เพื่อประเมินช่วงผลลัพธ์ที่เป็นไปได้และโอกาสขาดทุน"
    )

    if "mc_seed" not in st.session_state:
        st.session_state["mc_seed"] = 42

    mc_r1c1, mc_r1c2, mc_r1c3, mc_r1c4 = st.columns([1.6, 1.2, 1.0, 1.0])
    mc_mode = mc_r1c1.radio(
        "จำลองจาก",
        options=["หุ้นเดี่ยว (Single Stock)", "ทั้งพอร์ต (portfolio.csv)"],
        horizontal=True,
        key="mc_mode",
    )

    if mc_mode == "หุ้นเดี่ยว (Single Stock)":
        mc_ticker_options = list(dict.fromkeys([active_symbol] + DEFAULT_WATCHLIST))
        mc_symbol = mc_r1c2.selectbox("เลือกหุ้น", options=mc_ticker_options, index=0, key="mc_symbol")
    else:
        mc_r1c2.markdown("<div style='padding-top:28px; color:#90CAF9; font-weight:600;'>น้ำหนักตามมูลค่าพอร์ตปัจจุบัน</div>", unsafe_allow_html=True)
        mc_symbol = active_symbol

    mc_lookback = mc_r1c3.selectbox(
        "สถิติอ้างอิงย้อนหลัง",
        options=["1y", "2y", "3y", "5y"],
        index=1,  # 2y
        key="mc_lookback",
    )
    mc_r1c4.write("")
    if mc_r1c4.button("🎲 สุ่มจำลองใหม่", width="stretch", key="mc_reroll_btn"):
        st.session_state["mc_seed"] = int(st.session_state["mc_seed"]) + 1
        st.rerun()

    mc_c1, mc_c2, mc_c3 = st.columns([1.4, 1.4, 1.2])
    default_mc_cap = round(portfolio_total_val, 2) if (mc_mode == "ทั้งพอร์ต (portfolio.csv)" and portfolio_total_val > 0) else 10000.0
    mc_capital = mc_c1.number_input(
        "เงินทุนเริ่มต้น ($)",
        min_value=100.0,
        value=float(default_mc_cap),
        step=1000.0,
        format="%.2f",
        key=f"mc_cap_{mc_mode}",
    )
    mc_years = mc_c2.slider("ระยะเวลาจำลอง (ปี)", min_value=1, max_value=5, value=3, step=1, key="mc_years")
    mc_sims = mc_c3.selectbox(
        "จำนวนรอบจำลอง",
        options=[250, 500, 1000, 2000],
        index=2,  # 1,000
        key="mc_sims",
    )

    try:
        daily_ret_series: pd.Series | None = None
        target_label = mc_symbol

        if mc_mode == "หุ้นเดี่ยว (Single Stock)":
            with st.spinner(f"กำลังจำลอง Monte Carlo ({mc_sims:,} รอบ) สำหรับ {mc_symbol} ..."):
                mc_prices = fetch_close_matrix((mc_symbol,), period=mc_lookback)
                if mc_prices.empty or mc_symbol not in mc_prices.columns:
                    raise ValueError(f"ไม่พบข้อมูลราคาย้อนหลังของ {mc_symbol}")
                daily_ret_series = mc_prices[mc_symbol].pct_change().dropna()
        else:
            if quant_holdings.empty:
                st.info("ยังไม่มีหุ้นใน `portfolio.csv` กรุณาเพิ่มหุ้นในแท็บ 'พอร์ตและบริหารความเสี่ยง' ก่อนจำลองทั้งพอร์ต หรือสลับเป็นโหมด 'หุ้นเดี่ยว'")
            else:
                with st.spinner(f"กำลังจำลอง Monte Carlo ({mc_sims:,} รอบ) สำหรับทั้งพอร์ต ..."):
                    p_syms = tuple(quant_holdings["Ticker"].tolist())
                    mc_prices = fetch_close_matrix(p_syms, period=mc_lookback)
                    if mc_prices.empty:
                        raise ValueError("ไม่สามารถดึงข้อมูลราคาย้อนหลังของหุ้นในพอร์ตได้")

                    # Compute current market value weights for available tickers
                    latest_closes = mc_prices.iloc[-1]
                    weights_dict: dict[str, float] = {}
                    for _, h_row in quant_holdings.iterrows():
                        sym = str(h_row["Ticker"])
                        if sym in latest_closes.index and pd.notna(latest_closes[sym]):
                            weights_dict[sym] = float(h_row["Shares"]) * float(latest_closes[sym])

                    total_w = sum(weights_dict.values())
                    if total_w <= 0:
                        raise ValueError("ไม่สามารถคำนวณน้ำหนักพอร์ตได้")

                    norm_weights = pd.Series({k: v / total_w for k, v in weights_dict.items()})
                    ret_df = mc_prices[list(norm_weights.index)].pct_change().dropna()
                    daily_ret_series = (ret_df * norm_weights).sum(axis=1)
                    weight_desc = ", ".join(f"{k} {v * 100:.0f}%" for k, v in norm_weights.sort_values(ascending=False).items())
                    target_label = f"Portfolio ({len(norm_weights)} ตัว)"
                    st.caption(f"สัดส่วนน้ำหนักพอร์ตที่ใช้จำลอง: {weight_desc}")

        if daily_ret_series is not None:
            mc_res = run_monte_carlo_gbm(
                daily_returns=daily_ret_series,
                initial_capital=float(mc_capital),
                years=int(mc_years),
                num_simulations=int(mc_sims),
                seed=int(st.session_state["mc_seed"]),
            )
            mm = mc_res["metrics"]

            mc_k1, mc_k2, mc_k3, mc_k4, mc_k5 = st.columns(5)
            mc_k1.metric(
                "มูลค่าคาดหวัง P50 (ปานกลาง)",
                f"${mm['p50_final']:,.2f}",
                delta=f"{mm['p50_ret_pct']:+.1f}%",
            )
            mc_k2.metric(
                "กรณีแย่สุด P10 (10%)",
                f"${mm['p10_final']:,.2f}",
                delta=f"{mm['p10_ret_pct']:+.1f}%",
            )
            mc_k3.metric(
                "กรณีดีสุด P90 (90%)",
                f"${mm['p90_final']:,.2f}",
                delta=f"{mm['p90_ret_pct']:+.1f}%",
            )
            mc_k4.metric(
                "โอกาสขาดทุน (< เงินต้น)",
                f"{mm['prob_loss_pct']:.1f}%",
                delta=f"โอกาสโต >= 2 เท่า: {mm['prob_double_pct']:.1f}%",
                delta_color="off",
            )
            mc_k5.metric(
                "มูลค่าเฉลี่ย (Mean)",
                f"${mm['mean_final']:,.2f}",
                delta=f"Vol รายปี: {mm['ann_vol_pct']:.1f}%",
                delta_color="off",
            )

            st.plotly_chart(build_monte_carlo_chart(mc_res, target_label), width="stretch", theme=None)
            st.plotly_chart(build_monte_carlo_hist_chart(mc_res), width="stretch", theme=None)

            st.caption(
                f"อ้างอิงสถิติย้อนหลัง {mm['hist_days']:,} วันทำการ ({mc_lookback}) — "
                f"ผลตอบแทนเฉลี่ยทบต้นอ้างอิง: {mm['ann_return_pct']:+.1f}%/ปี, "
                f"ความผันผวนรายปี: {mm['ann_vol_pct']:.1f}% "
                "(หมายเหตุ: การจำลองทางสถิติเป็นการประมาณความน่าจะเป็นจากข้อมูลในอดีต ไม่ใช่การรับประกันผลตอบแทนในอนาคต)"
            )
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error(f"เกิดข้อผิดพลาดระหว่างจำลอง Monte Carlo: {exc}")


# ================= TAB 7: TRADING JOURNAL =================
with tab_journal:
    st.subheader("📓 บันทึกการเทรด (Trading Journal)")
    st.caption(f"บันทึกประวัติการซื้อ-ขายอัตโนมัติลงไฟล์: `{JOURNAL_CSV_PATH}`")

    journal_df = load_journal()

    with st.form("add_journal_form", clear_on_submit=True):
        st.markdown("**เพิ่มบันทึกการเทรดใหม่**")
        jr1c1, jr1c2, jr1c3, jr1c4, jr1c5 = st.columns([1.1, 1.0, 0.9, 1.0, 1.0])
        j_date = jr1c1.date_input("วันที่", value=date.today())
        j_ticker = jr1c2.text_input("Ticker", value=active_symbol, placeholder="เช่น NVDA, RKLB").strip().upper()
        j_side = jr1c3.selectbox("ฝั่ง (Buy / Sell)", options=["Buy", "Sell"])
        j_price = jr1c4.number_input("ราคา ($)", min_value=0.0001, value=round(current_price, 2), step=1.0, format="%.2f")
        j_shares = jr1c5.number_input("จำนวนหุ้น", min_value=0.0001, value=10.0, step=1.0, format="%.4f")

        jr2c1, jr2c2 = st.columns(2)
        j_reason = jr2c1.text_input(
            "เหตุผลในการเข้า/ออก",
            placeholder="เช่น ทะลุแนวต้าน EMA50 + Volume สูง / ถึงเป้า Take Profit",
        )
        j_emotion = jr2c2.text_input(
            "อารมณ์ / บทเรียนที่ได้",
            placeholder="เช่น ใจเย็นทำตามแผน / รีบไล่ราคาตอน FOMO ควรรอจังหวะย่อ",
        )

        j_submitted = st.form_submit_button("💾 บันทึกลง Trading Journal", type="primary", width="stretch")
        if j_submitted:
            if not j_ticker:
                st.error("กรุณาระบุชื่อย่อหุ้น (Ticker)")
            else:
                add_journal_entry(
                    journal_df,
                    trade_date=j_date,
                    ticker=j_ticker,
                    side=j_side,
                    price=float(j_price),
                    shares=float(j_shares),
                    reason=j_reason,
                    emotion_lesson=j_emotion,
                )
                st.toast(f"บันทึกไม้ {j_side} {j_ticker} ลง trading_journal.csv แล้ว", icon="📓")
                st.rerun()

    if journal_df.empty:
        st.info("ยังไม่มีบันทึกการเทรด กรุณากรอกรายละเอียดด้านบนเพื่อเริ่มต้นจดบันทึกใน `trading_journal.csv` ครับ")
    else:
        # Summary KPIs
        buy_df = journal_df[journal_df["ฝั่ง"].str.upper() == "BUY"]
        sell_df = journal_df[journal_df["ฝั่ง"].str.upper() == "SELL"]
        jk1, jk2, jk3, jk4 = st.columns(4)
        jk1.metric("จำนวนบันทึกทั้งหมด", f"{len(journal_df):,} รายการ")
        jk2.metric("จำนวนไม้ Buy / Sell", f"{len(buy_df)} / {len(sell_df)}")
        jk3.metric("มูลค่าซื้อรวม (Buy)", f"${buy_df['มูลค่า ($)'].sum():,.2f}")
        jk4.metric("มูลค่าขายรวม (Sell)", f"${sell_df['มูลค่า ($)'].sum():,.2f}")

        st.divider()

        # Search & Filter Controls
        flt1, flt2, flt3 = st.columns([2.0, 1.2, 1.8])
        search_ticker = flt1.text_input(
            "🔍 ค้นหาตามชื่อหุ้น (Ticker)",
            placeholder="พิมพ์ชื่อย่อหุ้น เช่น NVDA, QQQ (เว้นว่างเพื่อดูทั้งหมด)",
            key="journal_search_ticker",
        ).strip().upper()
        filter_side = flt2.selectbox(
            "กรองฝั่งการเทรด",
            options=["ทั้งหมด", "Buy", "Sell"],
            key="journal_filter_side",
        )

        filtered_j = journal_df.copy()
        if search_ticker:
            filtered_j = filtered_j[filtered_j["Ticker"].str.contains(search_ticker, case=False, na=False)]
        if filter_side != "ทั้งหมด":
            filtered_j = filtered_j[filtered_j["ฝั่ง"].str.upper() == filter_side.upper()]

        filtered_j = filtered_j.sort_values(by=["วันที่", "ID"], ascending=[False, False]).reset_index(drop=True)

        # Delete entry selector
        with flt3:
            del_options = {
                f"#{int(r['ID'])} | {r['วันที่']} | {r['Ticker']} ({r['ฝั่ง']} ${r['ราคา ($)']:,.2f})": int(r["ID"])
                for _, r in journal_df.sort_values(by="ID", ascending=False).iterrows()
            }
            del_c1, del_c2 = st.columns([2.2, 1.0])
            selected_del_label = del_c1.selectbox(
                "เลือกรายการที่ต้องการลบ",
                options=list(del_options.keys()),
                key="journal_del_select",
            )
            del_c2.write("")
            del_c2.write("")
            if del_c2.button("🗑️ ลบ", width="stretch", key="journal_del_btn"):
                delete_journal_entry(journal_df, del_options[selected_del_label])
                st.toast("ลบรายการออกจาก Trading Journal แล้ว", icon="🗑️")
                st.rerun()

        if filtered_j.empty:
            st.warning(f"ไม่พบบันทึกที่ตรงกับเงื่อนไขการค้นหา (`{search_ticker or 'ทั้งหมด'}` / `{filter_side}`)")
        else:
            styled_journal = (
                filtered_j.style.format(
                    {
                        "ราคา ($)": "${:,.2f}",
                        "จำนวนหุ้น": "{:,.4g}",
                        "มูลค่า ($)": "${:,.2f}",
                    },
                    na_rep="N/A",
                )
                .map(_style_trade_side, subset=["ฝั่ง"])
            )
            st.dataframe(styled_journal, width="stretch", hide_index=True)

            export_j_base = f"trading_journal_{search_ticker}" if search_ticker else "trading_journal"
            render_export_buttons(
                filtered_j,
                filename_base=export_j_base,
                sheet_name="TradingJournal",
                key_prefix="dl_journal",
            )

