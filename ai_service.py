from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from data_service import classify_ema_trend, format_volume_short


DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

SYSTEM_INSTRUCTION = """คุณคือนักวิเคราะห์หลักทรัพย์สหรัฐฯ มืออาชีพที่อธิบายข้อมูลเชิงเทคนิค งบการเงิน และข่าวสารให้เข้าใจง่าย เป็นกลาง และกระชับเป็นภาษาไทย

กติกาการตอบ:
1. วิเคราะห์จากข้อมูลจริงที่ให้มาเท่านั้น ห้ามแต่งตัวเลขหรือเหตุการณ์ขึ้นเอง หากข้อมูลส่วนใดไม่มี (เช่น เป็น ETF ที่ไม่มีงบการเงิน) ให้ระบุอย่างตรงไปตรงมา
2. ใช้ภาษาไทยที่อ่านง่าย เป็นหัวข้อย่อย (bullet points) ชัดเจน และอ้างอิงตัวเลขสำคัญประกอบ
3. แบ่งคำตอบออกเป็น 4 หัวข้อตามลำดับนี้เป๊ะ:
   ### 1. ภาพรวมแนวโน้มเทคนิค
   ### 2. จุดแข็งและจุดเสี่ยงจากงบการเงิน
   ### 3. ประเด็นข่าวล่าสุด
   ### 4. ข้อควรระวังและสรุปภาพรวม
4. ปิดท้ายด้วยหมายเหตุชัดเจนว่าบทวิเคราะห์นี้เป็นข้อมูลเพื่อการศึกษา ไม่ใช่คำแนะนำการลงทุน (Not Financial Advice)"""


def resolve_gemini_api_key(sidebar_key: str | None = None) -> tuple[str, str]:
    """Resolve Gemini API key in priority order: Sidebar input -> st.secrets -> GEMINI_API_KEY env."""
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip(), "Sidebar"

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip(), "st.secrets"
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "")
    if env_key and env_key.strip():
        return env_key.strip(), "Environment (GEMINI_API_KEY)"

    return "", ""


def _fmt_usd(val: Any) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    v = float(val)
    abs_v = abs(v)
    sign = "-" if v < 0 else ""
    if abs_v >= 1e12:
        return f"{sign}${abs_v / 1e12:,.2f}T"
    if abs_v >= 1e9:
        return f"{sign}${abs_v / 1e9:,.2f}B"
    if abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:,.2f}M"
    return f"{sign}${abs_v:,.2f}"


def _fmt_num(val: Any, prefix: str = "", suffix: str = "", digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{prefix}{float(val):,.{digits}f}{suffix}"


def build_stock_ai_context(bundle: dict[str, Any]) -> str:
    """Compile latest price, technical indicators, financials, targets, earnings, and 5 news items."""
    symbol = bundle["symbol"]
    chart_df: pd.DataFrame = bundle["chart_df"]
    info: dict[str, Any] = bundle.get("info") or {}
    annual_fin: pd.DataFrame = bundle.get("annual_financials")
    targets: dict[str, Any] = bundle.get("analyst_targets") or {}
    earnings: dict[str, Any] = bundle.get("next_earnings") or {}
    news: list[dict[str, str]] = bundle.get("news") or []

    latest = chart_df.iloc[-1]
    prev_close = float(chart_df["Close"].iloc[-2]) if len(chart_df) >= 2 else float(latest["Close"])
    close = float(latest["Close"])
    day_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    ema20 = float(latest["EMA20"]) if pd.notna(latest["EMA20"]) else None
    ema50 = float(latest["EMA50"]) if pd.notna(latest["EMA50"]) else None
    ema200 = float(latest["EMA200"]) if pd.notna(latest["EMA200"]) else None
    rsi = float(latest["RSI"]) if pd.notna(latest["RSI"]) else None
    macd = float(latest["MACD"]) if pd.notna(latest["MACD"]) else None
    macd_sig = float(latest["MACD_Signal"]) if pd.notna(latest["MACD_Signal"]) else None
    macd_hist = float(latest["MACD_Hist"]) if pd.notna(latest["MACD_Hist"]) else None
    vol = float(latest["Volume"]) if pd.notna(latest["Volume"]) else None
    ema_trend = classify_ema_trend(close, ema20, ema50, ema200)

    lines: list[str] = [
        f"=== ข้อมูลหุ้น: {info.get('longName') or info.get('shortName') or symbol} ({symbol}) ===",
        f"กลุ่มอุตสาหกรรม: {info.get('sector') or 'N/A'} / {info.get('industry') or 'N/A'}",
        f"Market Cap: {_fmt_usd(info.get('marketCap'))}",
        f"ราคาล่าสุด: ${close:,.2f} (เปลี่ยนแปลง 1 วัน: {day_pct:+.2f}%)",
        f"52W High / Low: {_fmt_num(info.get('fiftyTwoWeekHigh'), '$')} / {_fmt_num(info.get('fiftyTwoWeekLow'), '$')}",
        f"Trailing P/E: {_fmt_num(info.get('trailingPE'), suffix='x')} | Forward P/E: {_fmt_num(info.get('forwardPE'), suffix='x')}",
        "",
        "=== อินดิเคเตอร์ทางเทคนิคล่าสุด ===",
        f"EMA 20: {_fmt_num(ema20, '$')} | EMA 50: {_fmt_num(ema50, '$')} | EMA 200: {_fmt_num(ema200, '$')}",
        f"แนวโน้ม EMA: {ema_trend}",
        f"RSI (14): {_fmt_num(rsi)}",
        f"MACD: {_fmt_num(macd, digits=3)} | Signal: {_fmt_num(macd_sig, digits=3)} | Histogram: {_fmt_num(macd_hist, digits=3)}",
        f"Volume ล่าสุด: {format_volume_short(vol)}",
        "",
        "=== เป้าหมายราคานักวิเคราะห์ & วันประกาศงบ ===",
        (
            f"Analyst Target Low / Mean / High: "
            f"{_fmt_num(targets.get('low'), '$')} / {_fmt_num(targets.get('mean'), '$')} / {_fmt_num(targets.get('high'), '$')} "
            f"(นักวิเคราะห์ {targets.get('num_analysts') or 'N/A'} ราย, คำแนะนำเฉลี่ย: {targets.get('recommendation') or 'N/A'})"
        ),
        (
            f"วันประกาศงบถัดไป: {earnings.get('date_str') or 'ไม่มีข้อมูล'} "
            f"(คาดการณ์ EPS: {_fmt_num(earnings.get('eps_estimate'), '$')}, คาดการณ์รายได้: {_fmt_usd(earnings.get('rev_estimate'))})"
        ),
        "",
        "=== งบการเงินย้อนหลัง (รายปี) ===",
    ]

    if annual_fin is not None and not annual_fin.empty:
        for _, row in annual_fin.tail(4).iterrows():
            lines.append(
                f"- ปี {row['Period']}: รายได้ {_fmt_usd(row.get('Revenue'))}, "
                f"กำไรสุทธิ {_fmt_usd(row.get('Net Income'))} (Net Margin {_fmt_num(row.get('Net Margin (%)'), suffix='%')}), "
                f"EPS {_fmt_num(row.get('EPS'), '$')}, P/E {_fmt_num(row.get('P/E'), suffix='x')}, "
                f"FCF {_fmt_usd(row.get('Free Cash Flow'))}, D/E {_fmt_num(row.get('Debt / Equity'), suffix='x')}"
            )
    else:
        lines.append("- ไม่มีข้อมูลงบการเงินบริษัท (อาจเป็น ETF หรือกองทุน)")

    lines.append("")
    lines.append("=== หัวข้อข่าวล่าสุด (สูงสุด 5 ข่าว) ===")
    if news:
        for idx, item in enumerate(news[:5], start=1):
            pub = item.get("publisher") or ""
            dt_s = item.get("published_str") or ""
            lines.append(f"{idx}. {item['title']} ({pub}, {dt_s})")
    else:
        lines.append("- ไม่มีข่าวล่าสุดในระบบ")

    return "\n".join(lines)


def analyze_stock_with_gemini(
    api_key: str,
    bundle: dict[str, Any],
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Send compiled stock snapshot to Gemini via google-genai Interactions API and return Thai analysis."""
    if not api_key or not api_key.strip():
        raise ValueError("กรุณาระบุ Gemini API Key ในแถบด้านซ้าย (หรือตั้งค่าผ่าน st.secrets / GEMINI_API_KEY) ก่อนใช้งาน")

    from google import genai

    context_text = build_stock_ai_context(bundle)
    symbol = bundle["symbol"]
    prompt = (
        f"ช่วยสรุปวิเคราะห์หุ้นสหรัฐฯ {symbol} จากข้อมูลล่าสุดต่อไปนี้เป็นภาษาไทยให้ครบทั้ง 4 หัวข้อตามรูปแบบที่กำหนด:\n\n"
        f"{context_text}"
    )

    client = genai.Client(api_key=api_key.strip())
    interaction = client.interactions.create(
        model=model,
        input=prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        store=False,
    )

    output_text = getattr(interaction, "output_text", None)
    if not output_text or not str(output_text).strip():
        raise RuntimeError("โมเดลไม่ได้ส่งข้อความวิเคราะห์กลับมา กรุณาลองใหม่อีกครั้ง")

    return str(output_text).strip()
