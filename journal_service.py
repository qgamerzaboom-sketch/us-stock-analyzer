from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st


JOURNAL_CSV_PATH = Path("trading_journal.csv")

JOURNAL_COLUMNS = [
    "ID",
    "วันที่",
    "Ticker",
    "ฝั่ง",
    "ราคา ($)",
    "จำนวนหุ้น",
    "มูลค่า ($)",
    "เหตุผลในการเข้า/ออก",
    "อารมณ์/บทเรียน",
]


def load_journal() -> pd.DataFrame:
    """Load saved trade journal records from relative trading_journal.csv (cloud-safe)."""
    if not JOURNAL_CSV_PATH.exists():
        cached = st.session_state.get("_journal_fallback")
        if isinstance(cached, pd.DataFrame) and not cached.empty:
            return cached.copy().reset_index(drop=True)
        return pd.DataFrame(columns=JOURNAL_COLUMNS)

    try:
        if JOURNAL_CSV_PATH.stat().st_size == 0:
            return pd.DataFrame(columns=JOURNAL_COLUMNS)
        df = pd.read_csv(JOURNAL_CSV_PATH)
    except Exception:
        cached = st.session_state.get("_journal_fallback")
        if isinstance(cached, pd.DataFrame):
            return cached.copy().reset_index(drop=True)
        return pd.DataFrame(columns=JOURNAL_COLUMNS)

    for col in JOURNAL_COLUMNS:
        if col not in df.columns:
            return pd.DataFrame(columns=JOURNAL_COLUMNS)

    df = df[JOURNAL_COLUMNS].copy()
    df["ID"] = pd.to_numeric(df["ID"], errors="coerce").fillna(0).astype(int)
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["ฝั่ง"] = df["ฝั่ง"].astype(str).str.strip()
    df["ราคา ($)"] = pd.to_numeric(df["ราคา ($)"], errors="coerce")
    df["จำนวนหุ้น"] = pd.to_numeric(df["จำนวนหุ้น"], errors="coerce")
    df["มูลค่า ($)"] = pd.to_numeric(df["มูลค่า ($)"], errors="coerce")
    df["เหตุผลในการเข้า/ออก"] = df["เหตุผลในการเข้า/ออก"].fillna("").astype(str)
    df["อารมณ์/บทเรียน"] = df["อารมณ์/บทเรียน"].fillna("").astype(str)
    df = df.dropna(subset=["ราคา ($)", "จำนวนหุ้น"]).reset_index(drop=True)
    return df


def save_journal(df: pd.DataFrame) -> None:
    """Persist trade journal records to relative trading_journal.csv (with session fallback)."""
    clean = df[JOURNAL_COLUMNS].copy() if not df.empty else pd.DataFrame(columns=JOURNAL_COLUMNS)
    clean = clean.reset_index(drop=True)
    st.session_state["_journal_fallback"] = clean.copy()
    try:
        JOURNAL_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(JOURNAL_CSV_PATH, index=False, encoding="utf-8-sig")
    except OSError:
        pass


def add_journal_entry(
    df: pd.DataFrame,
    trade_date: date,
    ticker: str,
    side: str,
    price: float,
    shares: float,
    reason: str,
    emotion_lesson: str,
) -> pd.DataFrame:
    """Append a new trade entry and auto-save to trading_journal.csv."""
    sym = ticker.strip().upper()
    if not sym or price <= 0 or shares <= 0:
        return df

    next_id = int(df["ID"].max()) + 1 if (not df.empty and "ID" in df.columns) else 1
    new_row = pd.DataFrame(
        [
            {
                "ID": next_id,
                "วันที่": trade_date.strftime("%Y-%m-%d"),
                "Ticker": sym,
                "ฝั่ง": side,
                "ราคา ($)": round(float(price), 4),
                "จำนวนหุ้น": round(float(shares), 6),
                "มูลค่า ($)": round(float(price) * float(shares), 2),
                "เหตุผลในการเข้า/ออก": reason.strip(),
                "อารมณ์/บทเรียน": emotion_lesson.strip(),
            }
        ]
    )
    out = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    save_journal(out)
    return out.reset_index(drop=True)


def delete_journal_entry(df: pd.DataFrame, entry_id: int) -> pd.DataFrame:
    """Delete a trade entry by ID and auto-save."""
    out = df[df["ID"] != int(entry_id)].reset_index(drop=True)
    save_journal(out)
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Encode DataFrame as UTF-8 with BOM CSV bytes so Thai opens cleanly in Excel."""
    return df.to_csv(index=False).encode("utf-8-sig")


def _safe_str(val: object) -> str:
    """Safely convert any cell value (including NaN / pd.NA / None) into a plain Python str."""
    try:
        if val is None or pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val or "")


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    """Export DataFrame to a cleanly formatted .xlsx file in memory using openpyxl."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    raw_sheet = _safe_str(sheet_name)
    for bad_ch in (":", "\\", "/", "?", "*", "[", "]"):
        raw_sheet = raw_sheet.replace(bad_ch, "_")
    safe_sheet = raw_sheet[:31].strip() or "Data"

    export_df = df.copy()

    # Strip timezone info from any datetime columns (Excel does not support tz-aware timestamps)
    for col in export_df.columns:
        if isinstance(export_df[col].dtype, pd.DatetimeTZDtype):
            export_df[col] = export_df[col].dt.tz_localize(None)

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name=safe_sheet)
        ws = writer.sheets[safe_sheet]

        # Style header row
        header_fill = PatternFill(start_color="1F2937", end_color="1F2937", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        # Auto-fit column widths cleanly (always convert every value to safe str)
        for col_idx, col_name in enumerate(export_df.columns, start=1):
            max_len = len(_safe_str(col_name))
            for val in export_df[col_name].head(200):
                val_str = _safe_str(val)
                if len(val_str) > max_len:
                    max_len = len(val_str)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 45)

        ws.freeze_panes = "A2"

    buffer.seek(0)
    return buffer.getvalue()
