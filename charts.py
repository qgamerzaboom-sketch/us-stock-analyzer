from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_service import format_volume_short


COLOR_BG = "#0E1117"
COLOR_PANEL = "#161B22"
COLOR_GRID = "rgba(255, 255, 255, 0.08)"
COLOR_UP = "#26A69A"
COLOR_DOWN = "#EF5350"
COLOR_EMA20 = "#29B6F6"
COLOR_EMA50 = "#FFA726"
COLOR_EMA200 = "#AB47BC"
COLOR_RSI = "#42A5F5"
COLOR_MACD = "#26C6DA"
COLOR_SIGNAL = "#FF7043"


def _build_volume_ticks(max_vol: float) -> tuple[list[float], list[str]]:
    """Create clean y-axis ticks formatted with K / M / B (avoiding SI 'G')."""
    if not max_vol or pd.isna(max_vol) or max_vol <= 0:
        return [0.0], ["0"]

    raw_step = max_vol / 3.0
    magnitude = 10 ** math.floor(math.log10(raw_step))
    normalized = raw_step / magnitude
    if normalized <= 1:
        step = 1 * magnitude
    elif normalized <= 2:
        step = 2 * magnitude
    elif normalized <= 2.5:
        step = 2.5 * magnitude
    elif normalized <= 5:
        step = 5 * magnitude
    else:
        step = 10 * magnitude

    vals: list[float] = []
    cur = 0.0
    while cur <= max_vol * 1.15:
        vals.append(cur)
        cur += step
        if len(vals) >= 6:
            break

    labels = ["0" if v == 0 else format_volume_short(v) for v in vals]
    return vals, labels


def build_technical_chart(
    df: pd.DataFrame,
    symbol: str,
    interval: str = "1d",
    show_ema20: bool = True,
    show_ema50: bool = True,
    show_ema200: bool = True,
    show_volume: bool = True,
    show_rsi: bool = True,
    show_macd: bool = True,
) -> go.Figure:
    """Build multi-panel interactive Candlestick + EMA + Volume + RSI + MACD chart."""
    panels: list[tuple[str, float, str]] = [("price", 0.50, f"{symbol} Price & EMA")]
    if show_volume:
        panels.append(("volume", 0.15, "Volume"))
    if show_rsi:
        panels.append(("rsi", 0.17, "RSI (14)"))
    if show_macd:
        panels.append(("macd", 0.18, "MACD (12, 26, 9)"))

    total_weight = sum(p[1] for p in panels)
    row_heights = [p[1] / total_weight for p in panels]
    titles = [p[2] for p in panels]

    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=row_heights,
        subplot_titles=titles,
    )

    row_index = {panel[0]: idx + 1 for idx, panel in enumerate(panels)}

    # 1. Candlestick + EMA
    p_row = row_index["price"]
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color=COLOR_UP,
            decreasing_line_color=COLOR_DOWN,
            increasing_fillcolor=COLOR_UP,
            decreasing_fillcolor=COLOR_DOWN,
        ),
        row=p_row,
        col=1,
    )

    if show_ema20 and "EMA20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["EMA20"],
                mode="lines",
                name="EMA 20",
                line=dict(color=COLOR_EMA20, width=1.6),
                hovertemplate="EMA 20: $%{y:,.2f}<extra></extra>",
            ),
            row=p_row,
            col=1,
        )
    if show_ema50 and "EMA50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["EMA50"],
                mode="lines",
                name="EMA 50",
                line=dict(color=COLOR_EMA50, width=1.8),
                hovertemplate="EMA 50: $%{y:,.2f}<extra></extra>",
            ),
            row=p_row,
            col=1,
        )
    if show_ema200 and "EMA200" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["EMA200"],
                mode="lines",
                name="EMA 200",
                line=dict(color=COLOR_EMA200, width=2.0),
                hovertemplate="EMA 200: $%{y:,.2f}<extra></extra>",
            ),
            row=p_row,
            col=1,
        )

    fig.update_yaxes(title_text="USD ($)", row=p_row, col=1, gridcolor=COLOR_GRID)

    # 2. Volume (K / M / B formatted)
    if show_volume:
        v_row = row_index["volume"]
        vol_colors = [
            "rgba(38, 166, 154, 0.72)" if c >= o else "rgba(239, 83, 80, 0.72)"
            for o, c in zip(df["Open"], df["Close"])
        ]
        vol_labels = [format_volume_short(v) for v in df["Volume"]]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                customdata=vol_labels,
                name="Volume",
                marker_color=vol_colors,
                showlegend=False,
                hovertemplate="Volume: %{customdata}<extra></extra>",
            ),
            row=v_row,
            col=1,
        )
        max_vol = float(df["Volume"].max()) if not df["Volume"].dropna().empty else 0.0
        tickvals, ticktext = _build_volume_ticks(max_vol)
        fig.update_yaxes(
            title_text="Vol",
            row=v_row,
            col=1,
            gridcolor=COLOR_GRID,
            tickmode="array",
            tickvals=tickvals,
            ticktext=ticktext,
        )

    # 3. RSI (14)
    if show_rsi:
        r_row = row_index["rsi"]
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["RSI"],
                mode="lines",
                name="RSI (14)",
                line=dict(color=COLOR_RSI, width=1.8),
                hovertemplate="RSI (14): %{y:.2f}<extra></extra>",
            ),
            row=r_row,
            col=1,
        )
        fig.add_hrect(
            y0=30,
            y1=70,
            fillcolor="rgba(66, 165, 245, 0.08)",
            line_width=0,
            row=r_row,
            col=1,
        )
        fig.add_hline(
            y=70,
            line_dash="dash",
            line_color="rgba(239, 83, 80, 0.7)",
            line_width=1,
            row=r_row,
            col=1,
        )
        fig.add_hline(
            y=30,
            line_dash="dash",
            line_color="rgba(38, 166, 154, 0.7)",
            line_width=1,
            row=r_row,
            col=1,
        )
        fig.update_yaxes(
            title_text="RSI",
            range=[0, 100],
            tickvals=[30, 50, 70],
            row=r_row,
            col=1,
            gridcolor=COLOR_GRID,
        )

    # 4. MACD (12, 26, 9)
    if show_macd:
        m_row = row_index["macd"]
        hist_colors = [
            "rgba(38, 166, 154, 0.75)" if (pd.notna(v) and v >= 0) else "rgba(239, 83, 80, 0.75)"
            for v in df["MACD_Hist"]
        ]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["MACD_Hist"],
                name="MACD Hist",
                marker_color=hist_colors,
                hovertemplate="Hist: %{y:.3f}<extra></extra>",
            ),
            row=m_row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["MACD"],
                mode="lines",
                name="MACD",
                line=dict(color=COLOR_MACD, width=1.6),
                hovertemplate="MACD: %{y:.3f}<extra></extra>",
            ),
            row=m_row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["MACD_Signal"],
                mode="lines",
                name="Signal",
                line=dict(color=COLOR_SIGNAL, width=1.5),
                hovertemplate="Signal: %{y:.3f}<extra></extra>",
            ),
            row=m_row,
            col=1,
        )
        fig.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1, row=m_row, col=1)
        fig.update_yaxes(title_text="MACD", row=m_row, col=1, gridcolor=COLOR_GRID)

    if interval == "1d":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    # Keep subplot titles cleanly styled and well below the top legend bar
    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color="#C9D1D9")

    chart_height = 510 + (len(panels) - 1) * 155
    fig.update_layout(
        height=chart_height,
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        margin=dict(l=12, r=12, t=96, b=16),
    )
    fig.update_xaxes(showgrid=True, gridcolor=COLOR_GRID)
    return fig


def build_price_target_chart(
    current: float,
    low: float | None,
    mean: float | None,
    high: float | None,
) -> go.Figure:
    """Build a compact horizontal range chart comparing Current Price vs Analyst Low/Mean/High."""
    points = [v for v in (current, low, mean, high) if v is not None and pd.notna(v)]
    min_x = min(points) * 0.92
    max_x = max(points) * 1.08

    fig = go.Figure()

    if low is not None and high is not None:
        fig.add_trace(
            go.Scatter(
                x=[low, high],
                y=[0, 0],
                mode="lines",
                line=dict(color="rgba(144, 202, 249, 0.45)", width=10),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    markers = [
        ("Low", low, "#EF5350", "diamond", -24),
        ("Mean", mean, "#FFCA28", "circle", 24),
        ("High", high, "#26A69A", "diamond", -24),
        ("Current", current, "#29B6F6", "star", 24),
    ]
    for label, val, color, symbol, y_shift in markers:
        if val is None or pd.isna(val):
            continue
        fig.add_trace(
            go.Scatter(
                x=[val],
                y=[0],
                mode="markers",
                name=label,
                marker=dict(size=14 if label == "Current" else 11, color=color, symbol=symbol, line=dict(width=1.5, color="#0E1117")),
                hovertemplate=f"{label}: $%{{x:,.2f}}<extra></extra>",
            )
        )
        fig.add_annotation(
            x=val,
            y=0,
            yshift=y_shift,
            text=f"<b>{label}</b><br>${val:,.2f}",
            showarrow=False,
            font=dict(size=11, color=color),
        )

    fig.update_layout(
        height=135,
        template="plotly_dark",
        paper_bgcolor=COLOR_PANEL,
        plot_bgcolor=COLOR_PANEL,
        showlegend=False,
        margin=dict(l=18, r=18, t=22, b=18),
        xaxis=dict(
            range=[min_x, max_x],
            showgrid=True,
            gridcolor=COLOR_GRID,
            tickprefix="$",
        ),
        yaxis=dict(visible=False, range=[-1, 1]),
    )
    return fig


def build_revenue_net_income_chart(fin_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart for Revenue & Net Income with Net Profit Margin line."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    rev_b = fin_df["Revenue"] / 1e9
    ni_b = fin_df["Net Income"] / 1e9

    fig.add_trace(
        go.Bar(
            x=fin_df["Period"],
            y=rev_b,
            name="รายได้ (Revenue, $B)",
            marker_color="#29B6F6",
            text=[f"${v:,.2f}B" if pd.notna(v) else "" for v in rev_b],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=fin_df["Period"],
            y=ni_b,
            name="กำไรสุทธิ (Net Income, $B)",
            marker_color="#26A69A",
            text=[f"${v:,.2f}B" if pd.notna(v) else "" for v in ni_b],
            textposition="outside",
        ),
        secondary_y=False,
    )
    if "Net Margin (%)" in fin_df.columns and fin_df["Net Margin (%)"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=fin_df["Period"],
                y=fin_df["Net Margin (%)"],
                name="Net Margin (%)",
                mode="lines+markers",
                line=dict(color="#FFA726", width=2.4),
                marker=dict(size=7),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title=dict(text="รายได้ (Revenue) และ กำไรสุทธิ (Net Income)", y=0.97, x=0.0, xanchor="left"),
        barmode="group",
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=410,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
        margin=dict(l=12, r=12, t=92, b=16),
    )
    fig.update_yaxes(title_text="พันล้านดอลลาร์ ($B)", secondary_y=False, gridcolor=COLOR_GRID)
    fig.update_yaxes(title_text="Net Margin (%)", secondary_y=True, showgrid=False)
    return fig


def build_eps_pe_chart(fin_df: pd.DataFrame) -> go.Figure:
    """Bar chart for EPS + Line chart for Historical P/E."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=fin_df["Period"],
            y=fin_df["EPS"],
            name="EPS ($)",
            marker_color="#7E57C2",
            text=[f"${v:,.2f}" if pd.notna(v) else "" for v in fin_df["EPS"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    if "P/E" in fin_df.columns and fin_df["P/E"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=fin_df["Period"],
                y=fin_df["P/E"],
                name="P/E Ratio (x)",
                mode="lines+markers",
                line=dict(color="#FFCA28", width=2.4),
                marker=dict(size=8),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title=dict(text="กำไรต่อหุ้น (EPS) และ P/E ย้อนหลัง", y=0.97, x=0.0, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=410,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
        margin=dict(l=12, r=12, t=92, b=16),
    )
    fig.update_yaxes(title_text="EPS ($)", secondary_y=False, gridcolor=COLOR_GRID)
    fig.update_yaxes(title_text="P/E (เท่า)", secondary_y=True, showgrid=False)
    return fig


def build_fcf_chart(fin_df: pd.DataFrame) -> go.Figure:
    """Color-coded bar chart for Free Cash Flow."""
    fcf_b = fin_df["Free Cash Flow"] / 1e9
    colors = [COLOR_UP if (pd.notna(v) and v >= 0) else COLOR_DOWN for v in fcf_b]

    fig = go.Figure(
        go.Bar(
            x=fin_df["Period"],
            y=fcf_b,
            name="Free Cash Flow ($B)",
            marker_color=colors,
            text=[f"${v:,.2f}B" if pd.notna(v) else "" for v in fcf_b],
            textposition="outside",
        )
    )
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1)
    fig.update_layout(
        title=dict(text="กระแสเงินสดอิสระ (Free Cash Flow)", y=0.96, x=0.0, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=370,
        hovermode="x unified",
        margin=dict(l=12, r=12, t=65, b=16),
    )
    fig.update_yaxes(title_text="พันล้านดอลลาร์ ($B)", gridcolor=COLOR_GRID)
    return fig


def build_de_chart(fin_df: pd.DataFrame) -> go.Figure:
    """Line + bar chart for Debt-to-Equity ratio."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=fin_df["Period"],
            y=fin_df["Debt / Equity"],
            name="Debt / Equity (x)",
            marker_color="rgba(239, 83, 80, 0.65)",
            text=[f"{v:,.2f}x" if pd.notna(v) else "" for v in fin_df["Debt / Equity"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fin_df["Period"],
            y=fin_df["Debt / Equity"],
            mode="lines+markers",
            name="Trend",
            line=dict(color="#FFAB91", width=2.2),
            marker=dict(size=7),
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(text="อัตราส่วนหนี้สินต่อทุน (Debt-to-Equity)", y=0.96, x=0.0, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=370,
        hovermode="x unified",
        margin=dict(l=12, r=12, t=65, b=16),
    )
    fig.update_yaxes(title_text="D/E Ratio (เท่า)", gridcolor=COLOR_GRID)
    return fig


def build_portfolio_pie_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Build a dark-themed Donut Pie Chart showing portfolio allocation by market value."""
    values = summary_df["มูลค่าปัจจุบัน ($)"].fillna(summary_df["ต้นทุนรวม ($)"])
    labels = summary_df["Ticker"]
    total_val = float(values.sum())

    palette = [
        "#29B6F6",
        "#26A69A",
        "#FFA726",
        "#AB47BC",
        "#FF7043",
        "#66BB6A",
        "#FFCA28",
        "#5C6BC0",
        "#EC407A",
        "#26C6DA",
    ]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.48,
            marker=dict(colors=palette[: len(labels)], line=dict(color=COLOR_BG, width=2)),
            textinfo="label+percent",
            textposition="outside",
            hovertemplate="<b>%{label}</b><br>มูลค่า: $%{value:,.2f}<br>สัดส่วน: %{percent}<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>มูลค่ารวม</b><br>${total_val:,.2f}",
        x=0.5,
        y=0.5,
        font=dict(size=14, color="#F0F6FC"),
        showarrow=False,
    )
    fig.update_layout(
        title=dict(text="สัดส่วนพอร์ตการลงทุน (Portfolio Allocation)", y=0.96, x=0.0, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=400,
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
        margin=dict(l=16, r=16, t=64, b=48),
    )
    return fig


def build_risk_reward_chart(
    entry: float,
    stop_loss: float,
    take_profit: float,
) -> go.Figure:
    """Build a compact horizontal trade plan visual showing Stop Loss, Entry, and Take Profit."""
    lo = min(entry, stop_loss, take_profit)
    hi = max(entry, stop_loss, take_profit)
    pad = max((hi - lo) * 0.14, 0.5)

    fig = go.Figure()

    # Risk zone (red bar between Stop Loss and Entry)
    fig.add_trace(
        go.Scatter(
            x=[stop_loss, entry],
            y=[0, 0],
            mode="lines",
            line=dict(color="rgba(239, 83, 80, 0.72)", width=14),
            name="Risk Zone",
            hoverinfo="skip",
        )
    )
    # Reward zone (green bar between Entry and Take Profit)
    fig.add_trace(
        go.Scatter(
            x=[entry, take_profit],
            y=[0, 0],
            mode="lines",
            line=dict(color="rgba(38, 166, 154, 0.72)", width=14),
            name="Reward Zone",
            hoverinfo="skip",
        )
    )

    markers = [
        ("Stop Loss", stop_loss, "#EF5350", -26),
        ("Entry", entry, "#29B6F6", 26),
        ("Take Profit", take_profit, "#26A69A", -26),
    ]
    for label, val, color, y_shift in markers:
        fig.add_trace(
            go.Scatter(
                x=[val],
                y=[0],
                mode="markers",
                name=label,
                marker=dict(size=13, color=color, line=dict(width=1.5, color="#0E1117")),
                hovertemplate=f"{label}: $%{{x:,.2f}}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=val,
            y=0,
            yshift=y_shift,
            text=f"<b>{label}</b><br>${val:,.2f}",
            showarrow=False,
            font=dict(size=11, color=color),
        )

    fig.update_layout(
        height=145,
        template="plotly_dark",
        paper_bgcolor=COLOR_PANEL,
        plot_bgcolor=COLOR_PANEL,
        margin=dict(l=18, r=18, t=30, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(range=[lo - pad, hi + pad], showgrid=True, gridcolor=COLOR_GRID, tickprefix="$"),
        yaxis=dict(visible=False, range=[-1, 1]),
    )
    return fig


def build_equity_curve_chart(
    bt_df: pd.DataFrame,
    symbol: str,
    strategy_name: str,
    initial_capital: float,
) -> go.Figure:
    """Compare Strategy Equity Curve vs Buy & Hold Equity Curve."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=bt_df.index,
            y=bt_df["Strategy_Equity"],
            mode="lines",
            name=f"กลยุทธ์: {strategy_name}",
            line=dict(color=COLOR_UP, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(38, 166, 154, 0.10)",
            hovertemplate="Strategy: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt_df.index,
            y=bt_df["BH_Equity"],
            mode="lines",
            name="Buy & Hold",
            line=dict(color="#FFA726", width=2.0, dash="dash"),
            hovertemplate="Buy & Hold: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=initial_capital,
        line_dash="dot",
        line_color="rgba(255, 255, 255, 0.3)",
        line_width=1,
    )

    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], showgrid=True, gridcolor=COLOR_GRID)
    fig.update_yaxes(title_text="มูลค่าพอร์ต ($)", tickprefix="$", gridcolor=COLOR_GRID)
    fig.update_layout(
        title=dict(text=f"Equity Curve: {symbol} ({strategy_name} vs Buy & Hold)", y=0.97, x=0.0, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=400,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
        margin=dict(l=12, r=12, t=92, b=16),
    )
    return fig


def build_backtest_signals_chart(
    bt_df: pd.DataFrame,
    symbol: str,
    indicator_meta: dict,
) -> go.Figure:
    """Plot stock price with green Buy / red Sell signal markers and strategy indicator."""
    strategy = indicator_meta.get("strategy", "")
    has_subpanel = strategy in ("RSI Mean Reversion", "MACD Crossover")

    if has_subpanel:
        sub_title = (
            f"RSI ({indicator_meta.get('rsi_period', 14)})"
            if strategy == "RSI Mean Reversion"
            else f"MACD ({indicator_meta.get('macd_fast', 12)}, {indicator_meta.get('macd_slow', 26)}, {indicator_meta.get('macd_signal', 9)})"
        )
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.70, 0.30],
            subplot_titles=[f"{symbol} ราคาและจุดซื้อ/ขาย ({strategy})", sub_title],
        )
    else:
        fig = make_subplots(
            rows=1,
            cols=1,
            subplot_titles=[f"{symbol} ราคาและจุดซื้อ/ขาย ({strategy})"],
        )

    # Price Line
    fig.add_trace(
        go.Scatter(
            x=bt_df.index,
            y=bt_df["Close"],
            mode="lines",
            name="ราคาปิด (Close)",
            line=dict(color="#90CAF9", width=1.8),
            hovertemplate="Close: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Strategy overlay for EMA Crossover
    if strategy == "EMA Crossover":
        fast = indicator_meta.get("fast", 20)
        slow = indicator_meta.get("slow", 50)
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["IND_FAST"],
                mode="lines",
                name=f"EMA {fast}",
                line=dict(color=COLOR_EMA20, width=1.4),
                hovertemplate=f"EMA {fast}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["IND_SLOW"],
                mode="lines",
                name=f"EMA {slow}",
                line=dict(color=COLOR_EMA50, width=1.6),
                hovertemplate=f"EMA {slow}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Green Buy Markers
    buys = bt_df.dropna(subset=["Buy_Marker"])
    if not buys.empty:
        fig.add_trace(
            go.Scatter(
                x=buys.index,
                y=buys["Buy_Marker"],
                mode="markers",
                name="จุดซื้อ (Buy)",
                marker=dict(
                    symbol="triangle-up",
                    size=13,
                    color="#00E676",
                    line=dict(color="#0E1117", width=1.2),
                ),
                hovertemplate="BUY: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Red Sell Markers
    sells = bt_df.dropna(subset=["Sell_Marker"])
    if not sells.empty:
        fig.add_trace(
            go.Scatter(
                x=sells.index,
                y=sells["Sell_Marker"],
                mode="markers",
                name="จุดขาย (Sell)",
                marker=dict(
                    symbol="triangle-down",
                    size=13,
                    color="#FF5252",
                    line=dict(color="#0E1117", width=1.2),
                ),
                hovertemplate="SELL: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.update_yaxes(title_text="USD ($)", tickprefix="$", row=1, col=1, gridcolor=COLOR_GRID)

    # Indicator Subpanel
    if strategy == "RSI Mean Reversion":
        buy_th = indicator_meta.get("buy_threshold", 30)
        sell_th = indicator_meta.get("sell_threshold", 70)
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["IND_RSI"],
                mode="lines",
                name="RSI",
                line=dict(color=COLOR_RSI, width=1.7),
                hovertemplate="RSI: %{y:.2f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_hrect(y0=buy_th, y1=sell_th, fillcolor="rgba(66, 165, 245, 0.08)", line_width=0, row=2, col=1)
        fig.add_hline(y=sell_th, line_dash="dash", line_color="rgba(239, 83, 80, 0.8)", line_width=1, row=2, col=1)
        fig.add_hline(y=buy_th, line_dash="dash", line_color="rgba(38, 166, 154, 0.8)", line_width=1, row=2, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1, gridcolor=COLOR_GRID)

    elif strategy == "MACD Crossover":
        hist_colors = [
            "rgba(38, 166, 154, 0.72)" if (pd.notna(v) and v >= 0) else "rgba(239, 83, 80, 0.72)"
            for v in bt_df["IND_HIST"]
        ]
        fig.add_trace(
            go.Bar(
                x=bt_df.index,
                y=bt_df["IND_HIST"],
                name="MACD Hist",
                marker_color=hist_colors,
                showlegend=False,
                hovertemplate="Hist: %{y:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["IND_MACD"],
                mode="lines",
                name="MACD",
                line=dict(color=COLOR_MACD, width=1.5),
                hovertemplate="MACD: %{y:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["IND_SIGNAL"],
                mode="lines",
                name="Signal",
                line=dict(color=COLOR_SIGNAL, width=1.4),
                hovertemplate="Signal: %{y:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1, row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=2, col=1, gridcolor=COLOR_GRID)

    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color="#C9D1D9")

    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], showgrid=True, gridcolor=COLOR_GRID)
    fig.update_layout(
        height=580 if has_subpanel else 460,
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
        margin=dict(l=12, r=12, t=96, b=16),
    )
    return fig


def build_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    source_label: str = "Watchlist",
) -> go.Figure:
    """Build a dark-mode readable Plotly Correlation Heatmap with cell annotations."""
    tickers = list(corr_matrix.columns)
    z_vals = corr_matrix.values

    colorscale = [
        [0.0, "#1565C0"],   # -1.0 Strong negative (blue)
        [0.25, "#00838F"],  # -0.5 Moderate negative (teal)
        [0.5, "#1E2633"],   #  0.0 Uncorrelated (dark neutral)
        [0.75, "#D97706"],  # +0.5 Moderate positive (amber)
        [1.0, "#D32F2F"],   # +1.0 Strong positive (red)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=tickers,
            y=tickers,
            zmin=-1.0,
            zmax=1.0,
            colorscale=colorscale,
            texttemplate="%{z:.2f}",
            textfont=dict(size=13, color="#F0F6FC"),
            hovertemplate="<b>%{x} vs %{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
            colorbar=dict(
                title="Corr",
                tickvals=[-1, -0.5, 0, 0.5, 1],
                ticktext=["-1.0", "-0.5", "0.0", "+0.5", "+1.0"],
            ),
            xgap=2,
            ygap=2,
        )
    )

    chart_height = max(430, min(650, 120 + len(tickers) * 58))
    fig.update_layout(
        title=dict(
            text=f"Correlation Heatmap ย้อนหลัง 1 ปี ({source_label})",
            y=0.97,
            x=0.0,
            xanchor="left",
        ),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=chart_height,
        xaxis=dict(side="bottom", showgrid=False),
        yaxis=dict(autorange="reversed", showgrid=False),
        margin=dict(l=20, r=20, t=68, b=24),
    )
    return fig


def build_monte_carlo_chart(
    mc_result: dict,
    target_label: str,
) -> go.Figure:
    """Plot GBM Monte Carlo simulated paths with highlighted P10, P50, and P90 percentile curves."""
    dates = mc_result["dates"]
    sample_paths = mc_result["sample_paths"]
    p10 = mc_result["p10_path"]
    p50 = mc_result["p50_path"]
    p90 = mc_result["p90_path"]
    m = mc_result["metrics"]
    init_cap = m["initial_capital"]

    fig = go.Figure()

    # Representative background simulation paths
    for col_idx in range(sample_paths.shape[1]):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sample_paths[:, col_idx],
                mode="lines",
                line=dict(color="rgba(144, 202, 249, 0.11)", width=1.0),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Shaded P10 - P90 confidence band
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p90,
            mode="lines",
            name="P90 ดีสุด (90th)",
            line=dict(color=COLOR_UP, width=2.6),
            hovertemplate="P90 (ดีสุด): $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p10,
            mode="lines",
            name="P10 แย่สุด (10th)",
            line=dict(color=COLOR_DOWN, width=2.6),
            fill="tonexty",
            fillcolor="rgba(41, 182, 246, 0.08)",
            hovertemplate="P10 (แย่สุด): $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p50,
            mode="lines",
            name="P50 ปานกลาง (Median)",
            line=dict(color="#FFCA28", width=2.8),
            hovertemplate="P50 (ปานกลาง): $%{y:,.2f}<extra></extra>",
        )
    )

    # Initial capital reference line
    fig.add_hline(
        y=init_cap,
        line_dash="dot",
        line_color="rgba(255, 255, 255, 0.45)",
        line_width=1.2,
        annotation_text=f"เงินต้น ${init_cap:,.0f}",
        annotation_position="top left",
        annotation_font_color="#C9D1D9",
    )

    # Cap y-axis slightly above P90 max so 1 extreme random path doesn't squash percentiles
    y_upper = max(float(p90.max()) * 1.18, init_cap * 1.25)
    fig.update_xaxes(showgrid=True, gridcolor=COLOR_GRID)
    fig.update_yaxes(
        title_text="มูลค่าจำลอง ($)",
        tickprefix="$",
        range=[0, y_upper],
        gridcolor=COLOR_GRID,
    )
    fig.update_layout(
        title=dict(
            text=f"Monte Carlo Simulation (GBM): {target_label} — {m['years']} ปี ({m['num_simulations']:,} รอบ)",
            y=0.97,
            x=0.0,
            xanchor="left",
        ),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=460,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
        margin=dict(l=12, r=12, t=94, b=16),
    )
    return fig


def build_monte_carlo_hist_chart(mc_result: dict) -> go.Figure:
    """Plot distribution histogram of ending portfolio values across all simulations."""
    finals = mc_result["final_values"]
    m = mc_result["metrics"]

    # Trim top 1% extreme outliers only for histogram visual readability
    clip_hi = float(pd.Series(finals).quantile(0.99))
    clipped = finals[finals <= clip_hi]

    fig = go.Figure(
        go.Histogram(
            x=clipped,
            nbinsx=40,
            name="ความถี่ผลลัพธ์ปลายงวด",
            marker_color="rgba(41, 182, 246, 0.65)",
            marker_line=dict(color="#0E1117", width=0.8),
            hovertemplate="มูลค่าช่วง ~$%{x:,.0f}<br>จำนวนรอบ: %{y}<extra></extra>",
        )
    )

    lines = [
        (m["initial_capital"], "เงินต้น", "rgba(255,255,255,0.6)", "dot"),
        (m["p10_final"], "P10", COLOR_DOWN, "dash"),
        (m["p50_final"], "P50", "#FFCA28", "solid"),
        (m["p90_final"], "P90", COLOR_UP, "dash"),
    ]
    for x_val, lbl, col, dash_style in lines:
        if x_val <= clip_hi:
            fig.add_vline(
                x=x_val,
                line_color=col,
                line_dash=dash_style,
                line_width=2,
                annotation_text=f"{lbl}",
                annotation_position="top",
                annotation_font_color=col,
            )

    fig.update_xaxes(title_text="มูลค่าปลายงวด ($)", tickprefix="$", gridcolor=COLOR_GRID)
    fig.update_yaxes(title_text="จำนวนรอบจำลอง", gridcolor=COLOR_GRID)
    fig.update_layout(
        title=dict(text="การกระจายตัวของมูลค่าปลายงวด (Distribution of Final Outcomes)", y=0.96, x=0.0, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_PANEL,
        height=320,
        showlegend=False,
        margin=dict(l=12, r=12, t=64, b=16),
    )
    return fig



