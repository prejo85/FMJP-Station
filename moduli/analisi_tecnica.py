import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as grp
from plotly.subplots import make_subplots
from scipy.signal import argrelextrema
from moduli.core import (
    GERARCHIA_MERCATI, scarica_paniere_universale, calc_vp,
    applica_crosshair_tv, gestisci_alert_cloud, invia_a_oms_finecox
)

def rileva_choch_bos_fib(df_in, swing_order=5, lookback=180):
    if df_in is None or len(df_in) < max(40, swing_order * 4):
        return {"valido": False}
    sub = df_in.tail(lookback).copy()
    highs, lows, closes, dates = sub["High"].astype(float).values, sub["Low"].astype(float).values, sub["Close"].astype(float).values, sub.index
    sh_raw = argrelextrema(highs, np.greater_equal, order=swing_order)[0]
    sl_raw = argrelextrema(lows, np.less_equal, order=swing_order)[0]
    sh_idx = [int(i) for k, i in enumerate(sh_raw) if k == 0 or (i - sh_raw[k - 1]) >= swing_order]
    sl_idx = [int(i) for k, i in enumerate(sl_raw) if k == 0 or (i - sl_raw[k - 1]) >= swing_order]
    if len(sh_idx) < 3 or len(sl_idx) < 2:
        return {"valido": False}

    sl_cand = [i for i in sl_idx if i >= len(sub) // 4]
    if not sl_cand:
        return {"valido": False}
    idx_l1 = min(sl_cand, key=lambda i: lows[i])
    val_l1 = float(lows[idx_l1])

    sh_prima = [i for i in sh_idx if i < idx_l1]
    if len(sh_prima) < 2:
        return {"valido": False}
    idx_choch_lvl = sh_prima[-1]
    val_choch_lvl = float(highs[idx_choch_lvl])
    sh_decr = [i for i in sh_prima if highs[i] >= val_choch_lvl]
    if len(sh_decr) < 2:
        return {"valido": False}

    idx_brk = next((j for j in range(idx_l1 + 1, len(sub)) if closes[j] > val_choch_lvl), None)
    if idx_brk is None:
        return {"valido": False}

    idx_h0 = idx_brk + int(np.argmax(highs[idx_brk:]))
    val_h0 = float(highs[idx_h0])
    esc = val_h0 - val_l1
    if esc <= 0:
        return {"valido": False}

    fib_levels = {
        "0.0": round(val_h0, 4), "0.382": round(val_h0 - 0.382 * esc, 4),
        "0.5": round(val_h0 - 0.500 * esc, 4), "0.618": round(val_h0 - 0.618 * esc, 4),
        "0.786": round(val_h0 - 0.786 * esc, 4), "1.0": round(val_l1, 4),
    }
    massimi_sup = sorted(list({float(highs[i]) for i in sh_decr if highs[i] > val_h0 * 1.005}))
    tp1 = massimi_sup[0] if len(massimi_sup) >= 1 else round(val_h0 + 0.272 * esc, 4)
    tp2 = massimi_sup[1] if len(massimi_sup) >= 2 else round(val_h0 + 0.618 * esc, 4)

    p_att = float(closes[-1])
    entry_ote, sl_ote = fib_levels["0.618"], round(val_l1 * 0.995, 4)
    rr_tp2 = round((tp2 - entry_ote) / max(1e-6, entry_ote - sl_ote), 2)
    stato = "🎯 IN ZONA OTE (0.618–0.786)" if fib_levels["0.786"] * 0.995 <= p_att <= fib_levels["0.618"] * 1.008 else ("⏳ ATTESA RITRACCIO" if p_att > fib_levels["0.618"] else "🔴 INVALIDATO")

    return {
        "valido": True, "stato": stato, "prezzo_attuale": p_att,
        "choch_x0": dates[idx_choch_lvl], "choch_x1": dates[idx_brk], "choch_y": val_choch_lvl,
        "fib_x0": dates[idx_l1], "fib_levels": fib_levels,
        "entry_ote": entry_ote, "sl_ote": sl_ote, "tp1": round(tp1, 4), "tp2": round(tp2, 4), "rr_tp2": rr_tp2
    }
def render_analisi_tecnica(scelta_modulo):

    # ==========================================================================
    # 1. MODULO: TRADINGVIEW PRO (WORKSTATION GRAFICA & ALERT CLOUD)
    # ==========================================================================
    if scelta_modulo == "🧪 TradingView Pro":
        st.subheader("🧪 TradingView Pro — Workstation Grafica Unificata & Alert Cloud")

        tv1, tv2, tv3, tv4, tv5 = st.columns([1.1, 1.2, 1.1, 1.0, 0.9])
        tv_ticker = tv1.text_input("Simbolo:", value="NVDA", key="tv_test_tk").strip().upper()
        tv_tf_map = {"15 Minuti": "15m", "1 Ora": "1h", "Giornaliero (1D)": "1d", "Settimanale (1W)": "1wk", "Mensile (1M)": "1mo"}
        tv_tf_lbl = tv2.selectbox("Timeframe:", list(tv_tf_map.keys()), index=2, key="tv_test_tf")
        tv_tf = tv_tf_map[tv_tf_lbl]
        tv_per = tv3.selectbox("Storico:", ["6mo", "1y", "2y", "5y", "max"], index=1, key="tv_test_per")
        tv_cap = tv4.number_input("Capitale ($/€):", 500, 1000000, 10000, 500, key="tv_test_cap")
        tv_risk = tv5.number_input("Rischio %:", 0.1, 10.0, 1.0, 0.25, key="tv_test_risk")

        with st.expander("📊 Indicatori & Oscillatori", expanded=False):
            ic1, ic2, ic3 = st.columns(3)
            tv_log = ic1.checkbox("📐 Scala Logaritmica", value=False, key="tv_log_n")
            tv_vp = ic1.checkbox("📊 3 Volume Profile (POC)", value=True, key="tv_vp_n")
            tv_emas = ic1.multiselect("EMA:", ["EMA 20", "EMA 50", "EMA 200"], default=["EMA 20", "EMA 50", "EMA 200"], key="tv_ema_n")
            tv_vol = ic2.checkbox("Volumi", value=True, key="tv_vol_n")
            tv_smc = ic2.checkbox("📐 Setup CHoCH + Fib OTE", value=False, key="tv_smc_n")
            tv_osc = ic3.multiselect("Oscillatori:", ["RSI (14)", "Z-Score (±2)"], default=["RSI (14)"], key="tv_osc_n")

        tv_tool = st.radio(
            "✏️ Strumento Disegno:",
            ["🖱️ Cursore Libero", "➖ Livello Orizzontale Prezzo (1 Clic)", "⏳ Linea Verticale Tempo (1 Clic)", "📐 Trendline Diagonale (2 Clic)"],
            horizontal=True, key="tv_tool_n"
        )

        if "tv_shapes_list" not in st.session_state:
            st.session_state["tv_shapes_list"] = []
        if "tv_pt_a" not in st.session_state:
            st.session_state["tv_pt_a"] = None
        if "tv_draw_seq" not in st.session_state:
            st.session_state["tv_draw_seq"] = 0

        df_tv = yf.download(tickers=tv_ticker, period="max" if tv_tf in ["1d", "1wk", "1mo"] else "60d", interval=tv_tf, auto_adjust=False, multi_level_index=False, progress=False)
        if df_tv is None or df_tv.empty:
            st.error("❌ Dati non disponibili per questo ticker.")
            return

        df_tv.columns = [str(c).strip() for c in df_tv.columns]
        c_s, h_s, l_s, o_s, v_s = df_tv["Close"].astype(float), df_tv["High"].astype(float), df_tv["Low"].astype(float), df_tv["Open"].astype(float), df_tv["Volume"].astype(float)
        dec_tv = 4 if ("=X" in tv_ticker or ("-USD" in tv_ticker and float(c_s.iloc[-1]) < 10)) else 2
        p_now = float(c_s.iloc[-1])

        for sp_e, col_n in [(20, "EMA20"), (50, "EMA50"), (200, "EMA200")]:
            if f"EMA {sp_e}" in tv_emas:
                df_tv[col_n] = c_s.ewm(span=sp_e, adjust=False).mean()
        if "RSI (14)" in tv_osc:
            dl = c_s.diff()
            df_tv["RSI"] = 100 - (100 / (1 + dl.where(dl > 0, 0).rolling(14).mean() / (-dl.where(dl < 0, 0)).rolling(14).mean().replace(0, 1e-5)))
        if "Z-Score (±2)" in tv_osc:
            df_tv["Z_Score"] = ((c_s - c_s.rolling(50).mean()) / c_s.rolling(50).std().replace(0, 1e-6)).fillna(0.0)
        fig_tv = grp.Figure()
        fig_tv.add_trace(grp.Candlestick(x=df_tv.index, open=o_s, high=h_s, low=l_s, close=c_s, increasing_line_color="#089981", decreasing_line_color="#f23645", name=tv_ticker, yaxis="y"))

        step_t = (df_tv.index[-1] - df_tv.index[-2]) if len(df_tv) > 1 else pd.Timedelta(days=1)
        d_start, d_end, d_fut = df_tv.index.min(), df_tv.index.max(), df_tv.index.max() + step_t * 25
        is_tool = "Cursore" not in tv_tool

        xm = list(df_tv.index) * 2 + [d_end + step_t * k for k in range(1, 26)]
        ym = [float(v) for v in h_s] + [float(v) for v in l_s] + [p_now] * 25
        fig_tv.add_trace(grp.Scatter(x=xm, y=ym, mode="markers", marker=dict(size=18 if is_tool else 4, color="rgba(56,189,248,0.25)" if is_tool else "rgba(0,0,0,0)"), showlegend=False, hoverinfo="all" if is_tool else "skip", yaxis="y"))

        for col_e, col_h in [("EMA20", "#38bdf8"), ("EMA50", "#f59e0b"), ("EMA200", "#ef4444")]:
            if col_e in df_tv.columns:
                fig_tv.add_trace(grp.Scatter(x=df_tv.index, y=df_tv[col_e], mode="lines", line=dict(color=col_h, width=1.5), name=col_e, yaxis="y"))

        if tv_vp and len(df_tv) > 10:
            p1, _, _, _, _ = calc_vp(df_tv, div=100)
            p2, _, _, _, _ = calc_vp(df_tv.loc[h_s.idxmax():], div=80)
            p3, _, _, _, _ = calc_vp(df_tv.tail(90), div=80)
            for pv, pc, pl in [(p1, "#ef4444", "POC Storico"), (p2, "#3b82f6", "POC ATH"), (p3, "#10b981", "POC 90g")]:
                if pv:
                    fig_tv.add_shape(type="line", x0=d_start, x1=d_end, y0=pv, y1=pv, line=dict(color=pc, width=1.6), xref="x", yref="y")
                    fig_tv.add_annotation(x=d_end, y=pv, text=f"{pl}: {pv:.{dec_tv}f}", showarrow=False, xanchor="right", yshift=9, font=dict(color=pc, size=9), xref="x", yref="y")

        if tv_smc:
            smc_d = rileva_choch_bos_fib(df_tv)
            if smc_d.get("valido"):
                fl = smc_d["fib_levels"]
                fig_tv.add_shape(type="rect", x0=smc_d["fib_x0"], x1=d_fut, y0=fl["0.786"], y1=fl["0.618"], fillcolor="rgba(250,204,21,0.22)", line=dict(color="#facc15", width=1.2), xref="x", yref="y")

        for shp in st.session_state["tv_shapes_list"]:
            if shp["ticker"] != tv_ticker:
                continue
            if shp["type"] == "horizontal":
                fig_tv.add_shape(type="line", x0=shp["x0"], x1=d_fut, y0=shp["y0"], y1=shp["y0"], line=dict(color="#06b6d4", width=2.2), xref="x", yref="y")
            elif shp["type"] == "vertical":
                fig_tv.add_shape(type="line", x0=shp["x0"], x1=shp["x0"], y0=float(l_s.min()), y1=float(h_s.max()), line=dict(color="#c084fc", width=2.2, dash="dash"), xref="x", yref="y")
            elif shp["type"] == "trendline":
                fig_tv.add_trace(grp.Scatter(x=[shp["x0"], shp["x1"]], y=[shp["y0"], shp["y1"]], mode="lines", line=dict(color="#d946ef", width=2.2), showlegend=False, yaxis="y"))

        fig_tv.update_layout(
            template="plotly_dark", height=680, margin=dict(l=20, r=20, t=20, b=30),
            xaxis=dict(range=[max(d_start, d_end - pd.Timedelta(days=365)), d_fut], rangeslider=dict(visible=False)),
            yaxis=dict(type="log" if tv_log else "linear", fixedrange=False),
            clickmode="event+select", dragmode="select" if is_tool else "pan",
            hovermode="closest" if is_tool else "x unified"
        )
        ev_tv = st.plotly_chart(fig_tv, use_container_width=True, config={"scrollZoom": True}, key=f"tv_n_{tv_ticker}_{st.session_state['tv_draw_seq']}_{is_tool}", on_select="rerun", selection_mode="points")

        if is_tool and ev_tv is not None:
            sel = ev_tv.get("selection", {}) if isinstance(ev_tv, dict) else getattr(ev_tv, "selection", {})
            pts = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
            if pts:
                xc, yc = str(pts[-1].get("x", "")), float(pts[-1].get("y", 0.0))
                if xc and yc > 0:
                    st.session_state["tv_draw_seq"] += 1
                    if "Orizzontale" in tv_tool:
                        st.session_state["tv_shapes_list"].append({"ticker": tv_ticker, "type": "horizontal", "x0": xc, "y0": yc})
                        st.rerun()
                    elif "Verticale" in tv_tool:
                        st.session_state["tv_shapes_list"].append({"ticker": tv_ticker, "type": "vertical", "x0": xc, "y0": yc})
                        st.rerun()
                    elif st.session_state["tv_pt_a"] is None:
                        st.session_state["tv_pt_a"] = {"x": xc, "y": yc}
                        st.rerun()
                    else:
                        pa = st.session_state["tv_pt_a"]
                        st.session_state["tv_shapes_list"].append({"ticker": tv_ticker, "type": "trendline", "x0": pa["x"], "y0": pa["y"], "x1": xc, "y1": yc})
                        st.session_state["tv_pt_a"] = None
                        st.rerun()

        c_a1, c_a2 = st.columns(2)
        if c_a1.button("🗑️ Pulisci Disegni", use_container_width=True):
            st.session_state["tv_shapes_list"] = []
            st.session_state["tv_pt_a"] = None
            st.rerun()
        forme_ok = [s for s in st.session_state["tv_shapes_list"] if s["ticker"] == tv_ticker]
        if c_a2.button("💾 Salva Alert su GitHub", type="primary", use_container_width=True, disabled=(len(forme_ok) == 0)):
            db_e, _, _ = gestisci_alert_cloud("leggi")
            nuovi = {}
            for idx_f, shp in enumerate(forme_ok):
                kid = f"{tv_ticker}_{tv_tf}_{shp['type']}_{len(db_e)+idx_f}"
                nuovi[kid] = {"Ticker": tv_ticker, "Timeframe_Label": tv_tf_lbl, "Timeframe": tv_tf, "Tipo_Geometria": shp["type"], "x0": shp["x0"], "x1": shp.get("x1", shp["x0"]), "y0": shp["y0"], "y1": shp.get("y1", shp["y0"]), "Regola": f"Alert {shp['type']} ({shp['y0']:.2f})", "Stato": "ATTIVO"}
            st.session_state["tv_shapes_list"] = []
            gestisci_alert_cloud("aggiungi", nuovi_items=nuovi, msg_commit=f"Alert {tv_ticker}")
            st.success("✅ Alert salvati su GitHub!")
    # ==========================================================================
    # 2. MODULO: ANALISI TRIPLE-POC (STORICO, ATH, RECENTE)
    # ==========================================================================
    elif scelta_modulo == "📁 Analisi Triple-POC":
        st.subheader("📁 Analisi Triple-POC — Nodi Volumetrici & Livelli ATR (1:2)")

        c1, c2, c3 = st.columns(3)
        tk_poc = c1.text_input("Ticker:", value="NVDA", key="poc3_tk_n").strip().upper()
        g3_lbl = c2.selectbox("Finestra Recente:", ["3 Mesi (90g)", "6 Mesi (180g)", "9 Mesi (270g)"], key="poc3_g_n")
        g3 = {"3 Mesi (90g)": 90, "6 Mesi (180g)": 180, "9 Mesi (270g)": 270}[g3_lbl]
        tf_poc = c3.selectbox("Timeframe:", ["1d", "1wk"], key="poc3_tf_n")

        if st.button("🔍 Calcola i 3 Volume Profile", type="primary", use_container_width=True, key="poc3_run_n"):
            df_c = yf.download(tickers=tk_poc, period="max", interval=tf_poc, auto_adjust=False, multi_level_index=False, progress=False)
            if df_c is None or len(df_c) < 50:
                st.error("❌ Dati storici insufficienti.")
                return
            df_c.columns = [str(c).strip() for c in df_c.columns]
            c_s, h_s, l_s = df_c["Close"].astype(float), df_c["High"].astype(float), df_c["Low"].astype(float)
            p_att = float(c_s.iloc[-1])
            d_ath = h_s.idxmax()
            tr = pd.concat([h_s - l_s, (h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()], axis=1).max(axis=1)
            atr = float(tr.rolling(14).mean().bfill().iloc[-1])

            p1, vh1, vl1, _, _ = calc_vp(df_c)
            p2, vh2, vl2, _, _ = calc_vp(df_c.loc[d_ath:] if len(df_c.loc[d_ath:]) >= 15 else df_c.tail(15))
            p3, vh3, vl3, _, _ = calc_vp(df_c.tail(g3))

            k1, k2, k3 = st.columns(3)
            k1.metric("1. POC Storico", f"{p1:.2f}", f"{'🟢 LONG' if p_att >= p1 else '🔴 SHORT'} ({((p_att-p1)/p1)*100:+.1f}%)")
            k2.metric(f"2. POC Dall'ATH ({d_ath.strftime('%Y')})", f"{p2:.2f}", f"{'🟢 LONG' if p_att >= p2 else '🔴 SHORT'} ({((p_att-p2)/p2)*100:+.1f}%)")
            k3.metric(f"3. POC Recente ({g3}g)", f"{p3:.2f}", f"{'🟢 LONG' if p_att >= p3 else '🔴 SHORT'} ({((p_att-p3)/p3)*100:+.1f}%)")

            fig = make_subplots(rows=3, cols=1, vertical_spacing=0.06, subplot_titles=("1. Storico Completo", "2. Dall'ATH", f"3. Recente ({g3}g)"))
            for r_i, (df_s, pv) in enumerate([(df_c, p1), (df_c.loc[d_ath:], p2), (df_c.tail(g3), p3)], start=1):
                fig.add_trace(grp.Candlestick(x=df_s.index, open=df_s["Open"], high=df_s["High"], low=df_s["Low"], close=df_s["Close"], showlegend=False), row=r_i, col=1)
                if pv:
                    fig.add_hline(y=pv, line_color="#ef4444", line_width=2, annotation_text=f"POC: {pv:.2f}", row=r_i, col=1)
            fig.update_layout(template="plotly_dark", height=950, xaxis_rangeslider_visible=False)
            fig.update_xaxes(rangeslider_visible=False)
            st.plotly_chart(fig, use_container_width=True)
    # ==========================================================================
    # 3. MODULO: BREAKOUT SWING HIGH, MARUBOZU & VOLUMI
    # ==========================================================================
    elif scelta_modulo == "🚀 Breakout Swing & Higher Low":
        st.subheader("🚀 Breakout Swing High (Marubozu), POC ATH & Flussi Volumetrici")

        b1, b2, b3, b4 = st.columns(4)
        bt_tk = b1.text_input("Ticker:", value="NVDA", key="bt_tk_n").strip().upper()
        bt_sw = b2.slider("Sensibilità Swing:", 2, 15, 5, key="bt_sw_n")
        bt_maru = b3.slider("Corpo Marubozu %:", 60, 95, 75, 5, key="bt_maru_n") / 100.0
        bt_rvol = b4.slider("RVOL Minimo:", 0.8, 3.0, 1.3, 0.1, key="bt_rv_n")

        if st.button("🚀 Analizza Swing High & Breakout", type="primary", use_container_width=True, key="bt_run_n"):
            df_f = yf.download(tickers=bt_tk, period="max", interval="1d", auto_adjust=False, multi_level_index=False, progress=False).dropna(subset=["Open", "High", "Low", "Close"])
            df_f.columns = [str(c).strip() for c in df_f.columns]
            poc_st, _, _, _, _ = calc_vp(df_f, div=120)
            df_bt = df_f.tail(504).copy()
            c_s, h_s, l_s, o_s, v_s = df_bt["Close"].astype(float), df_bt["High"].astype(float), df_bt["Low"].astype(float), df_bt["Open"].astype(float), df_bt["Volume"].astype(float)
            rvol = (v_s / v_s.rolling(20).mean().replace(0, np.nan)).fillna(1.0)

            sh_raw = argrelextrema(h_s.values, np.greater_equal, order=bt_sw)[0]
            sh_clean = [int(i) for k, i in enumerate(sh_raw) if k == 0 or (i - sh_raw[k - 1]) >= bt_sw]

            fig = grp.Figure(data=[grp.Candlestick(x=df_bt.index, open=o_s, high=h_s, low=l_s, close=c_s, name=bt_tk)])
            if poc_st:
                fig.add_hline(y=poc_st, line_color="#ef4444", line_width=2, annotation_text=f"POC Storico: {poc_st:.2f}")

            brk_x, brk_y = [], []
            for idx_sh in sh_clean:
                val_sh = float(h_s.iloc[idx_sh])
                dt_end = df_bt.index[-1]
                for j in range(idx_sh + 1, len(df_bt)):
                    if float(h_s.iloc[j]) > val_sh:
                        dt_end = df_bt.index[j]
                        rng = float(h_s.iloc[j] - l_s.iloc[j])
                        pct_b = ((float(c_s.iloc[j]) - float(o_s.iloc[j])) / rng) if rng > 0 else 0.0
                        if float(c_s.iloc[j]) > val_sh and pct_b >= bt_maru and float(rvol.iloc[j]) >= bt_rvol:
                            brk_x.append(dt_end)
                            brk_y.append(val_sh)
                        break
                fig.add_trace(grp.Scatter(x=[df_bt.index[idx_sh], dt_end], y=[val_sh, val_sh], mode="lines", line=dict(color="#f59e0b", width=1.5, dash="dot"), showlegend=False))

            if brk_x:
                fig.add_trace(grp.Scatter(x=brk_x, y=brk_y, mode="markers", marker=dict(color="#22c55e", size=12, symbol="triangle-up"), name="Breakout Marubozu + Vol"))
            fig.update_layout(template="plotly_dark", height=560, xaxis_rangeslider_visible=False)
            applica_crosshair_tv(fig, hovermode="x", sync_all_x=False)
            st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
    # ==========================================================================
    # 4. MODULO: STRATEGIA SMC — CHoCH + BOS + FIBONACCI OTE
    # ==========================================================================
    elif scelta_modulo == "📐 Strategia CHoCH + BOS + Fibonacci":
        st.subheader("📐 Strategia Smart Money: CHoCH + BOS + Fibonacci (Zona OTE 0.618–0.786)")

        s1, s2, s3 = st.columns(3)
        smc_tk = s1.text_input("Ticker:", value="NVDA", key="smc_tk_n").strip().upper()
        smc_sw = s2.slider("Sensibilità Swing:", 3, 12, 5, key="smc_sw_n")
        smc_cap = s3.number_input("Capitale ($/€):", 500, 1000000, 10000, 500, key="smc_cap_n")

        if st.button("📐 Analizza Setup CHoCH + Fib OTE", type="primary", use_container_width=True, key="smc_run_n"):
            df_s = yf.download(tickers=smc_tk, period="2y", interval="1d", auto_adjust=False, multi_level_index=False, progress=False).dropna(subset=["Open", "High", "Low", "Close"])
            df_s.columns = [str(c).strip() for c in df_s.columns]
            res = rileva_choch_bos_fib(df_s, swing_order=smc_sw, lookback=180)
            df_p = df_s.tail(180)

            fig = grp.Figure(data=[grp.Candlestick(x=df_p.index, open=df_p["Open"], high=df_p["High"], low=df_p["Low"], close=df_p["Close"], name=smc_tk)])
            if res.get("valido"):
                st.success(f"**Stato ({smc_tk}):** {res['stato']} | **R:R su TP2:** `1 : {res['rr_tp2']}`")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Entry OTE (0.618)", f"{res['entry_ote']:.2f}")
                k2.metric("Stop Loss (1.0)", f"{res['sl_ote']:.2f}")
                k3.metric("Target TP1", f"{res['tp1']:.2f}")
                k4.metric("Target TP2", f"{res['tp2']:.2f}")

                fl = res["fib_levels"]
                fig.add_shape(type="line", x0=res["choch_x0"], x1=res["choch_x1"], y0=res["choch_y"], y1=res["choch_y"], line=dict(color="#22c55e", width=2.4))
                fig.add_shape(type="rect", x0=res["fib_x0"], x1=df_p.index[-1], y0=fl["0.786"], y1=fl["0.618"], fillcolor="rgba(250,204,21,0.24)", line=dict(width=0))
                fig.add_hline(y=res["tp2"], line_color="#22c55e", line_dash="dash", annotation_text=f"TP2: {res['tp2']:.2f}")

                qty_s = round((float(smc_cap) * 0.01) / max(0.01, res["entry_ote"] - res["sl_ote"]), 2)
                if st.button(f"🇮🇹 Precompila Ticket FinecoX ({smc_tk})", type="primary", use_container_width=True):
                    invia_a_oms_finecox(smc_tk, res["entry_ote"], res["sl_ote"], res["tp2"], qty_s)
                    st.rerun()
            else:
                st.warning(f"⚠️ Nessun pattern CHoCH + Fib OTE attivo rilevato negli ultimi 180 giorni su {smc_tk}.")

            fig.update_layout(template="plotly_dark", height=520, xaxis_rangeslider_visible=False)
            st.plotly_chart(fig, use_container_width=True)
