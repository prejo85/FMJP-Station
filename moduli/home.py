import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as grp
import requests
import re
import xml.etree.ElementTree as ET
from moduli.core import (
    naviga_a, gestisci_alert_cloud, carica_json_cloud,
    ottieni_descrizione_ticker, calc_vp
)

@st.cache_data(ttl=900, show_spinner=False)
def carica_dati_home_live(lista_tickers_alert):
    macro_list = [
        "^GSPC", "^VIX", "FTSEMIB.MI", "BTC-USD",
        "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X",
        "JPY=X", "CHF=X", "CAD=X", "EURCHF=X",
        "DX-Y.NYB", "FXE"
    ]
    settori_list = ["XLK", "XLF", "XLC", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE"]
    tutti_simboli = list(dict.fromkeys(macro_list + settori_list + list(lista_tickers_alert)))

    try:
        df_b = yf.download(
            tickers=tutti_simboli, period="6mo", interval="1d",
            group_by="ticker", auto_adjust=False, threads=False, progress=False
        )
    except Exception:
        df_b = pd.DataFrame()

    def _get_s(sim):
        if df_b is None or df_b.empty:
            return pd.DataFrame()
        if isinstance(df_b.columns, pd.MultiIndex):
            if sim not in df_b.columns.get_level_values(0):
                return pd.DataFrame()
            return df_b[sim].dropna(subset=["Close"])
        return df_b.dropna(subset=["Close"])

    macro_out = {}
    for m_tk in macro_list:
        df_m = _get_s(m_tk)
        if len(df_m) >= 2:
            c_m = df_m["Close"].astype(float)
            p_now, p_prev = float(c_m.iloc[-1]), float(c_m.iloc[-2])
            chg_1d = ((p_now - p_prev) / p_prev) * 100.0 if p_prev > 0 else 0.0
            dd_6m = ((p_now - float(c_m.max())) / float(c_m.max())) * 100.0 if float(c_m.max()) > 0 else 0.0
            macro_out[m_tk] = {"prezzo": p_now, "chg_1d": chg_1d, "dd_6m": dd_6m}

    prezzi_alert = {}
    for a_tk in lista_tickers_alert:
        df_a = _get_s(a_tk)
        if not df_a.empty:
            prezzi_alert[a_tk] = float(df_a["Close"].astype(float).iloc[-1])

    df_spy = _get_s("^GSPC")
    c_spy = df_spy["Close"].astype(float) if len(df_spy) >= 25 else pd.Series(dtype=float)

    settori_rows = []
    for s_tk in settori_list:
        df_s = _get_s(s_tk)
        if len(df_s) >= 25:
            c_s = df_s["Close"].astype(float)
            h_s = df_s["High"].astype(float)
            l_s = df_s["Low"].astype(float)
            v_s = df_s["Volume"].astype(float) if "Volume" in df_s.columns else pd.Series(0.0, index=df_s.index)

            hl = (h_s - l_s).replace(0, np.nan)
            mf_m = (((c_s - l_s) - (h_s - c_s)) / hl).fillna(0.0) * v_s
            cmf = float((mf_m.rolling(20).sum() / v_s.rolling(20).sum().replace(0, np.nan)).iloc[-1]) if v_s.sum() > 0 else 0.0
            if np.isnan(cmf):
                cmf = 0.0

            rs_1m, rs_up = 0.0, False
            if not c_spy.empty:
                spy_al = c_spy.reindex(c_s.index).ffill().bfill()
                if len(spy_al) >= 22 and float(spy_al.iloc[-1]) > 0:
                    rs_l = c_s / spy_al
                    rs_up = bool(rs_l.iloc[-1] > rs_l.ewm(span=20, adjust=False).mean().iloc[-1])
                    rs_1m = float(((c_s.iloc[-1] / c_s.iloc[-22] - 1.0) - (spy_al.iloc[-1] / spy_al.iloc[-22] - 1.0)) * 100.0)

            score = (40.0 if rs_up else 0.0) + (min(30.0, rs_1m * 4.0) if rs_1m > 0 else 0.0) + (min(30.0, cmf * 120.0) if cmf > 0 else 0.0)
            settori_rows.append({
                "Ticker": s_tk,
                "Settore": ottieni_descrizione_ticker(s_tk).replace("USA — ", ""),
                "Score": round(max(0.0, min(100.0, score)), 1),
                "RS 1M %": round(rs_1m, 2),
                "CMF 20g": round(cmf, 2)
            })

    df_settori = pd.DataFrame(settori_rows).sort_values(by="Score", ascending=False).reset_index(drop=True) if settori_rows else pd.DataFrame()
    return macro_out, prezzi_alert, df_settori

@st.cache_data(ttl=900, show_spinner=False)
def carica_calendario_macro_3stelle():
    giorni_it = {0: "Lunedì", 1: "Martedì", 2: "Mercoledì", 3: "Giovedì", 4: "Venerdì"}
    bandiere = {
        "USD": "🇺🇸 USA (USD)", "EUR": "🇪🇺 Eurozona (EUR)", "GBP": "🇬🇧 UK (GBP)",
        "JPY": "🇯🇵 Giappone (JPY)", "CHF": "🇨🇭 Svizzera (CHF)", "CAD": "🇨🇦 Canada (CAD)",
        "AUD": "🇦🇺 Australia (AUD)", "NZD": "🇳🇿 Nuova Zelanda (NZD)", "CNY": "🇨🇳 Cina (CNY)"
    }
    oggi_it = pd.Timestamp.now(tz="Europe/Rome").normalize()
    righe_3s = []

    for url_x in ["https://faireconomy.media", "https://faireconomy.media"]:
        try:
            res_ff = requests.get(url_x, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            if res_ff.status_code == 200 and "<event>" in res_ff.text:
                root = ET.fromstring(res_ff.text)
                for ev in root.findall("event"):
                    if (ev.findtext("impact") or "").strip().lower() not in ("high", "red"):
                        continue
                    titolo_ev = (ev.findtext("title") or "").strip()
                    valuta = (ev.findtext("country") or "").strip().upper()
                    if not titolo_ev or valuta not in bandiere:
                        continue
                    data_raw = (ev.findtext("date") or "").strip()
                    ora_raw = (ev.findtext("time") or "").strip().lower()
                    dt_base = pd.to_datetime(data_raw, format="%m-%d-%Y", errors="coerce")
                    if pd.isna(dt_base):
                        continue
                    if ":" in ora_raw and ("am" in ora_raw or "pm" in ora_raw):
                        dt_full = pd.to_datetime(f"{dt_base.strftime('%Y-%m-%d')} {ora_raw}", errors="coerce")
                        dt_it = dt_full.tz_localize("America/New_York").tz_convert("Europe/Rome") if pd.notna(dt_full) else dt_base.tz_localize("Europe/Rome")
                        ora_str_it = dt_it.strftime("%H:%M") if pd.notna(dt_full) else ora_raw
                    else:
                        dt_it = dt_base.tz_localize("Europe/Rome")
                        ora_str_it = "Giornata"
                    if dt_it.weekday() >= 5:
                        continue
                    is_oggi = dt_it.normalize() == oggi_it
                    tab_g = f"🔥 OGGI ({dt_it.strftime('%d/%m')})" if is_oggi else f"📅 {giorni_it.get(dt_it.weekday(), '')} {dt_it.strftime('%d/%m')}"
                    righe_3s.append({
                        "Tab_Giorno": tab_g,
                        "Data_Ord": dt_it.strftime("%Y-%m-%d"),
                        "Ora (IT)": ora_str_it,
                        "Impatto": "⭐⭐⭐ ALTO",
                        "Area / Valuta": bandiere[valuta],
                        "Evento Macroeconomico (3 Stelle)": titolo_ev,
                        "Attuale": (ev.findtext("actual") or "—").strip() or "—",
                        "Previsto": (ev.findtext("forecast") or "—").strip() or "—",
                        "Precedente": (ev.findtext("previous") or "—").strip() or "—",
                    })
        except Exception:
            continue

    if not righe_3s:
        return pd.DataFrame()
    return pd.DataFrame(righe_3s).drop_duplicates(subset=["Data_Ord", "Area / Valuta", "Evento Macroeconomico (3 Stelle)"]).sort_values(by=["Data_Ord", "Ora (IT)"]).reset_index(drop=True)
def render_home():
    st.markdown("""
    <div style='padding: 2px 0 8px 0;'>
        <h1 style='margin:0; font-size: 1.95rem; color: #f8fafc;'>ANALISI QUANTISTICA DEI MERCATI</h1>
        <p style='margin:2px 0 0 0; color: #94a3b8; font-size: 13.5px;'>Sala Operativa Quantitativa, Monitor Alert & Rotazione Capitali</p>
    </div>
    """, unsafe_allow_html=True)

    @st.dialog("🤖 Palinsesto Scanner Automatici (Telegram)", width="large")
    def _mostra_info_scanner():
        df_bot_info = pd.DataFrame([
            {"Workflow GitHub": "Vigilante Alert TradingView Pro", "Orario (IT)": "Ogni 30 min (08:00–22:30)", "Funzione": "Rottura livelli, trendline, scadenze verticali, EMA 200 e Z-Score"},
            {"Workflow GitHub": "Sentinella Portafoglio Live & VIX", "Orario (IT)": "Al min :15 (09:15–22:15)", "Funzione": "Monitora posizioni_z.json (SL/TP), correlazione > 0.75 e spike VIX"},
            {"Workflow GitHub": "Radar POC Storico & Audit AI", "Orario (IT)": "17:45 (EU) | 22:15 (USA)", "Funzione": "Rimbalzi sul POC Storico (±2.5%) con Score ≥ 70"},
            {"Workflow GitHub": "Scanner Breakout Swing & 8-Pilastri", "Orario (IT)": "17:55 (EU) | 22:25 (USA)", "Funzione": "Rottura Swing High con Marubozu + picco RVOL + Score ≥ 75"},
        ])
        st.dataframe(df_bot_info, use_container_width=True, hide_index=True)

    h_top1, h_top2, h_top3 = st.columns([2.7, 0.75, 0.85])
    with h_top1:
        st.subheader("🧭 Panoramica Mercati, Cross Major, Alert & Calendario Macro")
    with h_top2:
        if st.button("🤖 Info Scanner", use_container_width=True, key="btn_info_scanner_home"):
            _mostra_info_scanner()
    with h_top3:
        if st.button("🔄 Aggiorna Dati Live", use_container_width=True, key="btn_refresh_home"):
            carica_dati_home_live.clear()
            carica_calendario_macro_3stelle.clear()
            st.rerun()

    db_alert_home, _, _ = gestisci_alert_cloud(azione="leggi")
    db_pf_home = carica_json_cloud("posizioni_z.json")

    tickers_con_alert = [str(v.get("Ticker", "")).strip().upper() for v in db_alert_home.values() if isinstance(v, dict) and v.get("Stato") == "ATTIVO" and v.get("Ticker")]
    posizioni_reali_home = [v for v in db_pf_home.values() if isinstance(v, dict) and v.get("Direzione") in ["LONG", "SHORT"] and v.get("Ticker_Puro")]
    tickers_pf_home = [str(p.get("Ticker_Puro", "")).strip().upper() for p in posizioni_reali_home]
    tutti_tickers_home = tuple(dict.fromkeys(tickers_con_alert + tickers_pf_home))

    with st.spinner("Sincronizzazione indici macro, valute e flussi settoriali..."):
        macro_dati, prezzi_al_map, df_settori_h = carica_dati_home_live(tutti_tickers_home)

    @st.dialog("📊 Radiografia Quantitativa Rapida", width="large")
    def _apri_scheda_macro_rapida(simbolo_m, titolo_m):
        st.markdown(f"### {titolo_m} (`{simbolo_m}`)")
        df_q = yf.download(tickers=simbolo_m, period="5y", interval="1d", auto_adjust=False, multi_level_index=False, progress=False)
        if df_q is None or df_q.empty or len(df_q) < 60:
            st.error("❌ Dati storici non sufficienti.")
            return
        df_q.columns = [str(c).strip() for c in df_q.columns]
        c_s = df_q["Close"].astype(float).dropna()
        dec = 4 if ("=X" in simbolo_m or ("-USD" in simbolo_m and float(c_s.iloc[-1]) < 10)) else 2
        p_now = float(c_s.iloc[-1])
        poc_st, _, _, _, _ = calc_vp(df_q, div=80)
        ema200 = c_s.ewm(span=200, adjust=False).mean()
        st.info(f"Prezzo: **{p_now:.{dec}f}** | EMA 200: **{float(ema200.iloc[-1]):.{dec}f}** | POC 5Y: **{poc_st:.{dec}f}**")
        df_p = df_q.tail(252)
        fig_pop = grp.Figure(data=[grp.Candlestick(x=df_p.index, open=df_p["Open"], high=df_p["High"], low=df_p["Low"], close=df_p["Close"])])
        fig_pop.add_trace(grp.Scatter(x=df_p.index, y=ema200.reindex(df_p.index), mode="lines", line=dict(color="#f59e0b", width=1.6)))
        if poc_st:
            fig_pop.add_hline(y=poc_st, line_color="#ef4444", line_width=1.8)
        fig_pop.update_layout(template="plotly_dark", height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False, showlegend=False)
        st.plotly_chart(fig_pop, use_container_width=True)
        if st.button("🧪 Apri in TradingView Pro", type="primary", use_container_width=True):
            st.session_state["tv_test_tk"] = simbolo_m
            naviga_a("🧪 TradingView Pro")
            st.rerun()

    st.markdown("""<style>div[class*="st-key-lente_"] button { background: transparent !important; border: none !important; padding: 0 4px !important; min-height: 0 !important; height: 22px !important; font-size: 14px !important; }</style>""", unsafe_allow_html=True)

    def _render_card_macro_lente(tk_sym, lbl_titolo, val_str, delta_str, key_suffix, is_vix=False):
        key_pulita = re.sub(r"[^a-zA-Z0-9]", "", f"{key_suffix}_{tk_sym}")
        if st.button(f"{lbl_titolo}  🔍", key=f"lente_{key_pulita}"):
            _apri_scheda_macro_rapida(tk_sym, lbl_titolo)
        st.metric(label=lbl_titolo, label_visibility="collapsed", value=val_str, delta=delta_str if val_str != "N/D" else "N/D", delta_color="inverse" if is_vix else ("normal" if val_str != "N/D" else "off"))

    st.markdown("##### 🌍 1. Termometro Macro & Volatilità Globale")
    cols_macro = st.columns(4)
    for idx_mc, (tk_m, lbl_m, is_vix) in enumerate([("^GSPC", "🇺🇸 S&P 500", False), ("^VIX", "⚡ Indice VIX", True), ("FTSEMIB.MI", "🇮🇹 FTSE MIB", False), ("BTC-USD", "🪙 Bitcoin (BTC)", False)]):
        with cols_macro[idx_mc]:
            info_m = macro_dati.get(tk_m)
            if info_m:
                p_m = info_m["prezzo"]
                _render_card_macro_lente(tk_m, lbl_m, f"{p_m:,.2f}" if p_m < 10000 else f"{p_m:,.0f}", f"{info_m['chg_1d']:+.2f}% | DD 6M: {info_m['dd_6m']:.1f}%", "mc", is_vix=is_vix)
            else:
                _render_card_macro_lente(tk_m, lbl_m, "N/D", "", "mc", is_vix=is_vix)

    st.markdown("##### 💱 Matrice Valute & Correlazioni Speculari")
    cols_fx_top = st.columns(5)
    for idx_ft, (tk_ft, lbl_ft, dec_ft) in enumerate([("EURUSD=X", "🇪🇺/🇺🇸 EUR/USD", 4), ("GBPUSD=X", "🇬🇧/🇺🇸 GBP/USD", 4), ("AUDUSD=X", "🇦🇺/🇺🇸 AUD/USD", 4), ("NZDUSD=X", "🇳🇿/🇺🇸 NZD/USD", 4), ("DX-Y.NYB", "💵 Dollar Index", 2)]):
        with cols_fx_top[idx_ft]:
            info_ft = macro_dati.get(tk_ft)
            _render_card_macro_lente(tk_ft, lbl_ft, f"{info_ft['prezzo']:.{dec_ft}f}" if info_ft else "N/D", f"{info_ft['chg_1d']:+.2f}% oggi" if info_ft else "", "fxt")

    cols_fx_bot = st.columns(5)
    for idx_fb, (tk_fb, lbl_fb, dec_fb) in enumerate([("CHF=X", "🇺🇸/🇨🇭 USD/CHF", 4), ("JPY=X", "🇺🇸/🇯🇵 USD/JPY", 2), ("CAD=X", "🇺🇸/🇨🇦 USD/CAD", 4), ("EURCHF=X", "🇪🇺/🇨🇭 EUR/CHF", 4), ("FXE", "🇪🇺 Euro ETF (FXE)", 2)]):
        with cols_fx_bot[idx_fb]:
            info_fb = macro_dati.get(tk_fb)
            _render_card_macro_lente(tk_fb, lbl_fb, f"{info_fb['prezzo']:.{dec_fb}f}" if info_fb else "N/D", f"{info_fb['chg_1d']:+.2f}% oggi" if info_fb else "", "fxb")
    st.markdown("---")
    col_left_home, col_right_home = st.columns([1.25, 1.0])

    with col_left_home:
        st.markdown("##### ⚖️ Sintesi Portafoglio Live (Posizioni Reali)")
        if posizioni_reali_home:
            long_h = short_h = pnl_tot_h = 0.0
            for p_h in posizioni_reali_home:
                tk_h = str(p_h.get("Ticker_Puro", "")).strip().upper()
                qty_h, p_carico = float(p_h.get("Taglia_Pz", 0.0)), float(p_h.get("Prezzo_Ingresso", 0.0))
                p_live_h = prezzi_al_map.get(tk_h, p_carico)
                noz_h = qty_h * p_live_h
                if p_h.get("Direzione") == "LONG":
                    long_h += noz_h
                    pnl_tot_h += (p_live_h - p_carico) * qty_h
                else:
                    short_h += noz_h
                    pnl_tot_h += (p_carico - p_live_h) * qty_h
            pf1, pf2, pf3 = st.columns(3)
            pf1.metric("Posizioni Reali", f"{len(posizioni_reali_home)} attive", f"L: {long_h:,.0f} | S: {short_h:,.0f}", delta_color="off")
            pf2.metric("Gross / Net Exp.", f"{long_h + short_h:,.0f}", f"Net: {long_h - short_h:+,.0f}", delta_color="off")
            pf3.metric("PnL Aperto Live", f"{pnl_tot_h:+,.2f}", "Prezzi live", delta_color="normal")
        else:
            st.info("📭 Nessuna posizione reale aperta in `posizioni_z.json`.")

        if st.button("⚖️ Apri Gestione Portafoglio Live", use_container_width=True, key="home_btn_open_pf"):
            naviga_a("⚖️ Gestione Portafoglio Live (Gross/Net & Corr)")
            st.rerun()

        st.markdown("##### 🚨 2. Centro Allarmi & Scadenze Temporali")
        righe_alert_home = []
        oggi_dt = pd.Timestamp.now().normalize()
        for k_a, v_a in db_alert_home.items():
            if isinstance(v_a, dict) and v_a.get("Stato") == "ATTIVO":
                tk_a = str(v_a.get("Ticker", "")).upper()
                tipo_a = str(v_a.get("Tipo_Geometria", "")).lower()
                if tipo_a == "vertical":
                    data_scad = pd.to_datetime(str(v_a.get("x0", ""))[:10], errors="coerce")
                    gg_manc = int((data_scad - oggi_dt).days) if pd.notna(data_scad) else 999
                    righe_alert_home.append({"Urgenza": f"⏳ TRA {gg_manc} GG", "Ticker": tk_a, "Tipo": "TEMPO", "Regola": v_a.get("Regola", ""), "Distanza": f"{gg_manc} gg", "_ord": abs(gg_manc)})
                else:
                    target_p = float(v_a.get("y0", 0.0))
                    curr_p = prezzi_al_map.get(tk_a, 0.0)
                    dist_pct = ((target_p - curr_p) / curr_p * 100.0) if (curr_p > 0 and target_p > 0) else 50.0
                    righe_alert_home.append({"Urgenza": "🚨 VICINO" if abs(dist_pct) <= 1.5 else "🟢 ATTIVO", "Ticker": tk_a, "Tipo": tipo_a.upper(), "Regola": v_a.get("Regola", ""), "Distanza": f"{dist_pct:+.2f}%" if curr_p > 0 else f"{target_p:.2f}", "_ord": abs(dist_pct)})

        if righe_alert_home:
            df_al_h = pd.DataFrame(righe_alert_home).sort_values(by="_ord").drop(columns=["_ord"]).reset_index(drop=True)
            st.dataframe(df_al_h, use_container_width=True, hide_index=True, height=260)
        else:
            st.info("📭 Nessun alert attivo trovato.")

    with col_right_home:
        st.markdown("##### 💰 3. Radar Rotazione Settoriale (Dove Entrano i Soldi)")
        if not df_settori_h.empty:
            fig_sec_h = grp.Figure()
            df_plot_s = df_settori_h.iloc[::-1]
            bar_cols = ["#22c55e" if sc >= 60 else ("#38bdf8" if sc >= 40 else "#ef4444") for sc in df_plot_s["Score"]]
            fig_sec_h.add_trace(grp.Bar(
                x=df_plot_s["Score"], y=df_plot_s["Ticker"] + " — " + df_plot_s["Settore"].str.slice(0, 18),
                orientation="h", marker_color=bar_cols,
                text=[f"{int(s)}/100 ({r:+.1f}%)" for s, r in zip(df_plot_s["Score"], df_plot_s["RS 1M %"])], textposition="auto"
            ))
            fig_sec_h.update_layout(template="plotly_dark", height=340, margin=dict(l=10, r=15, t=10, b=10), xaxis=dict(title="Smart Money Score (0–100)", range=[0, 105]))
            st.plotly_chart(fig_sec_h, use_container_width=True, key="home_sector_rotation_chart")

    st.markdown("---")
    st.markdown("##### 📰 4. Calendario Macroeconomico Dinamico — Solo News ⭐⭐⭐")
    df_macro_3s = carica_calendario_macro_3stelle()
    if not df_macro_3s.empty:
        giorni_disp = list(dict.fromkeys(df_macro_3s["Tab_Giorno"].tolist()))
        tabs_g = st.tabs(giorni_disp)
        for tab_g, nome_tab_g in zip(tabs_g, giorni_disp):
            with tab_g:
                df_g_sel = df_macro_3s[df_macro_3s["Tab_Giorno"] == nome_tab_g][["Ora (IT)", "Impatto", "Area / Valuta", "Evento Macroeconomico (3 Stelle)", "Attuale", "Previsto", "Precedente"]].reset_index(drop=True)
                st.dataframe(df_g_sel, use_container_width=True, hide_index=True, height=min(280, 42 + len(df_g_sel) * 36))
    else:
        st.info("✅ Nessun evento macroeconomico a 3 Stelle trovato per la finestra selezionata.")

    st.markdown("---")
    st.markdown("##### 🗂️ 5. Esplora i Laboratori Quantitativi per Categoria")

    HUB_CATEGORIE = [
        ("📊 Area Analisi Tecnica & Grafica", "Workstation grafiche, profili volumetrici, breakout Swing High e Smart Money Concepts.", [
            "🧪 TradingView Pro", "📁 Analisi Triple-POC", "🚀 Breakout Swing & Higher Low", "📐 Strategia CHoCH + BOS + Fibonacci"
        ]),
        ("🤖 Area Scanner & Verdetti AI", "Algoritmi decisionali multi-fattore, audit AI a 6 filtri, 8-Pilastri e compounder ≥20Y.", [
            "🎯 Radar POC & Audit AI", "🚦 Verdetto Quantitativo (Compra/Scarta)", "🧭 Scanner Quantitativo 8-Pilastri", "💤 Aziende da Coma"
        ]),
        ("💼 Area Portafoglio, Allocation & Bond", "Gestione esposizione Gross/Net, comparazione multi-asset dal 1950, Markowitz e BTP.", [
            "⚖️ Gestione Portafoglio Live (Gross/Net & Corr)", "📊 Comparazione Asset", "📈 Frontiera Efficiente Markowitz", "🏛️ Simulatore Obbligazioni & BTP"
        ]),
        ("📉 Area Rischio, Volatilità & Drawdown", "Modelli econometrici GARCH, curve Underwater, Recovery Rate % e calibrazione leva.", [
            "📉 Studio Drawdown & Futures", "📈 Analisi GARCH Volatilità", "📊 Dashboard Drawdown & Recovery"
        ]),
        ("🔬 Area Statistica, Regimi & Pattern", "Esponente di Hurst, Stagionalità T-Test, Shuffle, Pairs Trading, Trimestrali PEAD e Buyback.", [
            "🧭 Regime Hurst & Test ADF", "📅 Scanner Stagionalità & T-Test", "🔀 Test di Shuffle & Drift",
            "⚖️ Pairs Trading & Cointegrazione", "📊 Event Study Trimestrali (PEAD)", "💎 Edge Statistico Buyback"
        ]),
        ("🧪 Area Stress Test, AI & Esecuzione FinecoX", "Monte Carlo VaR, Random Forest, Walk-Forward, Screener VIX, Market Breadth, OMS & Glossario PDF.", [
            "🎲 Monte Carlo & Value at Risk", "🤖 Meta-Labeling AI (Random Forest)", "🔬 Walk-Forward & Deflated Sharpe",
            "🛡️ Screener Indici & VIX", "📉 Drop Giornaliero Cumulato", "🤖 Esecuzione OMS / EMS (Bracket API)", "📚 Accademia, Glossario & Manuali PDF"
        ]),
    ]

    for r_i in range(0, len(HUB_CATEGORIE), 3):
        cols_c = st.columns(3)
        for idx_c, (tit_cat, desc_cat, lista_m) in enumerate(HUB_CATEGORIE[r_i:r_i + 3]):
            with cols_c[idx_c]:
                n_st = len(lista_m)
                nomi_puliti = " • ".join([m.split(" ", 1)[1] for m in lista_m])
                st.markdown(f"""
                <div style='background: linear-gradient(145deg, rgba(15, 23, 42, 0.85) 0%, rgba(17, 24, 39, 0.95) 100%); border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 14px; padding: 16px; min-height: 175px; margin-bottom: 8px;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;'>
                        <span style='font-size: 15.5px; font-weight: 700; color: #38bdf8;'>{tit_cat}</span>
                        <span style='background: rgba(56, 189, 248, 0.15); color: #7dd3fc; font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 999px; white-space: nowrap;'>{n_st} Studi Attivi</span>
                    </div>
                    <div style='font-size: 13px; color: #cbd5e1; line-height: 1.45; margin-bottom: 10px;'>{desc_cat}</div>
                    <div style='font-size: 11.5px; color: #94a3b8; border-top: 1px solid rgba(148, 163, 184, 0.15); padding-top: 8px;'>📌 <b>Include:</b> {nomi_puliti}</div>
                </div>
                """, unsafe_allow_html=True)
                sel_hub = st.selectbox("Seleziona studio:", lista_m, label_visibility="collapsed", key=f"hub_sel_{r_i}_{idx_c}")
                if st.button(f"Apri {sel_hub.split(' ', 1)[1]} ➡️", type="primary", use_container_width=True, key=f"hub_go_{r_i}_{idx_c}"):
                    naviga_a(sel_hub)
                    st.rerun()
