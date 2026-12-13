import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as grp
from scipy import stats
from moduli.core import (
    GERARCHIA_MERCATI, scarica_paniere_universale, ottieni_descrizione_ticker,
    calc_vp, naviga_a, invia_a_oms_finecox,
    invia_messaggio_telegram_sbloccato, genera_report_pdf, T_ID
)

def _analizza_vp_momentum_inviolati(df_in, z_win=50):
    c = df_in["Close"].astype(float)
    ma = c.rolling(z_win).mean()
    sd = c.rolling(z_win).std().replace(0, 1e-6)
    z = (c - ma) / sd
    z_ma9 = z.rolling(9).mean()

    cross_up = (z > z_ma9) & (z.shift(1) <= z_ma9.shift(1)) & (z.shift(1) <= -0.5)
    idx_eventi = [i for i, flag in enumerate(cross_up.values) if flag and i >= z_win and i < len(df_in) - 60]

    ancore = []
    ultimo_i = -999
    for i in idx_eventi:
        if i - ultimo_i >= 180:
            ancore.append(i)
            ultimo_i = i

    vp_list = []
    tutti_inviolati = True
    for idx_start in ancore:
        df_sub = df_in.iloc[idx_start:]
        poc_v, vah_v, val_v, pr_bins, vl_bins = calc_vp(df_sub, div=80)
        if poc_v is None:
            continue
        c_sub = df_sub["Close"].astype(float)
        sopra_idx = np.where(c_sub.values > poc_v)[0]
        if len(sopra_idx) == 0:
            inviolato = False
        else:
            primo_sup = int(sopra_idx[0])
            prezzi_dopo = c_sub.iloc[primo_sup + 1:]
            inviolato = bool((prezzi_dopo > poc_v).all()) if len(prezzi_dopo) > 0 else True
        if not inviolato:
            tutti_inviolati = False
        vp_list.append({
            "data_start": df_in.index[idx_start], "poc": float(poc_v),
            "vah": float(vah_v), "val": float(val_v),
            "prices": pr_bins, "vols": vl_bins, "inviolato": inviolato
        })
    return vp_list, tutti_inviolati
def render_scanner_ai(scelta_modulo):

    # ==========================================================================
    # 1. MODULO: AZIENDE DA COMA (FILTRI & SCREENING)
    # ==========================================================================
    if scelta_modulo == "💤 Aziende da Coma":
        st.subheader("💤 Aziende da Coma — Compounder Secolari ≥20Y, VP Momentum & Studio Eccessi")

        cm_c1, cm_c2, cm_c3 = st.columns(3)
        with cm_c1:
            coma_macro = st.selectbox("1️⃣ Macro Mercato:", list(GERARCHIA_MERCATI.keys()), key="coma_macro_sel")
        with cm_c2:
            coma_borsa = st.selectbox("2️⃣ Borsa / Indice:", list(GERARCHIA_MERCATI[coma_macro].keys()), key=f"coma_borsa_{coma_macro}")
        with cm_c3:
            coma_cap = st.selectbox("3️⃣ Capitalizzazione:", GERARCHIA_MERCATI[coma_macro][coma_borsa], key=f"coma_cap_{coma_macro}_{coma_borsa}")

        coma_tickers_str, coma_fonte = scarica_paniere_universale(coma_macro, coma_borsa, coma_cap)
        st.caption(f"📌 **{coma_macro} — {coma_borsa} ({coma_cap})** | {coma_fonte}")

        f1, f2, f3, f4 = st.columns(4)
        coma_min_anni = f1.number_input("Storico Minimo (Anni):", min_value=10, max_value=40, value=20, step=1, key="coma_min_yrs")
        coma_min_wr5y = f2.slider("Rolling 5Y Positivi Min (%):", min_value=80, max_value=100, value=100, step=5, key="coma_wr5y_sl")
        coma_max_tk = f3.slider("Max Titoli da Scansionare:", min_value=20, max_value=500, value=100, step=20, key="coma_max_tk_sl")
        f4.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        coma_solo_promosse = f4.checkbox("✅ Solo Aziende Promosse", value=True, key="coma_chk_pass")

        coma_custom_tk = st.text_input(
            "Ticker specifici opzionali (vuoto = tutto il paniere):",
            value=st.session_state.get("coma_custom_in", ""),
            placeholder="Es: SO, HEI, WTW, FAST, CPRT, LIN, AME, APD, DCI, ORLY, APH",
            key="coma_custom_box"
        ).strip().upper()

        if st.button("💤 Avvia Screener 'Aziende da Coma'", type="primary", use_container_width=True, key="coma_btn_run"):
            lista_t = [t.strip().upper() for t in coma_custom_tk.split(",") if t.strip()] if coma_custom_tk else [t.strip().upper() for t in coma_tickers_str.split(",") if t.strip()][:coma_max_tk]
            min_gg = int(coma_min_anni * 252)
            risultati_cm = []
            barra = st.progress(0.0)

            for i in range(0, len(lista_t), 25):
                blocco = lista_t[i:i + 25]
                barra.progress(min(1.0, (i + len(blocco)) / max(1, len(lista_t))))
                try:
                    raw_cm = yf.download(tickers=blocco, period="max", interval="1d", group_by="ticker", auto_adjust=False, threads=False, progress=False)
                except Exception:
                    continue
                for tk in blocco:
                    try:
                        df_t = raw_cm[tk].dropna(subset=["Close", "High", "Low", "Volume"]) if isinstance(raw_cm.columns, pd.MultiIndex) else raw_cm.dropna(subset=["Close", "High", "Low", "Volume"])
                        if len(df_t) < min_gg:
                            continue
                        c_s = df_t["Close"].astype(float)
                        p_now = float(c_s.iloc[-1])
                        vp_list, tutti_inv = _analizza_vp_momentum_inviolati(df_t)
                        if not vp_list:
                            continue
                        roll_5y = ((((c_s / c_s.shift(1260)) ** (1.0 / 5.0)) - 1.0) * 100.0).dropna()
                        if roll_5y.empty:
                            continue
                        pct_pos_5y = float((roll_5y > 0).mean() * 100.0)
                        ma50, sd50 = c_s.rolling(50).mean(), c_s.rolling(50).std().replace(0, 1e-6)
                        z_now = float(((c_s - ma50) / sd50).iloc[-1])
                        dc = c_s.diff()
                        rsi_now = float((100.0 - (100.0 / (1.0 + dc.where(dc > 0, 0).rolling(14).mean() / (-dc.where(dc < 0, 0)).rolling(14).mean().replace(0, 1e-5)))).iloc[-1])
                        promossa = (len(vp_list) >= 2) and tutti_inv and (pct_pos_5y >= float(coma_min_wr5y))
                        risultati_cm.append({
                            "Ticker": tk, "Descrizione": ottieni_descrizione_ticker(tk),
                            "Esito": "✅ PROMOSSA" if promossa else "❌ SCARTATA", "_promossa": promossa,
                            "Anni": round(len(df_t) / 252.0, 1), "Prezzo": round(p_now, 2),
                            "VP Momentum": f"{len(vp_list)} VP ({'🟢 Mai Violati' if tutti_inv else '🔴 Perforati'})",
                            "Roll 5Y Pos %": round(pct_pos_5y, 1), "Min Roll 5Y %": round(float(roll_5y.min()), 2),
                            "Stato Eccesso": "💤 IN COMA (Opportunità)" if (z_now <= -1.2 or rsi_now <= 40) else ("🔥 ECCESSO EUFORICO" if z_now >= 1.8 else "🟢 EQUILIBRIO"),
                            "Z-Score (50)": round(z_now, 2), "RSI (14)": round(rsi_now, 1)
                        })
                    except Exception:
                        continue
            barra.empty()
            st.session_state["coma_df_cache"] = pd.DataFrame(risultati_cm) if risultati_cm else pd.DataFrame()
        # ======================================================================
        # TABELLA, PDF & GRAFICO SINCRONIZZATO AZIENDE DA COMA
        # ======================================================================
        if "coma_df_cache" in st.session_state and not st.session_state["coma_df_cache"].empty:
            df_all = st.session_state["coma_df_cache"]
            df_v = df_all[df_all["_promossa"]].copy() if coma_solo_promosse else df_all.copy()
            df_v = df_v.sort_values(by=["_promossa", "Z-Score (50)"], ascending=[False, True]).reset_index(drop=True)
            st.success(f"✅ Trovate **{int(df_all['_promossa'].sum())}** aziende promosse su **{len(df_all)}** con ≥{coma_min_anni} anni.")

            if not df_v.empty:
                pdf_cm = genera_report_pdf(
                    "REPORT SCREENER AZIENDE DA COMA",
                    f"Filtro >= {coma_min_anni}Y + VP Momentum Inviolati + Rolling 5Y",
                    [("Criteri Applicati", "Storico >= 20 anni, Volume Profile ancorati ai cambi di momentum con POC mai violati dal prezzo e Rolling Returns 5Y positivi.")],
                    {"Classifica Aziende": df_v.drop(columns=["_promossa"])}
                )
                st.download_button("📄 Scarica Report Screener (PDF)", data=pdf_cm, file_name="Report_Aziende_da_Coma.pdf", mime="application/pdf")

                ev_cm = st.dataframe(df_v.drop(columns=["_promossa"]), use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="coma_tab_new")
                sel_cm = ev_cm.get("selection", {}).get("rows", []) if isinstance(ev_cm, dict) else getattr(ev_cm.selection, "rows", [])
                idx_s = sel_cm[0] if (len(sel_cm) > 0 and sel_cm[0] < len(df_v)) else 0
                tk_foc = str(df_v.iloc[idx_s]["Ticker"])

                c_h1, c_h2, c_h3 = st.columns([2.1, 1.0, 1.1])
                c_h1.markdown(f"#### 🔍 Radiografia Sincronizzata: **{tk_foc}**")
                scala_log_cm = c_h2.checkbox("📐 Scala Logaritmica", value=False, key=f"log_cm_{tk_foc}")
                if c_h3.button(f"🧪 Apri {tk_foc} in TradingView Pro", type="primary", use_container_width=True):
                    st.session_state["tv_test_tk"] = tk_foc
                    naviga_a("🧪 TradingView Pro")
                    st.rerun()

                df_fc = yf.download(tickers=tk_foc, period="max", interval="1d", auto_adjust=False, multi_level_index=False, progress=False).dropna(subset=["Close", "High", "Low", "Volume"])
                c_fc = df_fc["Close"].astype(float)
                c_fc = c_fc[c_fc > 0]
                df_fc = df_fc.loc[c_fc.index]
                vp_foc, _ = _analizza_vp_momentum_inviolati(df_fc)
                tot_gg = max(1, (c_fc.index.max() - c_fc.index.min()).days)
                roll_5y_f = ((((c_fc / c_fc.shift(1260)) ** (1.0 / 5.0)) - 1.0) * 100.0).reindex(c_fc.index)
                z_fc = ((c_fc - c_fc.rolling(50).mean()) / c_fc.rolling(50).std().replace(0, 1e-6)).reindex(c_fc.index)

                fig_cm = grp.Figure()
                fig_cm.add_trace(grp.Scatter(x=c_fc.index, y=c_fc, mode="lines", name="Prezzo", line=dict(color="#38bdf8", width=1.8), yaxis="y"))
                for k_v, it_v in enumerate(vp_foc):
                    d_anc, poc_l = it_v["data_start"], it_v["poc"]
                    col_p = "#22c55e" if it_v["inviolato"] else "#ef4444"
                    fig_cm.add_shape(type="line", x0=d_anc, x1=c_fc.index.max(), y0=poc_l, y1=poc_l, line=dict(color=col_p, width=1.8, dash="solid" if it_v["inviolato"] else "dot"), xref="x", yref="y")
                    fig_cm.add_annotation(x=c_fc.index.max(), y=poc_l, text=f"POC #{k_v+1} ({d_anc.strftime('%Y')}): {poc_l:.2f} {'✅' if it_v['inviolato'] else '❌'}", showarrow=False, xanchor="right", yshift=9, font=dict(color=col_p, size=9), xref="x", yref="y")
                    if it_v["vols"] and max(it_v["vols"]) > 0:
                        mv = max(it_v["vols"])
                        sb = max(1, len(it_v["vols"]) // 35)
                        for bi in range(0, len(it_v["vols"]), sb):
                            wd = int(max(1, (float(it_v["vols"][bi]) / mv) * (tot_gg * 0.08)))
                            fig_cm.add_shape(type="rect", x0=d_anc, x1=d_anc + pd.Timedelta(days=wd), y0=float(it_v["prices"][bi]), y1=float(it_v["prices"][min(bi + sb, len(it_v["vols"]) - 1)]), fillcolor="rgba(56,189,248,0.22)", line=dict(width=0), xref="x", yref="y")

                fig_cm.add_trace(grp.Scatter(x=roll_5y_f.index, y=roll_5y_f, mode="lines", name="Roll 5Y (%)", line=dict(color="#22c55e", width=1.8), fill="tozeroy", fillcolor="rgba(34,197,94,0.14)", yaxis="y2"))
                fig_cm.add_shape(type="line", x0=c_fc.index.min(), x1=c_fc.index.max(), y0=0, y1=0, line=dict(color="#ef4444", width=1.2, dash="dash"), xref="x", yref="y2")
                fig_cm.add_trace(grp.Scatter(x=z_fc.index, y=z_fc, mode="lines", name="Z-Score (50)", line=dict(color="#a855f7", width=1.8), yaxis="y3"))
                for zl, zc in [(2.0, "#ef4444"), (0.0, "rgba(255,255,255,0.3)"), (-1.5, "#22c55e")]:
                    fig_cm.add_shape(type="line", x0=c_fc.index.min(), x1=c_fc.index.max(), y0=zl, y1=zl, line=dict(color=zc, width=1.2, dash="dash"), xref="x", yref="y3")

                sp_cfg = dict(showspikes=True, spikemode="across+toaxis", spikesnap="cursor", spikedash="dash", spikecolor="rgba(148,163,184,0.9)", spikethickness=1)
                fig_cm.update_layout(
                    template="plotly_dark", height=760, margin=dict(l=20, r=20, t=20, b=20), dragmode="pan",
                    hovermode="x unified", spikedistance=-1, hoverdistance=-1, showlegend=False,
                    xaxis=dict(fixedrange=False, **sp_cfg),
                    yaxis=dict(domain=[0.56, 1.0], title="Prezzo", type="log" if scala_log_cm else "linear", fixedrange=False, **sp_cfg),
                    yaxis2=dict(domain=[0.28, 0.52], title="Roll 5Y (%)", fixedrange=False, **sp_cfg),
                    yaxis3=dict(domain=[0.0, 0.24], title="Z-Score (50)", fixedrange=False, **sp_cfg),
                )
                st.plotly_chart(fig_cm, use_container_width=True, key=f"chart_cm_new_{tk_foc}_{scala_log_cm}", config={"scrollZoom": True})
    # ==========================================================================
    # 2. MODULO: SCANNER QUANTITATIVO 8-PILASTRI (CON EXPORT PDF)
    # ==========================================================================
    elif scelta_modulo == "🧭 Scanner Quantitativo 8-Pilastri":
        st.subheader("🧭 Scanner Quantitativo 8-Pilastri — Verdetto Unificato (Score 0–100)")

        s8_c1, s8_c2, s8_c3 = st.columns(3)
        s8_macro = s8_c1.selectbox("1️⃣ Macro Mercato:", list(GERARCHIA_MERCATI.keys()), key="s8_mac_n")
        s8_borsa = s8_c2.selectbox("2️⃣ Borsa / Indice:", list(GERARCHIA_MERCATI[s8_macro].keys()), key=f"s8_bor_n_{s8_macro}")
        s8_cap = s8_c3.selectbox("3️⃣ Categoria:", GERARCHIA_MERCATI[s8_macro][s8_borsa], key=f"s8_cap_n_{s8_macro}_{s8_borsa}")

        s8_tk_str, s8_fonte = scarica_paniere_universale(s8_macro, s8_borsa, s8_cap)
        st.caption(f"📌 **{s8_macro} — {s8_borsa}** | {s8_fonte}")

        p1, p2, p3 = st.columns(3)
        s8_max_tk = p1.slider("Max Titoli:", 10, 150, 35, 5, key="s8_max_n")
        s8_cap_op = p2.number_input("Capitale ($/€):", 500, 1000000, 10000, 500, key="s8_cap_op_n")
        s8_risk = p3.slider("Rischio %:", 0.5, 3.0, 1.0, 0.25, key="s8_risk_n")
        s8_custom = st.text_input("Ticker specifici (vuoto = paniere):", value=st.session_state.get("s8_custom_tk_in", ""), key="s8_cust_n").strip().upper()

        if st.button("🧭 Avvia Scansione 8-Pilastri", type="primary", use_container_width=True, key="s8_run_n"):
            lista_s8 = [t.strip().upper() for t in s8_custom.split(",") if t.strip()] if s8_custom else [t.strip().upper() for t in s8_tk_str.split(",") if t.strip()][:s8_max_tk]
            rischio_usd = float(s8_cap_op) * (float(s8_risk) / 100.0)
            rng = np.random.default_rng(42)
            rows_8 = []
            barra = st.progress(0.0)

            for i in range(0, len(lista_s8), 25):
                blocco = lista_s8[i:i + 25]
                barra.progress(min(1.0, (i + len(blocco)) / max(1, len(lista_s8))))
                try:
                    raw_8 = yf.download(tickers=blocco, period="5y", interval="1d", group_by="ticker", auto_adjust=False, threads=False, progress=False)
                except Exception:
                    continue
                for tk in blocco:
                    try:
                        df_t = raw_8[tk].dropna(subset=["Close", "High", "Low", "Volume"]) if isinstance(raw_8.columns, pd.MultiIndex) else raw_8.dropna(subset=["Close", "High", "Low", "Volume"])
                        if len(df_t) < 260:
                            continue
                        c_s, h_s, l_s = df_t["Close"].astype(float), df_t["High"].astype(float), df_t["Low"].astype(float)
                        p_now = float(c_s.iloc[-1])

                        c_1y = c_s.tail(252)
                        n_ath = int(((c_1y >= c_1y.cummax()) & (c_1y > c_1y.shift(1).fillna(0))).sum())
                        pt1 = 15 if n_ath >= 15 else (8 if n_ath >= 5 else 0)

                        sma200 = float(c_s.rolling(200).mean().iloc[-1])
                        dist_sma = ((p_now - sma200) / sma200) * 100.0
                        pt2 = 15 if 0 <= dist_sma <= 35 else (7 if dist_sma > -15 else 0)

                        pst, _, _, _, _ = calc_vp(df_t, div=70)
                        p90, _, _, _, _ = calc_vp(df_t.tail(90), div=50)
                        pt3 = 20 if (pst and p90 and p_now >= pst and p_now >= p90) else (10 if (pst and p_now >= pst) else 0)

                        lp = np.log(c_s.tail(126).values)
                        lgs = range(10, 35)
                        tau = [max(1e-8, float(np.std(lp[lg:] - lp[:-lg]))) for lg in lgs]
                        hurst = float(np.clip(np.polyfit(np.log(list(lgs)), np.log(tau), 1)[0] * 2.0, 0.05, 0.95))
                        pt4 = 15 if hurst > 0.55 else (12 if hurst < 0.45 else 5)

                        lr = np.log(c_s / c_s.shift(1)).dropna().values
                        mu_a, var_a = float(np.mean(lr)) * 252.0, (float(np.std(lr)) ** 2) * 252.0
                        g_erg = (mu_a - 0.5 * var_a) * 100.0
                        pt5 = 15 if g_erg > 10 else (8 if g_erg > 0 else 0)

                        tr = pd.concat([h_s - l_s, (h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()], axis=1).max(axis=1)
                        atr = float(tr.rolling(14).mean().bfill().iloc[-1])
                        sl_p, tp_p = max(0.01, p_now - 1.5 * atr), p_now + 3.0 * atr
                        sim = rng.choice(lr, size=(20, 400), replace=True)
                        pup = float(np.mean((p_now * np.exp(np.sum(sim, axis=0))) > p_now) * 100.0)
                        pt6 = 20 if pup >= 54 else (10 if pup >= 50 else 0)

                        score_tot = pt1 + pt2 + pt3 + pt4 + pt5 + pt6
                        verd = "🟢 ENTRA" if score_tot >= 75 else ("🟡 ATTENDI" if score_tot >= 55 else "🔴 SCARTA")
                        rows_8.append({
                            "Ticker": tk, "Verdetto": verd, "Score": score_tot,
                            "Prezzo": round(p_now, 2), "Stop Loss": round(sl_p, 2), "Take Profit": round(tp_p, 2),
                            "Taglia (Pz)": round(rischio_usd / max(0.01, p_now - sl_p), 2),
                            "ATH 1Y": n_ath, "Dist SMA200 %": round(dist_sma, 1),
                            "Hurst": round(hurst, 2), "Prob MC 20g": f"{pup:.0f}%"
                        })
                    except Exception:
                        continue
            barra.empty()
            st.session_state["s8_cache_new"] = pd.DataFrame(rows_8).sort_values(by="Score", ascending=False).reset_index(drop=True) if rows_8 else pd.DataFrame()

        if "s8_cache_new" in st.session_state and not st.session_state["s8_cache_new"].empty:
            df8 = st.session_state["s8_cache_new"]
            pdf_8 = genera_report_pdf("CLASSIFICA SCANNER QUANTITATIVO 8-PILASTRI", f"Paniere: {s8_macro} — {s8_borsa}", [("Sintesi Screening", f"Titoli analizzati: {len(df8)}. Soglia ingresso: Score >= 75.")], {"Ranking Operativo": df8.head(25)})
            st.download_button("📄 Esporta Classifica 8-Pilastri (PDF)", data=pdf_8, file_name="Scanner_8_Pilastri.pdf", mime="application/pdf")
            ev8 = st.dataframe(df8, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="s8_tab_new")
            sel8 = ev8.get("selection", {}).get("rows", []) if isinstance(ev8, dict) else getattr(ev8.selection, "rows", [])
            if len(sel8) > 0 and sel8[0] < len(df8):
                r_sel = df8.iloc[sel8[0]]
                c_b1, c_b2 = st.columns(2)
                if c_b1.button(f"🧪 Grafico TradingView ({r_sel['Ticker']})", use_container_width=True):
                    st.session_state["tv_test_tk"] = r_sel["Ticker"]
                    naviga_a("🧪 TradingView Pro")
                    st.rerun()
                if c_b2.button(f"🇮🇹 Ticket FinecoX ({r_sel['Ticker']})", type="primary", use_container_width=True):
                    invia_a_oms_finecox(r_sel["Ticker"], r_sel["Prezzo"], r_sel["Stop Loss"], r_sel["Take Profit"], r_sel["Taglia (Pz)"])
                    st.rerun()
    # ==========================================================================
    # 3. MODULO: VERDETTO QUANTITATIVO UNIFICATO (7 STUDI + SCHEDA PDF)
    # ==========================================================================
    elif scelta_modulo == "🚦 Verdetto Quantitativo (Compra/Scarta)":
        st.subheader("🚦 Verdetto Quantitativo Unificato — Comprare o Non Comprare?")

        vc1, vc2, vc3 = st.columns(3)
        v_ticker = vc1.text_input("Ticker da Giudicare:", value=st.session_state.pop("verdetto_jump_tk", "NVDA"), key="v_tk_n").strip().upper()
        v_cap = vc2.number_input("Capitale ($/€):", 500, 1000000, 10000, 500, key="v_cap_n")
        v_risk = vc3.slider("Rischio %:", 0.5, 3.0, 1.0, 0.25, key="v_risk_n")

        if st.button("🚦 Analizza i 7 Studi & Genera Verdetto", type="primary", use_container_width=True, key="v_run_n"):
            df_v = yf.download(tickers=v_ticker, period="5y", interval="1d", auto_adjust=False, multi_level_index=False, progress=False)
            if df_v is None or len(df_v) < 260:
                st.error("❌ Storico insufficiente.")
                return
            df_v.columns = [str(c).strip() for c in df_v.columns]
            c_s, h_s, l_s = df_v["Close"].astype(float).dropna(), df_v["High"].astype(float), df_v["Low"].astype(float)
            p_att, p_ini = float(c_s.iloc[-1]), float(c_s.iloc[0])
            lr = np.log(c_s / c_s.shift(1)).dropna().values

            cagr = ((p_att / p_ini) ** (252.0 / len(lr)) - 1.0) * 100.0
            _, pv_d = stats.ttest_1samp(lr, 0.0)
            mu_a, var_a = float(np.mean(lr)) * 252.0, (float(np.std(lr)) ** 2) * 252.0
            g_erg = (mu_a - 0.5 * var_a) * 100.0
            erg_idx = (g_erg / (mu_a * 100.0)) if mu_a > 0 else 0.0

            lp = np.log(c_s.tail(126).values)
            lgs = range(10, 40)
            tau = [max(1e-8, float(np.std(lp[lg:] - lp[:-lg]))) for lg in lgs]
            hurst = float(np.clip(np.polyfit(np.log(list(lgs)), np.log(tau), 1)[0] * 2.0, 0.05, 0.95))

            ema200 = float(c_s.ewm(span=200, adjust=False).mean().iloc[-1])
            poc_st, _, _, _, _ = calc_vp(df_v, div=100)
            poc_90, _, _, _, _ = calc_vp(df_v.tail(90), div=80)
            tr = pd.concat([h_s - l_s, (h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()], axis=1).max(axis=1)
            atr = float(tr.rolling(14).mean().bfill().iloc[-1])

            sl_p, tp_p = p_att - 1.5 * atr, p_att + 3.0 * atr
            pz = (float(v_cap) * (float(v_risk) / 100.0)) / max(0.01, p_att - sl_p)

            pt1 = 25 if (cagr > 0 and pv_d < 0.05) else (12 if cagr > 0 else 0)
            pt2 = 20 if erg_idx >= 0.50 else (10 if g_erg > 0 else 0)
            pt3 = 20 if hurst > 0.55 else (15 if hurst < 0.45 else 5)
            pt4 = 20 if (p_att > ema200 and poc_st and p_att >= poc_st) else 5
            pt5 = 15 if (poc_90 and p_att >= poc_90) else 5
            score = pt1 + pt2 + pt3 + pt4 + pt5

            if score >= 75:
                st.success(f"## 🟢 SÌ, COMPRA ({v_ticker} | Score: {score}/100)")
            elif score >= 55:
                st.warning(f"## 🟡 ATTENDI CONFERMA ({v_ticker} | Score: {score}/100)")
            else:
                st.error(f"## 🔴 NON COMPRARE ({v_ticker} | Score: {score}/100)")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Score Finale", f"{score}/100")
            m2.metric("Entry & Taglia", f"{p_att:.2f}", f"{pz:.2f} Pz")
            m3.metric("Stop Loss (1.5x ATR)", f"{sl_p:.2f}")
            m4.metric("Take Profit (3.0x ATR)", f"{tp_p:.2f}")

            df_aud = pd.DataFrame([
                {"Pilastro": "1. Drift & CAGR", "Dato": f"{cagr:+.1f}% (p={pv_d:.4f})", "Punti": f"{pt1}/25"},
                {"Pilastro": "2. Indice Ergodicità", "Dato": f"{erg_idx:.2f}", "Punti": f"{pt2}/20"},
                {"Pilastro": "3. Regime Hurst (126g)", "Dato": f"H = {hurst:.2f}", "Punti": f"{pt3}/20"},
                {"Pilastro": "4. EMA 200 & POC Storico", "Dato": f"EMA200: {ema200:.2f} | POC: {poc_st:.2f}", "Punti": f"{pt4}/20"},
                {"Pilastro": "5. POC Recente (90g)", "Dato": f"POC 90g: {poc_90:.2f}", "Punti": f"{pt5}/15"},
            ])
            st.dataframe(df_aud, use_container_width=True, hide_index=True)

            pdf_v = genera_report_pdf(
                f"SCHEDA VERDETTO QUANTITATIVO: {v_ticker}",
                f"Score Complessivo: {score}/100 | Prezzo: {p_att:.2f}",
                [("Piano Operativo", f"Entry: {p_att:.2f} | Stop Loss: {sl_p:.2f} | Take Profit: {tp_p:.2f} | Taglia: {pz:.2f} Pz")],
                {"Audit dei Pilastri": df_aud}
            )
            st.download_button(f"📄 Scarica Scheda PDF ({v_ticker})", data=pdf_v, file_name=f"Verdetto_{v_ticker}.pdf", mime="application/pdf")
    # ==========================================================================
    # 4. MODULO: RADAR POC STORICO (±2%) & AUDIT AI
    # ==========================================================================
    elif scelta_modulo == "🎯 Radar POC & Audit AI":
        st.subheader("🎯 Radar Rimbalzi POC Storico (±2%) & Audit AI")

        c1, c2, c3 = st.columns(3)
        r_macro = c1.selectbox("1️⃣ Macro Mercato:", list(GERARCHIA_MERCATI.keys()), key="rad_mac_n")
        r_borsa = c2.selectbox("2️⃣ Borsa / Indice:", list(GERARCHIA_MERCATI[r_macro].keys()), key=f"rad_bor_n_{r_macro}")
        r_cap = c3.selectbox("3️⃣ Categoria:", GERARCHIA_MERCATI[r_macro][r_borsa], key=f"rad_cap_n_{r_macro}_{r_borsa}")

        f1, f2 = st.columns(2)
        toll_poc = f1.slider("Tolleranza POC Storico (±%):", 0.5, 5.0, 2.0, 0.5, key="rad_toll_n")
        invia_tg = f2.checkbox("📲 Invia Alert su Telegram", value=False, key="rad_tg_n")

        tk_str_r, fonte_r = scarica_paniere_universale(r_macro, r_borsa, r_cap)
        st.caption(f"📌 **{r_macro} — {r_borsa}** | {fonte_r}")

        if st.button("🎯 Scansiona Titoli sul POC Storico", type="primary", use_container_width=True, key="rad_run_n"):
            lista_r = [t.strip().upper() for t in tk_str_r.split(",") if t.strip()][:100]
            trovati_r = []
            barra = st.progress(0.0)
            for i in range(0, len(lista_r), 25):
                blocco = lista_r[i:i + 25]
                barra.progress(min(1.0, (i + len(blocco)) / max(1, len(lista_r))))
                try:
                    raw_r = yf.download(tickers=blocco, period="max", interval="1d", group_by="ticker", auto_adjust=False, threads=False, progress=False)
                except Exception:
                    continue
                for tk in blocco:
                    try:
                        df_t = raw_r[tk].dropna(subset=["Close", "High", "Low", "Volume"]) if isinstance(raw_r.columns, pd.MultiIndex) else raw_r.dropna(subset=["Close", "High", "Low", "Volume"])
                        if len(df_t) < 60:
                            continue
                        p_now = float(df_t["Close"].astype(float).iloc[-1])
                        ath = float(df_t["High"].astype(float).max())
                        poc_s, _, _, _, _ = calc_vp(df_t, div=100)
                        if not poc_s:
                            continue
                        dist_p = ((p_now - poc_s) / poc_s) * 100.0
                        if abs(dist_p) <= float(toll_poc):
                            trovati_r.append({
                                "Ticker": tk, "Nome": ottieni_descrizione_ticker(tk),
                                "Prezzo": round(p_now, 2), "POC Storico": round(poc_s, 2),
                                "Distanza %": round(dist_p, 2), "DD ATH %": round(((p_now - ath) / ath) * 100.0, 1)
                            })
                    except Exception:
                        continue
            barra.empty()
            st.session_state["radar_cache_n"] = pd.DataFrame(trovati_r) if trovati_r else pd.DataFrame()

        if "radar_cache_n" in st.session_state and not st.session_state["radar_cache_n"].empty:
            df_rad = st.session_state["radar_cache_n"]
            st.success(f"✅ Trovati **{len(df_rad)} titoli** in area ±{toll_poc}% sul POC Storico!")
            st.dataframe(df_rad, use_container_width=True, hide_index=True)
            if invia_tg and st.button("📲 Conferma Invio Telegram"):
                righe = [f"🎯 <b>RADAR POC STORICO (±{toll_poc}%)</b>\n"] + [f"• <b>{r['Ticker']}</b>: Prz <code>{r['Prezzo']}</code> | POC <code>{r['POC Storico']}</code> ({r['Distanza %']:+.2f}%)" for _, r in df_rad.iterrows()]
                if invia_messaggio_telegram_sbloccato(T_ID, "\n".join(righe)):
                    st.success("✅ Inviato su Telegram!")
