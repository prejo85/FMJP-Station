import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as grp
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from arch import arch_model
from moduli.core import (
    GERARCHIA_MERCATI, scarica_paniere_universale, ottieni_descrizione_ticker,
    applica_crosshair_tv, carica_json_cloud, salva_json_cloud, genera_report_pdf
)

def render_portafoglio_rischio(scelta_modulo):

    # ==========================================================================
    # 1. MODULO: GESTIONE PORTAFOGLIO LIVE (MULTI-PORTAFOGLIO, GROSS/NET & PDF)
    # ==========================================================================
    if scelta_modulo == "⚖️ Gestione Portafoglio Live (Gross/Net & Corr)":
        st.subheader("⚖️ Gestione Portafoglio Live: Esposizione Gross/Net, Ribilanciamento & Correlazione")

        FILE_POS = "posizioni_z.json"
        db_pf = carica_json_cloud(FILE_POS)

        pf_esistenti = sorted(list({str(v.get("Portafoglio", "Principale (Fineco)")).strip() for v in db_pf.values() if isinstance(v, dict) and v.get("Direzione") in ["LONG", "SHORT"]}))
        if "Principale (Fineco)" not in pf_esistenti:
            pf_esistenti.insert(0, "Principale (Fineco)")

        c_p1, c_p2 = st.columns([1.6, 1.4])
        scelta_pf = c_p1.selectbox("🗂️ Portafoglio:", ["🌐 Tutti i Portafogli (Aggregato)"] + pf_esistenti + ["➕ Crea Nuovo..."], index=1, key="pf_sel_n")
        if scelta_pf == "➕ Crea Nuovo...":
            nome_pf = c_p2.text_input("Nome Nuovo Portafoglio:", value="ETF & PAC", key="pf_new_n").strip() or "Principale (Fineco)"
        elif "Tutti" in scelta_pf:
            nome_pf = "Principale (Fineco)"
        else:
            nome_pf = scelta_pf

        with st.expander("➕ Aggiungi / Chiudi Posizione Reale (Sync Cloud)", expanded=False):
            t_add, t_del = st.tabs(["➕ Nuova Posizione", "🗑️ Chiudi Posizione"])
            with t_add:
                a1, a2, a3, a4, a5 = st.columns(5)
                tk_a = a1.text_input("Ticker:", value="NVDA", key="pf_a_tk").strip().upper()
                dir_a = a2.selectbox("Direzione:", ["LONG", "SHORT"], key="pf_a_dir")
                pz_a = a3.number_input("Quantità:", min_value=0.01, value=10.0, step=1.0, key="pf_a_pz")
                prz_a = a4.number_input("PMC:", min_value=0.01, value=135.0, step=0.5, key="pf_a_prz")
                pf_a = a5.text_input("Portafoglio:", value=nome_pf, key="pf_a_dest").strip() or "Principale (Fineco)"
                if st.button("💾 Salva & Sincronizza su GitHub", type="primary", use_container_width=True, key="pf_a_save"):
                    k_id = f"{tk_a}_{dir_a}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
                    db_pf[k_id] = {"Ticker_Puro": tk_a, "Direzione": dir_a, "Taglia_Pz": round(float(pz_a), 4), "Prezzo_Ingresso": round(float(prz_a), 4), "Portafoglio": pf_a, "Strategia": "FinecoX"}
                    salva_json_cloud(FILE_POS, db_pf, f"Aggiunto {tk_a}")
                    st.rerun()
            with t_del:
                chiavi_v = [k for k, v in db_pf.items() if isinstance(v, dict) and v.get("Direzione") in ["LONG", "SHORT"]]
                if chiavi_v:
                    k_del = st.selectbox("Posizione da chiudere:", chiavi_v, format_func=lambda k: f"{db_pf[k].get('Direzione')} {db_pf[k].get('Ticker_Puro')} ({db_pf[k].get('Taglia_Pz')} pz)", key="pf_d_sel")
                    if st.button("🗑️ Chiudi Posizione", use_container_width=True, key="pf_d_btn"):
                        del db_pf[k_del]
                        salva_json_cloud(FILE_POS, db_pf, "Chiusa posizione")
                        st.rerun()
        pf_nav = st.number_input("NAV / Capitale Totale (€/$):", min_value=500, value=15000, step=500, key="pf_nav_n")

        pos_attive = []
        for k_p, v_p in db_pf.items():
            if isinstance(v_p, dict) and v_p.get("Direzione") in ["LONG", "SHORT"]:
                pf_it = str(v_p.get("Portafoglio", "Principale (Fineco)")).strip()
                if "Tutti" not in scelta_pf and pf_it != nome_pf:
                    continue
                pos_attive.append({"Ticker": str(v_p.get("Ticker_Puro", "")).upper(), "Portafoglio": pf_it, "Direzione": v_p.get("Direzione"), "Pezzi": float(v_p.get("Taglia_Pz", 0)), "PMC": float(v_p.get("Prezzo_Ingresso", 0))})

        if not pos_attive:
            st.info("Nessuna posizione reale in questo portafoglio. Aggiungine una sopra.")
            return

        if st.button("⚖️ Aggiorna Valutazione Live & Correlazione", type="primary", use_container_width=True, key="pf_run_n"):
            tks = list(dict.fromkeys([p["Ticker"] for p in pos_attive]))
            raw_d = yf.download(tickers=tks, period="6mo", interval="1d", auto_adjust=True, progress=False)
            dl_c = raw_d["Close"].copy() if isinstance(raw_d.columns, pd.MultiIndex) else raw_d[["Close"]].rename(columns={"Close": tks[0]})
            if isinstance(dl_c, pd.Series):
                dl_c = dl_c.to_frame(name=tks[0])
            dl_c = dl_c.ffill().dropna(how="all")

            long_u = short_u = pnl_tot = 0.0
            righe = []
            for p in pos_attive:
                tk = p["Ticker"]
                p_live = float(dl_c[tk].dropna().iloc[-1]) if tk in dl_c.columns else p["PMC"]
                noz = p["Pezzi"] * p_live
                pnl = ((p_live - p["PMC"]) * p["Pezzi"]) if p["Direzione"] == "LONG" else ((p["PMC"] - p_live) * p["Pezzi"])
                pnl_pct = (pnl / max(0.01, p["Pezzi"] * p["PMC"])) * 100.0
                if p["Direzione"] == "LONG":
                    long_u += noz
                else:
                    short_u += noz
                pnl_tot += pnl
                righe.append({
                    "Portafoglio": p["Portafoglio"], "Ticker": tk, "Nome": ottieni_descrizione_ticker(tk),
                    "Direzione": p["Direzione"], "Pezzi": round(p["Pezzi"], 2), "PMC": round(p["PMC"], 2),
                    "Live": round(p_live, 2), "Controvalore": round(noz, 2),
                    "Peso NAV %": round((noz / pf_nav) * 100.0, 1), "PnL": round(pnl, 2), "PnL %": round(pnl_pct, 2)
                })

            k1, k2, k3 = st.columns(3)
            k1.metric("Gross Exposure", f"{long_u + short_u:,.2f}", f"{((long_u + short_u)/pf_nav)*100:.1f}% NAV")
            k2.metric("Net Exposure", f"{long_u - short_u:+,.2f}", f"Long: {long_u:,.0f} | Short: {short_u:,.0f}")
            k3.metric("PnL Aperto Totale", f"{pnl_tot:+,.2f}")

            df_pf_out = pd.DataFrame(righe)
            st.dataframe(df_pf_out, use_container_width=True, hide_index=True)

            pdf_pf = genera_report_pdf(
                f"RENDICONTO PORTAFOGLIO LIVE: {scelta_pf}",
                f"NAV: {pf_nav:,.2f} | Gross: {long_u+short_u:,.2f} | Net: {long_u-short_u:+,.2f} | PnL: {pnl_tot:+,.2f}",
                [("Sintesi Esposizione", f"Esposizione Lorda pari al {((long_u+short_u)/pf_nav)*100:.1f}% del capitale totale.")],
                {"Dettaglio Posizioni Aperte": df_pf_out}
            )
            st.download_button("📄 Scarica Rendiconto Portafoglio (PDF)", data=pdf_pf, file_name="Portafoglio_Live.pdf", mime="application/pdf")

            if len(tks) >= 2:
                corr = dl_c.pct_change().dropna(how="all").corr(min_periods=10).fillna(0.0)
                fig_hm = grp.Figure(data=grp.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), colorscale="RdBu", zmin=-1, zmax=1, text=np.round(corr.values, 2).astype(str), texttemplate="%{text}"))
                fig_hm.update_layout(template="plotly_dark", height=400, title="Matrice di Correlazione Live", yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_hm, use_container_width=True)
    # ==========================================================================
    # 2. MODULO: COMPARAZIONE ASSET MULTI-ORIZZONTE (DAL 1950 + EXPORT PDF)
    # ==========================================================================
    elif scelta_modulo == "📊 Comparazione Asset":
        st.subheader("📊 Comparazione Asset — Analisi Storica Multi-Orizzonte & Correlazione")

        if "comp_asset_watchlist" not in st.session_state:
            st.session_state["comp_asset_watchlist"] = ["SO", "HEI", "WTW", "FAST", "CPRT", "LIN", "AME", "APD", "DCI", "ORLY", "APH"]

        SCORCIATOIE_COMP = {
            "🏆 Compounder Quality USA (SO, HEI, WTW, FAST, CPRT, LIN, AME, APD, DCI, ORLY, APH)": [
                "SO", "HEI", "WTW", "FAST", "CPRT", "LIN", "AME", "APD", "DCI", "ORLY", "APH"
            ],
            "🌐 Macro Cross-Asset (S&P 500, Nasdaq, Oro, Bond, BTC)": ["^GSPC", "^NDX", "GC=F", "TLT", "BTC-USD"],
            "🇺🇸 Indici USA Storici (S&P 500, Dow Jones, Nasdaq, Russell)": ["^GSPC", "^DJI", "^IXIC", "^RUT"],
            "🇪🇺 Indici Europa vs USA (S&P 500, DAX, FTSE MIB, CAC 40)": ["^GSPC", "^GDAXI", "FTSEMIB.MI", "^FCHI"],
            "💻 Big Tech (AAPL, MSFT, NVDA, AMZN, GOOGL)": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"],
        }

        sc1, sc2 = st.columns([2.2, 1.0])
        preset_sel = sc1.selectbox("⚡ Scorciatoie Panieri Rapidi:", list(SCORCIATOIE_COMP.keys()), key="comp_pre_n")
        sc2.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        if sc2.button("📥 Carica Paniere", use_container_width=True, key="comp_load_n"):
            st.session_state["comp_asset_watchlist"] = list(SCORCIATOIE_COMP[preset_sel])
            st.rerun()

        add1, add2, add3 = st.columns([1.4, 0.8, 1.8])
        new_tk = add1.text_input("Aggiungi Ticker:", value="", placeholder="Es: NVDA, ^GSPC, GC=F", key="comp_add_n").strip().upper()
        add2.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        if add2.button("➕ Aggiungi", use_container_width=True, key="comp_btn_add_n") and new_tk:
            if new_tk not in st.session_state["comp_asset_watchlist"]:
                st.session_state["comp_asset_watchlist"].append(new_tk)
                st.rerun()
        add3.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        if add3.button("🗑️ Svuota Lista", use_container_width=True, key="comp_clr_n"):
            st.session_state["comp_asset_watchlist"] = []
            st.rerun()

        attivi = st.multiselect("✅ Checklist Asset Attivi:", st.session_state["comp_asset_watchlist"], default=st.session_state["comp_asset_watchlist"], key="comp_chk_n")

        p1, p2, p3 = st.columns([1.1, 1.3, 1.1])
        dt_start = p1.date_input("📅 Data Inizio:", value=pd.to_datetime("1950-01-01"), min_value=pd.to_datetime("1920-01-01"), key="comp_dt_n")
        mappa_r = {"1 Anno (252g)": 252, "2 Anni (504g)": 504, "5 Anni (1260g)": 1260, "10 Anni (2520g)": 2520, "15 Anni (3780g)": 3780, "20 Anni (5040g)": 5040}
        roll_sel = p2.selectbox("🔄 Finestra Rolling:", list(mappa_r.keys()), index=2, key="comp_roll_n")
        win_d = mappa_r[roll_sel]
        align_c = p3.checkbox("🔗 Allinea alla data comune", value=False, key="comp_al_n")

        if st.button("🚀 Avvia Comparazione Storica Multi-Asset", type="primary", use_container_width=True, key="comp_run_n"):
            if not attivi:
                st.error("❌ Seleziona almeno un asset.")
                return
            raw_d = yf.download(tickers=attivi, start=dt_start.strftime("%Y-%m-%d"), interval="1d", auto_adjust=True, progress=False)
            df_c = raw_d["Close"].copy() if isinstance(raw_d.columns, pd.MultiIndex) else raw_d[["Close"]].rename(columns={"Close": attivi[0]})
            if isinstance(df_c, pd.Series):
                df_c = df_c.to_frame(name=attivi[0])
            df_c.index = pd.to_datetime(df_c.index).tz_localize(None)
            df_c = df_c.sort_index().ffill()
            trovati = [c for c in attivi if c in df_c.columns and df_c[c].dropna().shape[0] > 10]
            if not trovati:
                st.error("❌ Nessun dato trovato.")
                return
            df_c = df_c[trovati].dropna(how="any" if align_c else "all")

            fig_log = grp.Figure()
            for tk in trovati:
                sv = df_c[tk].dropna()
                fig_log.add_trace(grp.Scatter(x=sv.index, y=(sv / float(sv.iloc[0])) * 100.0, mode="lines", name=f"{tk} ({sv.index[0].strftime('%Y')})"))
            fig_log.update_layout(template="plotly_dark", title="1. Price Comparison (Base 100 — Scala Log)", yaxis_type="log", height=400)
            applica_crosshair_tv(fig_log, hovermode="x", sync_all_x=False)
            st.plotly_chart(fig_log, use_container_width=True, config={"scrollZoom": True})

            cr1, cr2 = st.columns([1.4, 1.0])
            fig_rl, fig_hs = grp.Figure(), grp.Figure()
            anni_f = win_d / 252.0
            for tk in trovati:
                sv = df_c[tk].dropna()
                if len(sv) > win_d:
                    rr = ((((sv / sv.shift(win_d)) ** (1.0 / anni_f)) - 1.0) * 100.0).dropna()
                    fig_rl.add_trace(grp.Scatter(x=rr.index, y=rr, mode="lines", name=tk))
                    fig_hs.add_trace(grp.Histogram(x=rr, name=tk, opacity=0.55, nbinsx=30))
            fig_rl.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.35)")
            fig_rl.update_layout(template="plotly_dark", title=f"2. Rolling Returns ({roll_sel})", height=350)
            fig_hs.update_layout(template="plotly_dark", barmode="overlay", title="3. Distribuzione Rendimenti", height=350, showlegend=False)
            cr1.plotly_chart(fig_rl, use_container_width=True)
            cr2.plotly_chart(fig_hs, use_container_width=True)

            fig_uw = grp.Figure()
            righe_st = []
            for tk in trovati:
                sv = df_c[tk].dropna()
                pk = sv.cummax()
                dd = ((sv - pk) / pk) * 100.0
                fig_uw.add_trace(grp.Scatter(x=dd.index, y=dd, mode="lines", name=tk))
                max_g = cur_g = 0
                for fl in (sv < pk).values:
                    cur_g = (cur_g + 1) if fl else 0
                    max_g = max(max_g, cur_g)
                def _pf(g): return f"{((float(sv.iloc[-1]) / float(sv.iloc[-g - 1])) - 1.0) * 100.0:+.1f}%" if len(sv) > g else "N/D"
                cagr_t = (((float(sv.iloc[-1]) / float(sv.iloc[0])) ** (1.0 / max(0.1, len(sv) / 252.0))) - 1.0) * 100.0
                righe_st.append({"Ticker": tk, "Dal": sv.index[0].strftime("%Y-%m-%d"), "CAGR": f"{cagr_t:+.2f}%", "1Y": _pf(252), "5Y": _pf(1260), "10Y": _pf(2520), "20Y": _pf(5040), "Max DD": f"{float(dd.min()):.1f}%", "Max Underwater": f"{max_g} gg"})

            fig_uw.update_layout(template="plotly_dark", title="4. Drawdown Storico (Underwater %)", height=340)
            st.plotly_chart(fig_uw, use_container_width=True)

            df_tab_c = pd.DataFrame(righe_st)
            st.dataframe(df_tab_c, use_container_width=True, hide_index=True)

            pdf_c = genera_report_pdf("COMPARAZIONE STORICA MULTI-ASSET", f"Dal {dt_start.strftime('%d/%m/%Y')} | Rolling: {roll_sel}", [("Riepilogo", f"Confronto su {len(trovati)} asset.")], {"Rendimenti Periodici & Drawdown": df_tab_c})
            st.download_button("📄 Scarica Report Comparazione (PDF)", data=pdf_c, file_name="Comparazione_Asset.pdf", mime="application/pdf")

            if len(trovati) >= 2:
                corr = df_c[trovati].pct_change().dropna(how="all").corr(min_periods=20).fillna(0.0)
                fig_hm = grp.Figure(data=grp.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), colorscale="RdBu", zmin=-1, zmax=1, text=np.round(corr.values, 2).astype(str), texttemplate="%{text}"))
                fig_hm.update_layout(template="plotly_dark", title="5. Heatmap Correlazione", height=400, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_hm, use_container_width=True)
    # ==========================================================================
    # 3. MODULO: FRONTIERA EFFICIENTE MARKOWITZ & RISK-PARITY
    # ==========================================================================
    elif scelta_modulo == "📈 Frontiera Efficiente Markowitz":
        st.subheader("📈 Ottimizzatore di Portafoglio: Frontiera Efficiente di Markowitz")

        c1, c2, c3 = st.columns(3)
        mk_tks = c1.text_input("Tickers (min 3):", value="AAPL, MSFT, NVDA, GLD, TLT", key="mk_tk_n")
        mk_cap = c1.number_input("Capitale (€/$):", 500, 5000000, 25000, 1000, key="mk_cap_n")
        mk_per = c2.selectbox("Storico:", ["1y", "3y", "5y", "10y"], index=1, key="mk_per_n")
        mk_rf = c2.number_input("Risk-Free %:", 0.0, 15.0, 3.5, 0.25, key="mk_rf_n") / 100.0
        mk_sim = c3.slider("Simulazioni Monte Carlo:", 1000, 10000, 4000, 1000, key="mk_sim_n")
        mk_maxw = c3.slider("Peso Max Singolo Asset (%):", 25, 100, 100, 5, key="mk_maxw_n") / 100.0

        if st.button("🚀 Calcola Frontiera Efficiente", type="primary", use_container_width=True, key="mk_run_n"):
            lista = [t.strip().upper() for t in mk_tks.split(",") if t.strip()]
            if len(lista) < 3:
                st.error("❌ Inserisci almeno 3 ticker.")
                return
            dati = yf.download(tickers=lista, period=mk_per, interval="1d", auto_adjust=False, progress=False)["Close"].dropna()
            validi = [c for c in lista if c in dati.columns]
            dati = dati[validi]
            n_a = len(validi)
            lr = np.log(dati / dati.shift(1)).dropna()
            mu, cov = lr.mean() * 252, lr.cov() * 252

            def p_stats(w):
                w = np.array(w)
                r = float(np.sum(mu * w))
                v = float(np.sqrt(np.dot(w.T, np.dot(cov, w))))
                return r, v, (r - mk_rf) / v if v > 0 else 0.0

            rng = np.random.default_rng(42)
            mc_r, mc_v, mc_s = np.zeros(mk_sim), np.zeros(mk_sim), np.zeros(mk_sim)
            for i in range(mk_sim):
                w = rng.random(n_a)
                w = np.clip(w / np.sum(w), 0, mk_maxw)
                w /= np.sum(w)
                mc_r[i], mc_v[i], mc_s[i] = p_stats(w)

            bnds = tuple((0.0, mk_maxw) for _ in range(n_a))
            cons = {"type": "eq", "fun": lambda x: np.sum(x) - 1.0}
            w0 = np.array([1.0 / n_a] * n_a)
            w_sh = minimize(lambda w: -p_stats(w)[2], w0, method="SLSQP", bounds=bnds, constraints=cons).x
            w_mv = minimize(lambda w: p_stats(w)[1], w0, method="SLSQP", bounds=bnds, constraints=cons).x
            inv_v = 1.0 / np.sqrt(np.diag(cov))
            w_rp = np.clip(inv_v / np.sum(inv_v), 0, mk_maxw)
            w_rp /= np.sum(w_rp)

            r_sh, v_sh, s_sh = p_stats(w_sh)
            r_mv, v_mv, s_mv = p_stats(w_mv)
            r_rp, v_rp, s_rp = p_stats(w_rp)

            k1, k2, k3 = st.columns(3)
            k1.metric("⭐ Max Sharpe", f"Sharpe: {s_sh:.2f}", f"Rend: {r_sh*100:.1f}% | Vol: {v_sh*100:.1f}%")
            k2.metric("🛡️ Min Volatility", f"Vol: {v_mv*100:.1f}%", f"Rend: {r_mv*100:.1f}% | Sharpe: {s_mv:.2f}")
            k3.metric("⚖️ Risk-Parity", f"Sharpe: {s_rp:.2f}", f"Rend: {r_rp*100:.1f}% | Vol: {v_rp*100:.1f}%")

            fig = grp.Figure()
            fig.add_trace(grp.Scatter(x=mc_v * 100, y=mc_r * 100, mode="markers", marker=dict(color=mc_s, colorscale="Viridis", size=5, opacity=0.6), name="Simulazioni"))
            fig.add_trace(grp.Scatter(x=[v_sh * 100], y=[r_sh * 100], mode="markers", marker=dict(color="#22c55e", size=16, symbol="star"), name="Max Sharpe"))
            fig.add_trace(grp.Scatter(x=[v_mv * 100], y=[r_mv * 100], mode="markers", marker=dict(color="#38bdf8", size=14, symbol="diamond"), name="Min Vol"))
            fig.add_trace(grp.Scatter(x=[v_rp * 100], y=[r_rp * 100], mode="markers", marker=dict(color="#a855f7", size=14, symbol="triangle-up"), name="Risk-Parity"))
            fig.update_layout(template="plotly_dark", xaxis_title="Volatilità %", yaxis_title="Rendimento %", height=460)
            st.plotly_chart(fig, use_container_width=True)

            prz = dati.iloc[-1]
            df_al = pd.DataFrame([
                {"Ticker": tk, "Prezzo": round(float(prz[tk]), 2), "Max Sharpe %": f"{w_sh[i]*100:.1f}%", "Quote Sharpe": round((w_sh[i]*mk_cap)/float(prz[tk]), 2), "Min Vol %": f"{w_mv[i]*100:.1f}%", "Risk-Parity %": f"{w_rp[i]*100:.1f}%"}
                for i, tk in enumerate(validi)
            ])
            st.dataframe(df_al, use_container_width=True, hide_index=True)
            pdf_mk = genera_report_pdf("OTTIMIZZAZIONE PORTAFOGLIO MARKOWITZ", f"Capitale: {mk_cap:,.0f} | Orizzonte: {mk_per}", [("Portafoglio Max Sharpe", f"Rendimento atteso: {r_sh*100:.2f}%, Volatilità: {v_sh*100:.2f}%, Sharpe: {s_sh:.2f}")], {"Allocazione Pesi": df_al})
            st.download_button("📄 Scarica Allocazione Markowitz (PDF)", data=pdf_mk, file_name="Markowitz_Portafoglio.pdf", mime="application/pdf")
    # ==========================================================================
    # 4. MODULO: SIMULATORE OBBLIGAZIONI & BTP (TIR / MIRR NETTISSIMO + PDF)
    # ==========================================================================
    elif scelta_modulo == "🏛️ Simulatore Obbligazioni & BTP":
        st.subheader("🏛️ Calcolatore Rendimenti Obbligazionari (TIR / MIRR & Piano Cedolare)")

        b1, b2, b3 = st.columns(3)
        nom = b1.number_input("Capitale Nominale (€):", 1000, 5000000, 10000, 1000, key="b_nom_n")
        prz = b1.number_input("Prezzo Acquisto (%):", 10.0, 150.0, 98.5, 0.1, key="b_prz_n")
        tassi_s = b2.text_input("Tassi Lordi Annui (% separati da virgola):", value="3.50, 3.50, 3.80, 3.80, 4.20", key="b_tas_n")
        freq_l = b2.selectbox("Frequenza Cedola:", ["Semestrale (2/anno)", "Trimestrale (4/anno)", "Annuale (1/anno)"], key="b_frq_n")
        freq_n = {"Semestrale (2/anno)": 2, "Trimestrale (4/anno)": 4, "Annuale (1/anno)": 1}[freq_l]
        fisco_l = b3.selectbox("Aliquota Fiscale:", ["12.5% (Titoli di Stato)", "26.0% (Corporate)"], key="b_fis_n")
        aliq = 0.125 if "12.5%" in fisco_l else 0.26
        bollo = b3.number_input("Imposta Bollo Annua (%):", 0.0, 1.0, 0.20, 0.05, key="b_bol_n") / 100.0
        reinv = b3.number_input("Tasso Reinvestimento MIRR (%):", 0.0, 15.0, 2.50, 0.25, key="b_mir_n") / 100.0

        if st.button("🏛️ Calcola Rendimenti TIR / MIRR", type="primary", use_container_width=True, key="b_run_n"):
            tassi = [float(x.strip()) / 100.0 for x in tassi_s.split(",") if x.strip()]
            anni = len(tassi)
            n_ced = anni * freq_n
            esb = -(nom * (prz / 100.0))
            tax_cg = max(0.0, nom - abs(esb)) * aliq

            f_nettiss = [esb]
            righe = [{"Periodo": "0 (Acquisto)", "Flusso Nettissimo (€)": round(esb, 2), "Cumulato (€)": round(esb, 2)}]
            cum = esb
            for p in range(1, n_ced + 1):
                yr = (p - 1) // freq_n
                c_net = (nom * (tassi[yr] / freq_n)) * (1.0 - aliq)
                b_ad = (nom * bollo) if (p - 1) % freq_n == 0 else 0.0
                extra = (nom - tax_cg) if p == n_ced else 0.0
                fn = c_net - b_ad + extra
                cum += fn
                f_nettiss.append(fn)
                righe.append({"Periodo": f"Cedola {p}" + (" + Rimborso" if p == n_ced else ""), "Flusso Nettissimo (€)": round(fn, 2), "Cumulato (€)": round(cum, 2)})

            lo, hi = -0.5, 2.0
            for _ in range(100):
                mid = (lo + hi) / 2.0
                npv = sum(fl / ((1.0 + mid) ** (t / freq_n)) for t, fl in enumerate(f_nettiss))
                if npv > 0:
                    lo = mid
                else:
                    hi = mid
            tir_net = (lo + hi) / 2.0
            mont = sum(fl * ((1.0 + reinv) ** ((n_ced - t) / freq_n)) for t, fl in enumerate(f_nettiss[1:], start=1))
            mirr_net = (mont / abs(esb)) ** (1.0 / anni) - 1.0

            k1, k2, k3 = st.columns(3)
            k1.metric("TIR Nettissimo Annuo", f"{tir_net*100:.2f} %")
            k2.metric("MIRR Nettissimo Annuo", f"{mirr_net*100:.2f} %")
            k3.metric("Guadagno Nettissimo Totale", f"+ {sum(f_nettiss):,.2f} €")

            df_p = pd.DataFrame(righe)
            st.dataframe(df_p, use_container_width=True, hide_index=True)
            pdf_b = genera_report_pdf("SIMULAZIONE OBBLIGAZIONARIA & PIANO CEDOLARE", f"Nominale: {nom:,.0f} EUR | Prezzo: {prz}% | Durata: {anni} Anni", [("Indicatori di Redditività", f"TIR Nettissimo: {tir_net*100:.2f}% | MIRR Nettissimo: {mirr_net*100:.2f}% | Guadagno Reale: +{sum(f_nettiss):,.2f} EUR")], {"Scadenzario Flussi": df_p})
            st.download_button("📄 Scarica Piano Cedolare (PDF)", data=pdf_b, file_name="Piano_Cedolare_BTP.pdf", mime="application/pdf")
    # ==========================================================================
    # 5. MODULO: STUDIO STATISTICO DRAWDOWN, FORZA RELATIVA & FUTURES
    # ==========================================================================
    elif scelta_modulo == "📉 Studio Drawdown & Futures":
        st.subheader("📉 Studio Statistico Drawdown, Flussi Istituzionali & Leva Futures")

        d1, d2, d3, d4 = st.columns(4)
        dd_mac = d1.selectbox("1️⃣ Mercato:", list(GERARCHIA_MERCATI.keys()), index=4, key="dd_m_n")
        dd_bor = d2.selectbox("2️⃣ Indice / Futures:", list(GERARCHIA_MERCATI[dd_mac].keys()), key=f"dd_b_n_{dd_mac}")
        dd_cap = d3.selectbox("3️⃣ Categoria:", GERARCHIA_MERCATI[dd_mac][dd_bor], key=f"dd_c_n_{dd_mac}_{dd_bor}")
        dd_per = d4.selectbox("4️⃣ Storico:", ["2y", "5y", "10y", "max"], index=1, key="dd_p_n")

        tk_s, fnt = scarica_paniere_universale(dd_mac, dd_bor, dd_cap)
        st.caption(f"📌 **{dd_mac} — {dd_bor}** | {fnt}")
        dd_cust = st.text_input("Ticker specifici (vuoto = paniere):", value="", key="dd_cust_n").strip().upper()

        if st.button("📊 Calcola Statistiche Drawdown & Leva Sicura", type="primary", use_container_width=True, key="dd_run_n"):
            lista = [t.strip().upper() for t in (dd_cust if dd_cust else tk_s).split(",") if t.strip()][:50]
            raw = yf.download(tickers=lista, period=dd_per, interval="1d", group_by="ticker", auto_adjust=False, threads=False, progress=False)
            rows = []
            for tk in lista:
                try:
                    df_t = raw[tk].dropna(subset=["Close", "High", "Low"]) if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(subset=["Close", "High", "Low"])
                    if len(df_t) < 60:
                        continue
                    c = df_t["Close"].astype(float)
                    pk = c.cummax()
                    dd = ((c - pk) / pk) * 100.0
                    p90 = float(np.percentile(dd, 10))
                    leva = round(min(10.0, 50.0 / max(5.0, abs(p90))), 1)
                    uw_g = 0
                    for fl in reversed((c < pk).values):
                        if fl:
                            uw_g += 1
                        else:
                            break
                    rows.append({
                        "Ticker": tk, "Descrizione": ottieni_descrizione_ticker(tk),
                        "Prezzo": round(float(c.iloc[-1]), 2), "DD Attuale %": round(float(dd.iloc[-1]), 2),
                        "DD 90° Pct %": round(p90, 2), "Max DD %": round(float(dd.min()), 2),
                        "Giorni Underwater": uw_g, "Leva Max Sicura": f"{leva}x"
                    })
                except Exception:
                    continue
            if rows:
                df_dd = pd.DataFrame(rows).sort_values(by="DD Attuale %", ascending=True).reset_index(drop=True)
                st.dataframe(df_dd, use_container_width=True, hide_index=True)
                pdf_dd = genera_report_pdf(f"ANALISI DRAWDOWN & LEVA FUTURES: {dd_bor}", f"Storico: {dd_per}", [("Calibrazione Rischio", "La Leva Max Sicura limita al 50% l'erosione del margine sul 90° percentile storico di drawdown.")], {"Tabella Drawdown & Marginazione": df_dd})
                st.download_button("📄 Scarica Report Drawdown (PDF)", data=pdf_dd, file_name="Report_Drawdown_Futures.pdf", mime="application/pdf")
    # ==========================================================================
    # 6. MODULO: ANALISI GARCH VOLATILITÀ & SEGNALI ANTICIPATORI
    # ==========================================================================
    elif scelta_modulo == "📈 Analisi GARCH Volatilità":
        st.subheader("📈 Studio Econometrico della Volatilità (GARCH / GJR-GARCH)")

        g1, g2, g3 = st.columns(3)
        g_tk = g1.text_input("Ticker:", value="AAPL", key="g_tk_n").strip().upper()
        g_per = g2.selectbox("Storico:", ["1y", "3y", "5y", "10y"], index=1, key="g_per_n")
        g_mod = g3.selectbox("Variante Modello:", ["GJR-GARCH (Asimmetrico)", "EGARCH", "Standard GARCH"], key="g_mod_n")

        if st.button("📊 Elabora Modello GARCH", type="primary", use_container_width=True, key="g_run_n"):
            df_g = yf.download(tickers=g_tk, period=g_per, interval="1d", auto_adjust=False, multi_level_index=False, progress=False)
            if df_g is None or len(df_g) < 100:
                st.error("❌ Storico insufficiente.")
                return
            df_g.columns = [str(c).strip() for c in df_g.columns]
            c_f = df_g["Close"].astype(float)
            rets = (100 * np.log(c_f / c_f.shift(1))).dropna()
            if "GJR" in g_mod:
                mod = arch_model(rets, p=1, o=1, q=1, vol="GARCH", dist="normal")
            elif "EGARCH" in g_mod:
                mod = arch_model(rets, p=1, q=1, vol="EGARCH", dist="normal")
            else:
                mod = arch_model(rets, p=1, q=1, vol="GARCH", dist="normal")
            res = mod.fit(disp="off")
            cond_vol = res.conditional_volatility * np.sqrt(252)
            rank_v = float((cond_vol.rank(pct=True) * 100.0).iloc[-1])

            k1, k2 = st.columns(2)
            k1.metric("Volatilità GARCH Annualizzata", f"{float(cond_vol.iloc[-1]):.2f} %")
            k2.metric("Percentile Storico Volatilità", f"{rank_v:.1f}° pct", "🟣 Squeeze (<15°)" if rank_v <= 15 else ("🚨 Panico (>85°)" if rank_v >= 85 else "🔵 Ordinata"))

            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(grp.Scatter(x=rets.index, y=c_f.reindex(rets.index), mode="lines", name="Prezzo", line=dict(color="#38bdf8", width=2)), secondary_y=False)
            fig.add_trace(grp.Scatter(x=rets.index, y=cond_vol, mode="lines", name="Volatilità GARCH %", line=dict(color="#f43f5e", width=1.6)), secondary_y=True)
            fig.update_layout(template="plotly_dark", height=450)
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # 7. MODULO: DASHBOARD DRAWDOWN & RECOVERY RATE %
    # ==========================================================================
    elif scelta_modulo == "📊 Dashboard Drawdown & Recovery":
        st.subheader("📊 Dashboard Drawdown & Recovery Rate % per Fascia (-10% → -80%)")
        m_sel = st.selectbox("Seleziona Mercato da Analizzare (Storico MAX):", ["🇺🇸 S&P 500", "🇺🇸 NASDAQ 100", "🇮🇹 FTSE MIB", "🇪🇺 EURO STOXX 50", "🪙 Crypto Top 30"], key="ddr_m_n")
        m_map = {
            "🇺🇸 S&P 500": ("🇺🇸 USA", "S&P 500", "Large Cap (>10B)"),
            "🇺🇸 NASDAQ 100": ("🇺🇸 USA", "NASDAQ 100", "Large Cap (>10B)"),
            "🇮🇹 FTSE MIB": ("🇮🇹 Italia (Borsa Italiana)", "FTSE MIB", "Large Cap (>10B)"),
            "🇪🇺 EURO STOXX 50": ("🇪🇺 Europa", "EURO STOXX 50", "Large Cap (>10B)"),
            "🪙 Crypto Top 30": ("🪙 Crypto", "TOTAL 1 & 2 (Top 30)", "Large Cap (>10B)"),
        }
        if st.button("📊 Calcola Recovery Rate %", type="primary", use_container_width=True, key="ddr_run_n"):
            mac, bor, cap = m_map[m_sel]
            tk_str, _ = scarica_paniere_universale(mac, bor, cap)
            lista = [t.strip().upper() for t in tk_str.split(",") if t.strip()][:60]
            soglie = [-80, -70, -60, -50, -40, -30, -20, -10]
            st_s = {s: {"tot": 0, "rec": 0} for s in soglie}
            raw = yf.download(tickers=lista, period="max", interval="1d", group_by="ticker", auto_adjust=True, threads=False, progress=False)
            for tk in lista:
                try:
                    sc = raw[tk]["Close"].astype(float).dropna() if isinstance(raw.columns, pd.MultiIndex) else raw["Close"].astype(float).dropna()
                    if len(sc) < 120:
                        continue
                    vals = sc.values
                    rmax, mdd = float(vals[0]), 0.0
                    for v in vals[1:]:
                        v = float(v)
                        if v >= rmax:
                            if mdd <= -0.10:
                                for s in soglie:
                                    if mdd <= s / 100.0:
                                        st_s[s]["tot"] += 1
                                        st_s[s]["rec"] += 1
                            rmax, mdd = v, 0.0
                        else:
                            mdd = min(mdd, (v - rmax) / rmax)
                    if mdd <= -0.10:
                        for s in soglie:
                            if mdd <= s / 100.0:
                                st_s[s]["tot"] += 1
                except Exception:
                    continue
            df_f = pd.DataFrame([{"Soglia DD": f"{s}%", "Episodi Totali": st_s[s]["tot"], "Recuperati (Nuovo ATH)": st_s[s]["rec"], "Recovery Rate %": round((st_s[s]["rec"] / st_s[s]["tot"] * 100.0) if st_s[s]["tot"] > 0 else 0.0, 1)} for s in soglie])
            st.dataframe(df_f, use_container_width=True, hide_index=True)
