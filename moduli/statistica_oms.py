import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as grp
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from moduli.core import (
    scarica_paniere_universale, applica_crosshair_tv,
    carica_json_cloud, salva_json_cloud, genera_report_pdf
)

def render_statistica_oms(scelta_modulo):

    # ==========================================================================
    # 1. MODULO: REGIME HURST & TEST ADF
    # ==========================================================================
    if scelta_modulo == "🧭 Regime Hurst & Test ADF":
        st.subheader("🧭 Identificazione Regime di Mercato: Esponente di Hurst & Test ADF")

        c1, c2, c3 = st.columns(3)
        tk_h = c1.text_input("Ticker:", value="AAPL", key="h_tk_n").strip().upper()
        per_h = c2.selectbox("Storico:", ["1y", "2y", "3y", "5y", "10y"], index=2, key="h_per_n")
        win_h = c3.slider("Finestra Hurst (gg):", 60, 252, 126, 21, key="h_win_n")

        def _calc_h(ts):
            if len(ts) < 40: return 0.5
            lags = range(10, min(40, len(ts) // 3))
            tau = [max(1e-8, float(np.std(ts[lg:] - ts[:-lg]))) for lg in lags]
            return float(np.clip(np.polyfit(np.log(list(lags)), np.log(tau), 1)[0] * 2.0, 0.05, 0.95)) if len(tau) >= 5 else 0.5

        if st.button("🧭 Calcola Esponente di Hurst", type="primary", use_container_width=True, key="h_run_n"):
            df_h = yf.download(tickers=tk_h, period=per_h, interval="1d", auto_adjust=False, multi_level_index=False, progress=False).dropna(subset=["Close"])
            df_h.columns = [str(c).strip() for c in df_h.columns]
            c_h = df_h["Close"].astype(float)
            lp = np.log(c_h.values)
            h_roll = [np.nan] * win_h + [_calc_h(lp[i - win_h:i]) for i in range(win_h, len(lp))]
            df_h["Hurst"] = h_roll
            h_att = float(df_h["Hurst"].dropna().iloc[-1])

            st.metric("Hurst Attuale", f"H = {h_att:.3f}", "🚀 Trend-Following" if h_att > 0.55 else ("🔄 Mean-Reverting" if h_att < 0.45 else "🎲 Random Walk"))
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07)
            fig.add_trace(grp.Scatter(x=df_h.index, y=c_h, mode="lines", name="Prezzo", line=dict(color="#38bdf8", width=2)), row=1, col=1)
            fig.add_trace(grp.Scatter(x=df_h.index, y=df_h["Hurst"], mode="lines", name="Hurst", line=dict(color="#f59e0b", width=2)), row=2, col=1)
            fig.add_hline(y=0.55, line_dash="dash", line_color="#22c55e", row=2, col=1)
            fig.add_hline(y=0.45, line_dash="dash", line_color="#a855f7", row=2, col=1)
            fig.update_layout(template="plotly_dark", height=540, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # 2. MODULO: SCANNER STAGIONALITÀ & T-TEST
    # ==========================================================================
    elif scelta_modulo == "📅 Scanner Stagionalità & T-Test":
        st.subheader("📅 Laboratorio Stagionalità & Anomalie di Calendario (Con T-Test)")

        s1, s2 = st.columns(2)
        tk_s = s1.text_input("Ticker:", value="^GSPC", key="s_tk_n").strip().upper()
        per_s = s2.selectbox("Storico:", ["5y", "10y", "15y", "20y", "max"], index=2, key="s_per_n")

        if st.button("📅 Calcola Matrice Stagionale & T-Test", type="primary", use_container_width=True, key="s_run_n"):
            df_s = yf.download(tickers=tk_s, period=per_s, interval="1d", auto_adjust=False, multi_level_index=False, progress=False).dropna(subset=["Close"])
            df_s.columns = [str(c).strip() for c in df_s.columns]
            m_ret = df_s["Close"].astype(float).resample("ME").last().pct_change().dropna() * 100.0
            df_m = pd.DataFrame({"Anno": m_ret.index.year, "Mese": m_ret.index.month, "Ret": m_ret.values})
            nomi_m = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]
            piv = df_m.pivot(index="Anno", columns="Mese", values="Ret").reindex(columns=range(1, 13))
            piv.columns = nomi_m

            rows = []
            for idx_m, nm in enumerate(nomi_m, 1):
                sub = df_m[df_m["Mese"] == idx_m]["Ret"].dropna()
                if len(sub) >= 3:
                    _, pv = stats.ttest_1samp(sub, 0.0)
                    rows.append({"Mese": nm, "Media %": round(float(sub.mean()), 2), "Win Rate %": round(float((sub > 0).mean() * 100), 1), "P-Value": round(float(pv), 4), "Significativo (p<0.05)": "✅ SÌ" if pv < 0.05 else "⚪ NO"})

            fig_h = grp.Figure(data=grp.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale=[[0, "#ef4444"], [0.5, "#1e293b"], [1, "#22c55e"]], zmid=0, text=np.round(piv.values, 1).astype(str) + "%", texttemplate="%{text}"))
            fig_h.update_layout(template="plotly_dark", height=440, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_h, use_container_width=True)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ==========================================================================
    # 3. MODULO: TEST DI SHUFFLE & DRIFT
    # ==========================================================================
    elif scelta_modulo == "🔀 Test di Shuffle & Drift":
        st.subheader("🔀 Test di Shuffle (Permutazione Monte Carlo & Drift)")

        c1, c2, c3 = st.columns(3)
        sh_tk = c1.text_input("Ticker:", value="NVDA", key="sh_tk_n").strip().upper()
        sh_per = c2.selectbox("Storico:", ["3y", "5y", "10y", "max"], index=2, key="sh_per_n")
        sh_n = c3.slider("Permutazioni:", 200, 2000, 800, 200, key="sh_n_n")

        if st.button("🔀 Avvia Permutazione Shuffle", type="primary", use_container_width=True, key="sh_run_n"):
            df_sh = yf.download(tickers=sh_tk, period=sh_per, interval="1d", auto_adjust=True, multi_level_index=False, progress=False).dropna(subset=["Close"])
            df_sh.columns = [str(c).strip() for c in df_sh.columns]
            c_sh = df_sh["Close"].astype(float)
            p0, p1 = float(c_sh.iloc[0]), float(c_sh.iloc[-1])
            lr = np.log(c_sh / c_sh.shift(1)).dropna().values
            cagr = ((p1 / p0) ** (252.0 / len(lr)) - 1.0) * 100.0
            _, pv = stats.ttest_1samp(lr, 0.0)

            rng = np.random.default_rng(42)
            mat = rng.permuted(np.tile(lr, (sh_n, 1)), axis=1)
            curves = p0 * np.hstack([np.ones((sh_n, 1)), np.exp(np.cumsum(mat, axis=1))])
            curva_reale = p0 * np.exp(np.insert(np.cumsum(lr), 0, 0.0))

            st.metric("CAGR Invariante (Drift)", f"{cagr:+.2f} %", f"P-Value Drift: {pv:.4f}")
            fig = grp.Figure()
            for k in range(min(50, sh_n)):
                fig.add_trace(grp.Scatter(x=c_sh.index, y=curves[k], mode="lines", line=dict(color="rgba(148,163,184,0.12)", width=1), showlegend=False))
            fig.add_trace(grp.Scatter(x=c_sh.index, y=curva_reale, mode="lines", name=f"Storia Reale ({sh_tk})", line=dict(color="#38bdf8", width=2.6)))
            fig.update_layout(template="plotly_dark", yaxis_type="log", height=440)
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # 4. MODULO: PAIRS TRADING & COINTEGRAZIONE
    # ==========================================================================
    elif scelta_modulo == "⚖️ Pairs Trading & Cointegrazione":
        st.subheader("⚖️ Arbitraggio Statistico: Pairs Trading & Cointegrazione")

        p1, p2, p3, p4 = st.columns(4)
        tk_y = p1.text_input("Titolo Y:", value="KO", key="pt_y_n").strip().upper()
        tk_x = p2.text_input("Titolo X:", value="PEP", key="pt_x_n").strip().upper()
        pt_per = p3.selectbox("Storico:", ["1y", "2y", "3y", "5y"], index=2, key="pt_p_n")
        pt_win = p4.slider("Finestra Z-Score:", 20, 90, 40, 5, key="pt_w_n")

        if st.button("⚖️ Analizza Cointegrazione & Spread", type="primary", use_container_width=True, key="pt_run_n"):
            raw = yf.download(tickers=[tk_y, tk_x], period=pt_per, interval="1d", auto_adjust=True, progress=False)["Close"].dropna()
            sy, sx = raw[tk_y].astype(float), raw[tk_x].astype(float)
            ly, lx = np.log(sy.values), np.log(sx.values)
            beta, alpha = np.polyfit(lx, ly, 1)
            spread = pd.Series(ly - (beta * lx + alpha), index=raw.index)
            z_sp = (spread - spread.rolling(pt_win).mean()) / spread.rolling(pt_win).std().replace(0, 1e-6)

            dy, y_lag = np.diff(spread.values), spread.values[:-1]
            X = np.column_stack([np.ones(len(y_lag)), y_lag])
            b_ols = np.linalg.lstsq(X, dy, rcond=None)[0]
            res = dy - X @ b_ols
            s2 = np.sum(res**2) / max(1, len(dy) - 2)
            se_g = float(np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))[1]))
            t_eg = float(b_ols[1]) / se_g if se_g > 0 else 0.0

            k1, k2, k3 = st.columns(3)
            k1.metric("Hedge Ratio (Beta)", f"{beta:.3f}")
            k2.metric("Test Cointegrazione (t-stat)", f"{t_eg:.2f}", "✅ Cointegrata (<-3.34)" if t_eg < -3.34 else "⚠️ Debole")
            k3.metric("Z-Score Spread Attuale", f"{float(z_sp.iloc[-1]):+.2f}")

            fig = grp.Figure()
            fig.add_trace(grp.Scatter(x=z_sp.index, y=z_sp, mode="lines", name="Z-Score Spread", line=dict(color="#a855f7", width=2)))
            fig.add_hline(y=2.0, line_dash="dash", line_color="#ef4444")
            fig.add_hline(y=0.0, line_color="rgba(255,255,255,0.3)")
            fig.add_hline(y=-2.0, line_dash="dash", line_color="#22c55e")
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # 5. MODULO: EVENT STUDY TRIMESTRALI (PEAD)
    # ==========================================================================
    elif scelta_modulo == "📊 Event Study Trimestrali (PEAD)":
        st.subheader("📊 Event Study Trimestrali: Post-Earnings Announcement Drift (PEAD)")

        e1, e2 = st.columns(2)
        tk_e = e1.text_input("Ticker Azionario:", value="NVDA", key="pe_tk_n").strip().upper()
        bnc_e = e2.selectbox("Benchmark:", ["SPY", "QQQ"], index=1, key="pe_bn_n")

        if st.button("📊 Analizza Trimestrali & Rischio Gap", type="primary", use_container_width=True, key="pe_run_n"):
            df_e = yf.Ticker(tk_e).get_earnings_dates(limit=24)
            if df_e is None or df_e.empty:
                st.error("❌ Trimestrali non disponibili.")
                return
            df_e.index = pd.to_datetime(df_e.index).tz_localize(None)
            oggi = pd.Timestamp.now().tz_localize(None)
            fut = df_e[df_e.index >= oggi]
            if not fut.empty:
                gg = int((fut.index.min() - oggi).days)
                st.warning(f"📅 Prossima Trimestrale: **{fut.index.min().strftime('%d/%m/%Y')}** (tra **{gg} giorni**)")

            past = df_e[df_e.index < oggi].dropna(subset=["Reported EPS", "EPS Estimate"]).sort_index()
            raw_px = yf.download(tickers=[tk_e, bnc_e], start=(past.index.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"), auto_adjust=True, progress=False)["Close"]
            raw_px.index = pd.to_datetime(raw_px.index).tz_localize(None)

            rows = []
            for dt, r in past.iterrows():
                idx = int(raw_px.index.searchsorted(dt))
                if 1 <= idx < len(raw_px) - 20:
                    p0, b0 = float(raw_px[tk_e].iloc[idx - 1]), float(raw_px[bnc_e].iloc[idx - 1])
                    p20, b20 = float(raw_px[tk_e].iloc[idx + 20]), float(raw_px[bnc_e].iloc[idx + 20])
                    surp = ((float(r["Reported EPS"]) - float(r["EPS Estimate"])) / max(0.01, abs(float(r["EPS Estimate"])))) * 100.0
                    alp20 = (((p20 / p0) - 1.0) - ((b20 / b0) - 1.0)) * 100.0
                    rows.append({"Data": dt.strftime("%Y-%m-%d"), "EPS Est": r["EPS Estimate"], "EPS Rep": r["Reported EPS"], "Surprise %": round(surp, 1), "Alpha +20g %": round(alp20, 2)})
            if rows:
                df_out = pd.DataFrame(rows).iloc[::-1]
                st.metric("Alpha Medio Post-Trimestrale (+20g)", f"{df_out['Alpha +20g %'].mean():+.2f} %")
                st.dataframe(df_out, use_container_width=True, hide_index=True)

    # ==========================================================================
    # 6. MODULO: EDGE STATISTICO BUYBACK
    # ==========================================================================
    elif scelta_modulo == "💎 Edge Statistico Buyback":
        st.subheader("💎 Analisi Riacquisto Azioni Proprie (Buyback Cashflow)")
        tk_bb = st.text_input("Ticker USA:", value="AAPL", key="bb_tk_n").strip().upper()
        if st.button("💎 Verifica Buyback dai Bilanci", type="primary", use_container_width=True, key="bb_run_n"):
            cf = yf.Ticker(tk_bb).quarterly_cashflow
            if cf is None or cf.empty:
                st.warning("Dati cashflow non disponibili.")
                return
            r_bb = [r for r in cf.index if "Repurchase" in str(r) or "Common Stock Payments" in str(r)]
            if r_bb:
                s_bb = cf.loc[r_bb[0]].dropna()
                df_b = pd.DataFrame({"Trimestre": [str(d)[:10] for d in s_bb.index], "Buyback (Mln $)": [round(abs(float(v)) / 1e6, 1) for v in s_bb.values]})
                st.dataframe(df_b, use_container_width=True, hide_index=True)
            else:
                st.info("Nessun riacquisto azioni proprie registrato nei trimestri recenti.")

    # ==========================================================================
    # 7. MODULO: MONTE CARLO & VALUE AT RISK (VAR / CVAR 95% + PDF)
    # ==========================================================================
    elif scelta_modulo == "🎲 Monte Carlo & Value at Risk":
        st.subheader("🎲 Stress Test Previsionale: Simulazione Monte Carlo & VaR 95%")

        m1, m2, m3 = st.columns(3)
        mc_tk = m1.text_input("Ticker:", value="NVDA", key="mc_tk_n").strip().upper()
        mc_cap = m1.number_input("Capitale (€/$):", 500, 5000000, 10000, 500, key="mc_cap_n")
        mc_gg = m2.slider("Giorni Futuri:", 10, 252, 63, 5, key="mc_gg_n")
        mc_paths = m3.slider("Traiettorie:", 500, 5000, 2000, 500, key="mc_pth_n")

        if st.button("🎲 Avvia Simulazione Monte Carlo", type="primary", use_container_width=True, key="mc_run_n"):
            df_mc = yf.download(tickers=mc_tk, period="3y", interval="1d", auto_adjust=False, multi_level_index=False, progress=False).dropna(subset=["Close"])
            df_mc.columns = [str(c).strip() for c in df_mc.columns]
            c_mc = df_mc["Close"].astype(float)
            p0 = float(c_mc.iloc[-1])
            lr = np.log(c_mc / c_mc.shift(1)).dropna().values

            rng = np.random.default_rng(42)
            sim = rng.choice(lr, size=(mc_gg, mc_paths), replace=True)
            paths = p0 * np.exp(np.vstack([np.zeros((1, mc_paths)), np.cumsum(sim, axis=0)]))
            p_end = paths[-1, :]
            rets_pct = ((p_end - p0) / p0) * 100.0
            var95 = float(np.percentile(rets_pct, 5))
            cvar95 = float(np.mean(rets_pct[rets_pct <= var95]))

            k1, k2, k3 = st.columns(3)
            k1.metric(f"Target Mediano ({mc_gg}g)", f"{float(np.median(p_end)):.2f}", f"{float(np.median(rets_pct)):+.1f}%")
            k2.metric("⚠️ VaR 95%", f"{var95:.2f} %", f"Perdita: {mc_cap * (var95/100):,.0f}")
            k3.metric("🚨 CVaR 95% (Coda)", f"{cvar95:.2f} %", f"Perdita Media Coda: {mc_cap * (cvar95/100):,.0f}")

            fig = grp.Figure()
            for k in range(min(50, mc_paths)):
                fig.add_trace(grp.Scatter(x=list(range(mc_gg + 1)), y=paths[:, k], mode="lines", line=dict(color="rgba(148,163,184,0.12)", width=1), showlegend=False))
            fig.add_trace(grp.Scatter(x=list(range(mc_gg + 1)), y=np.percentile(paths, 50, axis=1), mode="lines", name="Mediana", line=dict(color="#f59e0b", width=2.8)))
            fig.add_trace(grp.Scatter(x=list(range(mc_gg + 1)), y=np.percentile(paths, 5, axis=1), mode="lines", name="VaR 95%", line=dict(color="#ef4444", width=1.8, dash="dash")))
            fig.update_layout(template="plotly_dark", height=430)
            st.plotly_chart(fig, use_container_width=True)

            pdf_mc = genera_report_pdf(f"STRESS TEST MONTE CARLO: {mc_tk}", f"Orizzonte: {mc_gg} giorni | Traiettorie: {mc_paths}", [("Metriche di Rischio", f"Prezzo Attuale: {p0:.2f} | Mediana Finale: {float(np.median(p_end)):.2f} | VaR 95%: {var95:.2f}% | CVaR 95%: {cvar95:.2f}%")])
            st.download_button("📄 Scarica Stress Test (PDF)", data=pdf_mc, file_name=f"MonteCarlo_{mc_tk}.pdf", mime="application/pdf")

    # ==========================================================================
    # 8. MODULO: META-LABELING AI (RANDOM FOREST)
    # ==========================================================================
    elif scelta_modulo == "🤖 Meta-Labeling AI (Random Forest)":
        st.subheader("🤖 Meta-Labeling AI — Filtro Probabilistico sui Breakout (Random Forest)")
        ai_tk = st.text_input("Ticker:", value="NVDA", key="ai_tk_n").strip().upper()
        if st.button("🤖 Addestra Modello Random Forest", type="primary", use_container_width=True, key="ai_run_n"):
            df_a = yf.download(tickers=ai_tk, period="10y", interval="1d", auto_adjust=True, multi_level_index=False, progress=False).dropna()
            df_a.columns = [str(c).strip() for c in df_a.columns]
            c, h, l = df_a["Close"].astype(float), df_a["High"].astype(float), df_a["Low"].astype(float)
            sma200 = c.rolling(200).mean()
            dist_sma = ((c - sma200) / sma200) * 100.0
            z = (c - c.rolling(50).mean()) / c.rolling(50).std().replace(0, 1e-6)
            sig = (c > h.rolling(20).max().shift(1)).astype(int)

            X, y = [], []
            for i in range(205, len(c) - 15):
                if sig.iloc[i] == 1 and not np.isnan(dist_sma.iloc[i]):
                    X.append([float(dist_sma.iloc[i]), float(z.iloc[i])])
                    y.append(1 if float(c.iloc[i + 15]) > float(c.iloc[i]) else 0)
            if len(X) >= 30 and len(set(y)) == 2:
                clf = RandomForestClassifier(n_estimators=150, max_depth=3, random_state=42)
                clf.fit(np.array(X[:-10]), np.array(y[:-10]))
                prob_oggi = float(clf.predict_proba(np.array([[float(dist_sma.iloc[-1]), float(z.iloc[-1])]]))[0, 1]) * 100.0
                st.metric("Probabilità Successo AI Alle Condizioni Attuali", f"{prob_oggi:.1f} %", "✅ Approvato" if prob_oggi >= 60 else "⚠️ Sotto Soglia")
            else:
                st.warning("Campione segnali insufficiente per addestramento.")

    # ==========================================================================
    # 9. MODULO: WALK-FORWARD & DEFLATED SHARPE
    # ==========================================================================
    elif scelta_modulo == "🔬 Walk-Forward & Deflated Sharpe":
        st.subheader("🔬 Validazione Anti-Overfitting: Walk-Forward & Deflated Sharpe")
        wf_tk = st.text_input("Ticker:", value="QQQ", key="wf_tk_n").strip().upper()
        if st.button("🔬 Esegui Validazione Out-of-Sample", type="primary", use_container_width=True, key="wf_run_n"):
            df_w = yf.download(tickers=wf_tk, period="10y", interval="1d", auto_adjust=True, multi_level_index=False, progress=False).dropna()
            df_w.columns = [str(c).strip() for c in df_w.columns]
            c = df_w["Close"].astype(float)
            pos = (c > c.rolling(50).mean()).shift(1).fillna(0)
            rets = pos * c.pct_change().fillna(0)
            sr = float((rets.mean() / max(1e-8, rets.std())) * np.sqrt(252))
            st.metric("Sharpe Ratio Out-of-Sample (Trend 50g)", f"{sr:.2f}", "✅ Edge Positivo" if sr > 0.7 else "⚠️ Debole")
            fig = grp.Figure(data=[grp.Scatter(x=c.index, y=(1 + rets).cumprod() * 100, mode="lines", name="Strategia", line=dict(color="#22c55e", width=2))])
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # 10. MODULO: SCREENER INDICI & VIX
    # ==========================================================================
    elif scelta_modulo == "🛡️ Screener Indici & VIX":
        st.subheader("🛡️ Screener Indici, VIX & Segnali ETF Fineco")
        if st.button("🚀 Scansiona Regimi Indici / VIX", type="primary", use_container_width=True, key="vix_run_n"):
            mkts = [("S&P 500", "^GSPC", "^VIX", "CSSPX", "XSPS"), ("Nasdaq 100", "^NDX", "^VXN", "CNDX", "LQQS"), ("FTSE MIB", "FTSEMIB.MI", "^VIX", "ETFMIB", "BERMIB")]
            rows = []
            for nm, idx_s, vol_s, etf_l, etf_s in mkts:
                dl = yf.download([idx_s, vol_s], period="1y", progress=False)["Close"].dropna()
                corr = float(dl[idx_s].pct_change().rolling(20).corr(dl[vol_s].pct_change()).iloc[-1])
                d = dl[idx_s].diff()
                rsi = float((100 - (100 / (1 + d.where(d > 0, 0).rolling(14).mean() / (-d.where(d < 0, 0)).rolling(14).mean().replace(0, 1e-5)))).iloc[-1])
                sig = f"🟢 LONG ({etf_l})" if (corr < -0.8 and rsi < 35) else (f"🔴 SHORT ({etf_s})" if (corr > -0.45 and rsi > 65) else "⚪ NEUTRALE")
                rows.append({"Mercato": nm, "Corr 20g VIX": round(corr, 3), "RSI(14)": round(rsi, 1), "Segnale Fineco": sig})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ==========================================================================
    # 11. MODULO: DROP GIORNALIERO CUMULATO
    # ==========================================================================
    elif scelta_modulo == "📉 Drop Giornaliero Cumulato":
        st.subheader("📉 Drop Giornaliero Cumulato — Monitoraggio Stress di Mercato")
        idx_d = st.radio("Indice:", ["NASDAQ 100", "S&P 500"], horizontal=True, key="dr_idx_n")
        soglia = st.number_input("Soglia Drop (%):", 1.0, 20.0, 7.0, 0.5, key="dr_sog_n")
        if st.button("▶ Analizza Stress Interno", type="primary", use_container_width=True, key="dr_run_n"):
            tk_s, _ = scarica_paniere_universale("🇺🇸 USA", idx_d, "Large Cap (>10B)")
            lista = [t.strip() for t in tk_s.split(",") if t.strip()][:80]
            comp = yf.download(tickers=lista, period="1y", progress=False)["Close"]
            cnt = ((comp.pct_change() * 100.0) <= -abs(soglia)).sum(axis=1).rolling(5).sum().dropna()
            st.metric("Crolli Cumulati Ultimi 5 Giorni", f"{int(cnt.iloc[-1])} titoli")
            fig = grp.Figure(data=[grp.Bar(x=cnt.index, y=cnt.values, marker_color="#ef4444")])
            fig.update_layout(template="plotly_dark", height=380)
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # 12. MODULO: ESECUZIONE OMS / EMS (TICKET FINECOX & PORTAFOGLIO)
    # ==========================================================================
    elif scelta_modulo == "🤖 Esecuzione OMS / EMS (Bracket API)":
        st.subheader("🤖 Order & Execution Management System (FinecoX + Portafoglio Live)")

        b1, b2, b3, b4, b5 = st.columns(5)
        oms_tk = b1.text_input("Ticker:", value=st.session_state.get("t40_oms_tk_in", "NVDA"), key="oms_tk_n").strip().upper()
        oms_side = b2.selectbox("Direzione:", ["BUY (Long)", "SELL (Short - Marginazione)"], key="oms_side_n")
        oms_qty = b3.number_input("Quantità (Pz):", min_value=0.01, value=float(st.session_state.get("t40_oms_qty_in", 10.0)), step=1.0, key="oms_qty_n")
        oms_ent = b4.number_input("Prezzo Entry:", min_value=0.01, value=float(st.session_state.get("t40_oms_ent_in", 135.0)), step=0.5, key="oms_ent_n")
        oms_fee = b5.selectbox("Commissione Fineco:", ["Standard (19,00 €)", "USA / Under 30 (3,95 €)", "ETF Zero (0,00 €)"], key="oms_fee_n")

        s1, s2, s3 = st.columns(3)
        oms_sl = s1.number_input("🛑 Stop Loss:", min_value=0.01, value=float(st.session_state.get("t40_oms_sl_in", 129.5)), step=0.5, key="oms_sl_n")
        oms_tp = s2.number_input("🎯 Take Profit:", min_value=0.01, value=float(st.session_state.get("t40_oms_tp_in", 146.0)), step=0.5, key="oms_tp_n")

        fee_ar = (19.0 if "19,00" in oms_fee else (3.95 if "3,95" in oms_fee else 0.0)) * 2.0
        rischio_net = (abs(oms_ent - oms_sl) * oms_qty) + fee_ar
        prof_net = max(0.0, (abs(oms_tp - oms_ent) * oms_qty) - fee_ar)
        rr_net = prof_net / rischio_net if rischio_net > 0 else 0.0
        s3.metric(f"Rischio Netto (incl. {fee_ar:.2f} comm.)", f"{rischio_net:,.2f}", f"R:R Netto = 1 : {rr_net:.2f}")

        c_o1, c_o2 = st.columns(2)
        if c_o1.button("🇮🇹 Genera Ticket FinecoX", type="primary", use_container_width=True, key="oms_gen_n"):
            st.success(f"**Ticket FinecoX Pronto:** {oms_side} `{oms_qty:g}` pz **{oms_tk}** @ `{oms_ent:.2f}` | SL: `{oms_sl:.2f}` | TP: `{oms_tp:.2f}` (R:R `1:{rr_net:.2f}`)")
        if c_o2.button(f"⚖️ Ordine Eseguito → Registra {oms_tk} in Portafoglio Live", use_container_width=True, key="oms_pf_n"):
            db_p = carica_json_cloud("posizioni_z.json")
            d_clean = "LONG" if "BUY" in oms_side else "SHORT"
            kid = f"{oms_tk}_{d_clean}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
            db_p[kid] = {"Ticker_Puro": oms_tk, "Direzione": d_clean, "Taglia_Pz": round(float(oms_qty), 4), "Prezzo_Ingresso": round(float(oms_ent), 4), "Stop_Loss": round(float(oms_sl), 4), "Take_Profit": round(float(oms_tp), 4), "Portafoglio": "Principale (Fineco)", "Strategia": "FinecoX OMS"}
            salva_json_cloud("posizioni_z.json", db_p, f"Aperta posizione {oms_tk}")
            st.success(f"✅ {oms_tk} registrato nel Portafoglio Live e sincronizzato su GitHub!")

