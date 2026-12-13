import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from moduli.core import (
    get_base64_img, naviga_a, gestisci_alert_cloud, carica_json_cloud
)

load_dotenv()

st.set_page_config(
    layout="wide",
    page_title="QuantAnalisys Pro",
    page_icon="logo_fmjp.png",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# 1. SCHERMATA DI LOGIN
# ==============================================================================
if "autenticato" not in st.session_state:
    st.session_state["autenticato"] = False

if not st.session_state["autenticato"]:
    bg_b64 = get_base64_img("sfondo_login.png")
    bg_css = (
        f"background-image: linear-gradient(rgba(7, 8, 13, 0.45), rgba(7, 8, 13, 0.72)), url('data:image/png;base64,{bg_b64}');"
        if bg_b64 else "background: radial-gradient(circle at top right, #111524 0%, #07080d 100%);"
    )
    st.markdown(f"""
    <style>
        section[data-testid="stSidebar"] {{ display: none !important; }}
        .stApp {{ {bg_css} background-size: cover !important; background-position: center !important; }}
        div[data-testid="stForm"] {{
            background: rgba(9, 11, 17, 0.78) !important; backdrop-filter: blur(10px) !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important; border-radius: 16px !important;
            padding: 20px !important; max-width: 360px !important; margin: 0 auto !important;
        }}
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 12vh;'></div>", unsafe_allow_html=True)
    _, col_c, _ = st.columns([1.4, 1.6, 1.4])
    with col_c:
        with st.form("login_form"):
            st.markdown("<h2 style='text-align:center; color:#f8fafc;'>📐 QUANTANALISYS PRO</h2>", unsafe_allow_html=True)
            u_in = st.text_input("👤 Nome Utente")
            p_in = st.text_input("🔑 Password", type="password")
            if st.form_submit_button("🚀 Accedi alla Piattaforma", use_container_width=True):
                if u_in.strip() == os.getenv("APP_USERNAME", "admin") and p_in == os.getenv("APP_PASSWORD", "1234"):
                    st.session_state["autenticato"] = True
                    st.rerun()
                else:
                    st.error("❌ Credenziali non valide.")
    st.stop()

# ==============================================================================
# 2. STILE GLOBALE DARK PREMIUM
# ==============================================================================
st.markdown("""
<style>
    section[data-testid="stSidebar"] { display: none !important; }
    button[kind="header"] { display: none !important; }
    .stApp { background: radial-gradient(circle at top right, #111524 0%, #07080d 100%) !important; color: #f1f5f9 !important; }
    div[data-testid="stMetric"] {
        background: rgba(13, 17, 28, 0.75) !important; border: 1px solid rgba(56, 189, 248, 0.14) !important;
        border-radius: 12px !important; backdrop-filter: blur(12px);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. MENU COMPLETO & TOP NAVIGATION BAR (CON IL TUO LOGO FMJP)
# ==============================================================================
MENU_MODULI = [
    "🏠 Home Page",
    "🧪 TradingView Pro",
    "📁 Analisi Triple-POC",
    "🚀 Breakout Swing & Higher Low",
    "📐 Strategia CHoCH + BOS + Fibonacci",
    "🎯 Radar POC & Audit AI",
    "🚦 Verdetto Quantitativo (Compra/Scarta)",
    "🧭 Scanner Quantitativo 8-Pilastri",
    "💤 Aziende da Coma",
    "⚖️ Gestione Portafoglio Live (Gross/Net & Corr)",
    "📊 Comparazione Asset",
    "📈 Frontiera Efficiente Markowitz",
    "🏛️ Simulatore Obbligazioni & BTP",
    "📉 Studio Drawdown & Futures",
    "📈 Analisi GARCH Volatilità",
    "📊 Dashboard Drawdown & Recovery",
    "🧭 Regime Hurst & Test ADF",
    "📅 Scanner Stagionalità & T-Test",
    "🔀 Test di Shuffle & Drift",
    "⚖️ Pairs Trading & Cointegrazione",
    "📊 Event Study Trimestrali (PEAD)",
    "💎 Edge Statistico Buyback",
    "🎲 Monte Carlo & Value at Risk",
    "🤖 Meta-Labeling AI (Random Forest)",
    "🔬 Walk-Forward & Deflated Sharpe",
    "🛡️ Screener Indici & VIX",
    "📉 Drop Giornaliero Cumulato",
    "🤖 Esecuzione OMS / EMS (Bracket API)",
    "📚 Accademia, Glossario & Manuali PDF",
]

if "modulo_attivo" not in st.session_state:
    st.session_state["modulo_attivo"] = "🏠 Home Page"

scelta_modulo = st.session_state["modulo_attivo"]
logo_b64 = get_base64_img("logo_fmjp.png")

# Raccolta notifiche live per la campanella
db_al_nav, _, _ = gestisci_alert_cloud(azione="leggi")
db_pf_nav = carica_json_cloud("posizioni_z.json")
notifiche_attive = []
oggi_nav = pd.Timestamp.now().normalize()

for k_n, v_n in db_al_nav.items():
    if isinstance(v_n, dict) and v_n.get("Stato") == "ATTIVO":
        tk_n = str(v_n.get("Ticker", "")).upper()
        if v_n.get("Tipo_Geometria") == "vertical":
            dt_sc = pd.to_datetime(str(v_n.get("x0", ""))[:10], errors="coerce")
            gg_m = int((dt_sc - oggi_nav).days) if pd.notna(dt_sc) else 999
            if gg_m <= 5:
                notifiche_attive.append(("⏳ Scadenza", tk_n, f"{v_n.get('Regola')} (tra {gg_m}g)"))
        else:
            notifiche_attive.append(("🔔 Alert", tk_n, f"{v_n.get('Regola')} ({v_n.get('Timeframe_Label', '')})"))

for k_p, v_p in db_pf_nav.items():
    if isinstance(v_p, dict) and v_p.get("Direzione") in ["LONG", "SHORT"]:
        notifiche_attive.append(("⚖️ Posizione", str(v_p.get("Ticker_Puro", "")).upper(), f"{v_p.get('Direzione')} {v_p.get('Taglia_Pz')} pz @ {v_p.get('Prezzo_Ingresso')}"))

# TOP HEADER BAR CON LOGO FMJP
top_b1, top_b2, top_b3, top_b4, top_b5, top_b6 = st.columns([1.25, 1.55, 1.35, 0.85, 0.75, 0.60])

with top_b1:
    lc1, lc2 = st.columns([0.45, 0.55])
    with lc1:
        if logo_b64:
            st.markdown(f"<img src='data:image/png;base64,{logo_b64}' style='width:56px; border-radius:10px; box-shadow:0 3px 12px rgba(56,189,248,0.3);'>", unsafe_allow_html=True)
    with lc2:
        st.markdown("<div style='padding-top:8px;'></div>", unsafe_allow_html=True)
        if st.button("🏠 Home", use_container_width=True, key="nav_home_btn"):
            naviga_a("🏠 Home Page")
            st.rerun()

with top_b2:
    st.markdown("<div style='padding-top:8px;'></div>", unsafe_allow_html=True)
    idx_m = MENU_MODULI.index(scelta_modulo) if scelta_modulo in MENU_MODULI else 0
    sel_dd = st.selectbox("Naviga Modulo:", MENU_MODULI, index=idx_m, label_visibility="collapsed", key="nav_dropdown_top")
    if sel_dd != scelta_modulo:
        naviga_a(sel_dd)
        st.rerun()

with top_b3:
    st.markdown("<div style='padding-top:8px;'></div>", unsafe_allow_html=True)
    cerca_globale = st.text_input("Ricerca:", value="", placeholder="🔍 Cerca ticker (NVDA) o studio...", label_visibility="collapsed", key="nav_search_top").strip()

with top_b4:
    st.markdown("<div style='padding-top:8px;'></div>", unsafe_allow_html=True)
    if st.button("📚 Glossario", use_container_width=True, key="nav_glossario_btn"):
        naviga_a("📚 Accademia, Glossario & Manuali PDF")
        st.rerun()

with top_b5:
    st.markdown("<div style='padding-top:8px;'></div>", unsafe_allow_html=True)
    with st.popover(f"🔔 ({len(notifiche_attive)})", use_container_width=True):
        st.markdown(f"##### 🔔 Notifiche Live ({len(notifiche_attive)})")
        if notifiche_attive:
            for idx_not, (tp_n, tk_n, ds_n) in enumerate(notifiche_attive[:12]):
                nc1, nc2 = st.columns([2.4, 1.0])
                with nc1:
                    st.caption(f"**{tp_n} • {tk_n}** — {ds_n}")
                with nc2:
                    if st.button("Apri", key=f"not_a_{idx_not}_{tk_n}"):
                        st.session_state["tv_test_tk"] = tk_n
                        naviga_a("🧪 TradingView Pro")
                        st.rerun()
        else:
            st.info("Nessuna notifica attiva.")

with top_b6:
    st.markdown("<div style='padding-top:8px;'></div>", unsafe_allow_html=True)
    if st.button("🔒 Esci", use_container_width=True, key="nav_logout_top"):
        st.session_state["autenticato"] = False
        st.rerun()

# Pannello risultati Ricerca Globale
if cerca_globale:
    q_up, q_low = cerca_globale.upper(), cerca_globale.lower()
    mod_match = [m for m in MENU_MODULI if q_low in m.lower()]
    with st.container(border=True):
        st.markdown(f"##### 🔎 Ricerca Rapida per `{cerca_globale}`")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            if st.button(f"🧪 TradingView ({q_up})", use_container_width=True):
                st.session_state["tv_test_tk"] = q_up
                naviga_a("🧪 TradingView Pro")
                st.rerun()
        with r2:
            if st.button(f"🚦 Verdetto 7-Studi ({q_up})", use_container_width=True):
                st.session_state["verdetto_jump_tk"] = q_up
                naviga_a("🚦 Verdetto Quantitativo (Compra/Scarta)")
                st.rerun()
        with r3:
            if st.button(f"🧭 8-Pilastri ({q_up})", use_container_width=True):
                st.session_state["s8_custom_tk_in"] = q_up
                naviga_a("🧭 Scanner Quantitativo 8-Pilastri")
                st.rerun()
        with r4:
            if st.button(f"💤 Aziende da Coma ({q_up})", use_container_width=True):
                st.session_state["coma_custom_in"] = q_up
                naviga_a("💤 Aziende da Coma")
                st.rerun()
        if mod_match:
            st.caption("📂 **Studi corrispondenti:**")
            cols_m = st.columns(min(4, len(mod_match)))
            for idx_mm, mm in enumerate(mod_match[:4]):
                with cols_m[idx_mm]:
                    if st.button(mm, use_container_width=True, key=f"srch_m_{idx_mm}"):
                        naviga_a(mm)
                        st.rerun()

st.markdown("---")

# ==============================================================================
# 4. ROUTER MODULI SEPARATI
# ==============================================================================
if scelta_modulo == "🏠 Home Page":
    from moduli.home import render_home
    render_home()
elif scelta_modulo == "📚 Accademia, Glossario & Manuali PDF":
    from moduli.accademia_pdf import render_accademia_pdf
    render_accademia_pdf()
elif scelta_modulo in ["🧪 TradingView Pro", "📁 Analisi Triple-POC", "🚀 Breakout Swing & Higher Low", "📐 Strategia CHoCH + BOS + Fibonacci"]:
    from moduli.analisi_tecnica import render_analisi_tecnica
    render_analisi_tecnica(scelta_modulo)
elif scelta_modulo in ["🎯 Radar POC & Audit AI", "🚦 Verdetto Quantitativo (Compra/Scarta)", "🧭 Scanner Quantitativo 8-Pilastri", "💤 Aziende da Coma"]:
    from moduli.scanner_ai import render_scanner_ai
    render_scanner_ai(scelta_modulo)
elif scelta_modulo in ["⚖️ Gestione Portafoglio Live (Gross/Net & Corr)", "📊 Comparazione Asset", "📈 Frontiera Efficiente Markowitz", "🏛️ Simulatore Obbligazioni & BTP", "📉 Studio Drawdown & Futures", "📈 Analisi GARCH Volatilità", "📊 Dashboard Drawdown & Recovery"]:
    from moduli.portafoglio_rischio import render_portafoglio_rischio
    render_portafoglio_rischio(scelta_modulo)
else:
    from moduli.statistica_oms import render_statistica_oms
    render_statistica_oms(scelta_modulo)

