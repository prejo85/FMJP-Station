import streamlit as st
import pandas as pd
from moduli.core import naviga_a, genera_report_pdf

GLOSSARIO_QUANT = [
    {
        "Termine": "POC (Point of Control)",
        "Categoria": "Analisi Volumetrica",
        "Definizione": "Il livello di prezzo esatto in cui è stato scambiato il maggior volume di contratti/azioni in un determinato periodo.",
        "Uso Operativo": "Funge da calamita e supporto/resistenza istituzionale. Quando tutti i POC sono sotto il prezzo, i grandi capitali sono in profitto e difendono il trend.",
        "Modulo": "📁 Analisi Triple-POC"
    },
    {
        "Termine": "VAH / VAL (Value Area High / Low)",
        "Categoria": "Analisi Volumetrica",
        "Definizione": "I limiti superiore e inferiore della fascia di prezzo in cui si è concentrato il 70% degli scambi totali attorno al POC.",
        "Uso Operativo": "Indicano la zona di equilibrio (fair value). Uscite impulsive dalla Value Area segnalano l'inizio di un nuovo trend direzionale.",
        "Modulo": "📁 Analisi Triple-POC"
    },
    {
        "Termine": "Candela Marubozu",
        "Categoria": "Price Action",
        "Definizione": "Candela direzionale ad ampio range con corpo pieno (≥ 70-75% del totale) e ombre quasi assenti.",
        "Uso Operativo": "Certifica l'ingresso deciso degli istituzionali e filtra i falsi breakout sulle resistenze Swing High o Falling Wedge.",
        "Modulo": "🚀 Breakout Swing & Higher Low"
    },
    {
        "Termine": "CHoCH & BOS (Smart Money Concepts)",
        "Categoria": "Smart Money Concepts",
        "Definizione": "BOS (Break of Structure) è la rottura di un supporto/resistenza in direzione del trend; CHoCH (Change of Character) è la prima rottura contraria che segnala inversione.",
        "Uso Operativo": "Dopo un CHoCH rialzista, si attende il ritracciamento nella Zona OTE (0.618–0.786 di Fibonacci) per entrare con Stop Loss stretto.",
        "Modulo": "📐 Strategia CHoCH + BOS + Fibonacci"
    },
    {
        "Termine": "Zona OTE (Optimal Trade Entry)",
        "Categoria": "Smart Money Concepts",
        "Definizione": "Fascia di ritracciamento compresa tra il 61,8% e il 78,6% di Fibonacci calcolata sull'impulso che ha generato il CHoCH.",
        "Uso Operativo": "Permette ingressi a sconto con rapporto Rischio/Rendimento (R:R) superiore a 1:2.5 senza rincorrere i massimi.",
        "Modulo": "📐 Strategia CHoCH + BOS + Fibonacci"
    },
    {
        "Termine": "Esponente di Hurst (H)",
        "Categoria": "Econometria & Regimi",
        "Definizione": "Misura statistica (da 0 a 1) della memoria di una serie storica: H > 0.55 indica trend persistente, H < 0.45 indica ritorno alla media, H ≈ 0.50 indica rumore casuale.",
        "Uso Operativo": "Serve a scegliere la strategia giusta: Breakout se H > 0.55, Mean-Reversion/POC se H < 0.45, riduzione taglia se H ≈ 0.50.",
        "Modulo": "🧭 Regime Hurst & Test ADF"
    },
    {
        "Termine": "Z-Score (50g)",
        "Categoria": "Statistica & Eccessi",
        "Definizione": "Numero di deviazioni standard di cui il prezzo attuale si discosta dalla sua retta di regressione o media mobile a 50 periodi.",
        "Uso Operativo": "Valori ≤ -1.5/-2.0 indicano eccesso ribassista ('zona coma' o ipervenduto); valori ≥ +2.0 indicano eccesso euforico.",
        "Modulo": "💤 Aziende da Coma"
    },
    {
        "Termine": "Modelli GARCH / GJR-GARCH / EGARCH",
        "Categoria": "Volatilità & Rischio",
        "Definizione": "Modelli econometrici che stimano la volatilità condizionale futura catturando i cluster di turbolenza e l'effetto panico asimmetrico.",
        "Uso Operativo": "Anticipa i cambi di trend: compressioni sotto il 15° percentile (Squeeze) precedono esplosioni direzionali; picchi oltre l'85° percentile in calo segnano i minimi.",
        "Modulo": "📈 Analisi GARCH Volatilità"
    },
    {
        "Termine": "Curva Underwater & Max Underwater (gg)",
        "Categoria": "Volatilità & Rischio",
        "Definizione": "Rappresenta la perdita percentuale dai massimi storici in ogni istante e il numero massimo di giorni consecutivi passati in perdita.",
        "Uso Operativo": "Misura la sopportabilità psicologica e finanziaria di un asset o portafoglio durante i mercati orso.",
        "Modulo": "📊 Comparazione Asset"
    },
    {
        "Termine": "VaR & CVaR (95%)",
        "Categoria": "Volatilità & Rischio",
        "Definizione": "Value at Risk: perdita massima attesa nel 95% degli scenari Monte Carlo. CVaR (Expected Shortfall): perdita media nel peggior 5% dei casi (Cigni Neri).",
        "Uso Operativo": "Calibra la dimensione massima della posizione affinché un crollo estremo non comprometta il capitale.",
        "Modulo": "🎲 Monte Carlo & Value at Risk"
    },
    {
        "Termine": "RVOL & CMF (Chaikin Money Flow)",
        "Categoria": "Flussi Istituzionali",
        "Definizione": "RVOL è il rapporto tra volume attuale e media a 20g; CMF misura se le chiusure avvengono vicino ai massimi con volumi crescenti.",
        "Uso Operativo": "RVOL > 1.3x e CMF > 0 certificano accumulazione reale da parte dei fondi istituzionali.",
        "Modulo": "📉 Studio Drawdown & Futures"
    },
    {
        "Termine": "PEAD (Post-Earnings Announcement Drift)",
        "Categoria": "Anomalie & Event Study",
        "Definizione": "Tendenza di un titolo che batte le stime sugli utili (EPS Surprise) a continuare a sovraperformare nei 20–60 giorni successivi.",
        "Uso Operativo": "Evita ingressi prima della trimestrale (rischio gap) e sfrutta i ritracciamenti successivi a sorprese positive.",
        "Modulo": "📊 Event Study Trimestrali (PEAD)"
    },
    {
        "Termine": "Cointegrazione & Half-Life",
        "Categoria": "Arbitraggio Statistico",
        "Definizione": "Legame statistico di lungo periodo tra due asset (Test Engle-Granger p < 0.05). L'Half-Life indica i giorni medi per dimezzare lo spread.",
        "Uso Operativo": "Permette strategie Market Neutral Long/Short quando lo Z-Score dello spread supera ±2.0.",
        "Modulo": "⚖️ Pairs Trading & Cointegrazione"
    },
    {
        "Termine": "Walk-Forward Efficiency (WFE) & Deflated Sharpe",
        "Categoria": "Validazione & AI",
        "Definizione": "WFE confronta il rendimento Out-of-Sample con quello In-Sample; il Deflated Sharpe penalizza lo Sharpe Ratio in base ai test effettuati.",
        "Uso Operativo": "Filtri anti-overfitting: WFE ≥ 50% e DSR ≥ 85% confermano che la strategia non è frutto del caso.",
        "Modulo": "🔬 Walk-Forward & Deflated Sharpe"
    },
    {
        "Termine": "Frontiera Efficiente & Risk-Parity",
        "Categoria": "Portafoglio & Bond",
        "Definizione": "Markowitz massimizza il rendimento per unità di rischio (Max Sharpe); Risk-Parity pesa i titoli sull'inverso della loro volatilità.",
        "Uso Operativo": "Ottimizza l'allocazione del capitale riducendo la concentrazione su singoli asset troppo volatili.",
        "Modulo": "📈 Frontiera Efficiente Markowitz"
    },
    {
        "Termine": "TIR & MIRR Obbligazionario",
        "Categoria": "Portafoglio & Bond",
        "Definizione": "TIR è il rendimento annuo composto a scadenza; MIRR ipotizza il reinvestimento delle cedole a un tasso prudenziale realistico.",
        "Uso Operativo": "Calcola la redditività nettissima di BTP e corporate dopo ritenuta fiscale (12,5%/26%) e bollo (0,20%).",
        "Modulo": "🏛️ Simulatore Obbligazioni & BTP"
    },
]
def render_accademia_pdf():
    st.subheader("📚 Accademia Quantitativa, Glossario Interattivo & Manuali PDF")
    st.caption("Consulta ogni termine tecnico utilizzato nella piattaforma, apri subito il relativo laboratorio oppure scarica il Manuale Operativo in PDF.")

    df_gloss = pd.DataFrame(GLOSSARIO_QUANT)

    g_c1, g_c2, g_c3 = st.columns([1.5, 1.2, 1.1])
    with g_c1:
        q_gloss = st.text_input("🔍 Cerca termine o parola chiave:", value="", placeholder="Es: POC, Hurst, GARCH, OTE, VaR...", key="gloss_search_in").strip().lower()
    with g_c2:
        cat_list = ["Tutte le Categorie"] + sorted(df_gloss["Categoria"].unique().tolist())
        cat_sel = st.selectbox("📂 Filtra per Area Tematica:", cat_list, key="gloss_cat_sel")
    with g_c3:
        st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        sezioni_pdf = [
            ("1. Architettura della Piattaforma QuantAnalisys Pro",
             "QuantAnalisys Pro integra analisi volumetrica istituzionale, econometria, machine learning e gestione del rischio in un'unica sala operativa."),
        ]
        for item in GLOSSARIO_QUANT:
            sezioni_pdf.append((
                f"{item['Termine']} [{item['Categoria']}]",
                f"Definizione: {item['Definizione']}\nUso Operativo ({item['Modulo']}): {item['Uso Operativo']}"
            ))
        pdf_bytes = genera_report_pdf(
            "MANUALE OPERATIVO & GLOSSARIO QUANTANALISYS PRO",
            "Guida Completa agli Indicatori, Modelli Econometrici e Strategie",
            sezioni_pdf,
            {"Tabella Riepilogativa Termini & Moduli": df_gloss[["Termine", "Categoria", "Modulo"]]}
        )
        st.download_button(
            "📄 Scarica Manuale & Glossario (PDF)",
            data=pdf_bytes,
            file_name="Manuale_Glossario_QuantAnalisys_Pro.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )

    df_view = df_gloss.copy()
    if cat_sel != "Tutte le Categorie":
        df_view = df_view[df_view["Categoria"] == cat_sel]
    if q_gloss:
        mask = (
            df_view["Termine"].str.lower().str.contains(q_gloss)
            | df_view["Definizione"].str.lower().str.contains(q_gloss)
            | df_view["Uso Operativo"].str.lower().str.contains(q_gloss)
        )
        df_view = df_view[mask]

    st.markdown("---")
    if df_view.empty:
        st.warning("Nessun termine trovato con i filtri selezionati.")
    else:
        for idx_g, row_g in df_view.iterrows():
            with st.container(border=True):
                c_t1, c_t2 = st.columns([3.2, 1.0])
                with c_t1:
                    st.markdown(f"#### {row_g['Termine']}  `{row_g['Categoria']}`")
                    st.markdown(f"**Cos'è:** {row_g['Definizione']}")
                    st.markdown(f"**Come si usa:** {row_g['Uso Operativo']}")
                with c_t2:
                    st.markdown("<div style='padding-top: 18px;'></div>", unsafe_allow_html=True)
                    if st.button("Apri Studio ➡️", key=f"gloss_jump_{idx_g}", use_container_width=True):
                        naviga_a(row_g["Modulo"])
                        st.rerun()
