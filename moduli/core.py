import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import json
import os
import base64
from io import BytesIO
from scipy import stats
from scipy.signal import argrelextrema
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

T_ID = os.getenv("TELEGRAM_CHAT_ID", "2072895073")
BOT_TOKEN = os.getenv("TELEGRAM_TOKEN")
TESTA_INTERNET = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}

FALLBACK_USA = "AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,BRK-B,JPM,V,AVGO,COST,NFLX,AMD,PLTR"
FALLBACK_ITA = (
    "A2A.MI,ACE.MI,AMP.MI,ANIM.MI,AZM.MI,BAMI.MI,BC.MI,BGN.MI,BMED.MI,BMPS.MI,BPER.MI,BPSO.MI,BRE.MI,"
    "CPR.MI,DIA.MI,DLG.MI,ENEL.MI,ENI.MI,ERG.MI,FBK.MI,G.MI,HER.MI,IG.MI,INW.MI,IP.MI,IRE.MI,ISP.MI,"
    "IVG.MI,LDO.MI,MAIRE.MI,MB.MI,MONC.MI,NEXI.MI,PIRC.MI,PRY.MI,PST.MI,RACE.MI,REC.MI,SFER.MI,SL.MI,"
    "SPM.MI,SRG.MI,STLAM.MI,STMPA.MI,TEN.MI,TGYM.MI,TRN.MI,UCG.MI,UNI.MI"
)
FALLBACK_EU = (
    "ASML.AS,SAP.DE,MC.PA,OR.PA,SIE.DE,TTE.PA,SAN.MC,ALV.DE,AIR.PA,SU.PA,DTE.DE,IBE.MC,BNP.PA,CS.PA,"
    "ENEL.MI,ISP.MI,UCG.MI,ENI.MI,RACE.MI,STLAM.MI,INGA.AS,AD.AS,ABI.BR,BAS.DE,BAYN.DE,BMW.DE,MBG.DE,"
    "VOW3.DE,ADS.DE,DBK.DE,IFX.DE,MUV2.DE,RWE.DE,KER.PA,RMS.PA,EL.PA,DG.PA,AI.PA,SAF.PA,BBVA.MC,ITX.MC"
)
FALLBACK_CRYPTO = (
    "BTC-USD,ETH-USD,XRP-USD,BNB-USD,SOL-USD,DOGE-USD,ADA-USD,TRX-USD,AVAX-USD,LINK-USD,DOT-USD,"
    "XLM-USD,BCH-USD,SUI-USD,LTC-USD,NEAR-USD,UNI-USD,APT-USD,ICP-USD,ETC-USD,RENDER-USD,FET-USD,AAVE-USD"
)
GERARCHIA_MERCATI = {
    "🇺🇸 USA": {
        "S&P 500": ["Large Cap (>10B)", "Tutte (500 titoli)"],
        "NASDAQ (Tutti / Tech)": ["Large Cap (>10B)", "Mid Cap (2B–10B)", "Small Cap (300M–2B)"],
        "NASDAQ 100": ["Large Cap (>10B)"],
        "NYSE (New York Stock Exchange)": ["Large Cap (>10B)", "Mid Cap (2B–10B)", "Small Cap (300M–2B)"],
    },
    "🇮🇹 Italia (Borsa Italiana)": {
        "FTSE MIB": ["Large Cap (>10B)"],
        "FTSE Italia Mid Cap": ["Mid Cap (2B–10B)"],
        "FTSE Italia Small Cap": ["Small Cap (300M–2B)"],
        "Tutte (.MI Completo)": ["Tutte le Cap"],
    },
    "🇪🇺 Europa": {
        "EURO STOXX 50": ["Large Cap (>10B)"],
        "DAX 40 (Germania .DE)": ["Large Cap (>10B)"],
        "CAC 40 (Francia .PA)": ["Large Cap (>10B)"],
        "IBEX 35 (Spagna .MC)": ["Large Cap (>10B)"],
        "AEX 25 (Olanda .AS)": ["Large Cap (>10B)"],
        "Europa Top 300 (Combinato)": ["Large Cap (>10B)"],
    },
    "🪙 Crypto": {
        "TOTAL 1 & 2 (Top 30)": ["Large Cap (>10B)"],
        "TOTAL 3 Altcoins (Rank 31–200)": ["Mid / Small Cap"],
    },
    "📊 Futures & Indici Globali": {
        "Indici Azionari USA (ES, NQ, YM, RTY)": ["Contratti Futures"],
        "Indici Azionari Europa (DAX, STOXX, FTSE MIB)": ["Contratti Futures / Indici"],
        "Metalli & Energia (Oro, Argento, Petrolio, Gas)": ["Contratti Futures"],
        "Obbligazioni & Valute (T-Note, Bund, EUR/USD)": ["Contratti Futures / FX"],
        "Paniere Completo Futures (Tutti)": ["Contratti Futures"],
    },
    "🏭 Settori & ETF Tematici": {
        "USA — Tutti gli 11 Settori SPDR (XLK, XLF, XLC...)": ["ETF Settoriali USA"],
        "USA — Settori Ciclici & Growth (XLK, XLY, XLC, XLF, XLI)": ["ETF Settoriali USA"],
        "USA — Settori Difensivi & Real Asset (XLV, XLP, XLU, XLB, XLRE, XLE)": ["ETF Settoriali USA"],
        "Europa — Settori STOXX 600 (.DE — Banche, Tech, Auto, Difesa...)": ["ETF Settoriali Europa"],
        "Macro & Tematici USA (Semiconduttori, Biotech, Bond, Oro, Difesa)": ["ETF Tematici & Macro"],
    }
}

NOMI_STRUMENTI_NOTI = {
    "ES=F": "E-Mini S&P 500 Future", "NQ=F": "E-Mini Nasdaq-100 Future",
    "^GSPC": "Indice S&P 500 (Cash)", "^NDX": "Indice Nasdaq-100 (Cash)",
    "^DJI": "Indice Dow Jones Industrial", "^RUT": "Indice Russell 2000",
    "^GDAXI": "Indice DAX 40 (Germania)", "^STOXX50E": "Indice EURO STOXX 50",
    "FTSEMIB.MI": "Indice FTSE MIB (Italia)", "^FCHI": "Indice CAC 40 (Francia)",
    "GC=F": "Oro (Gold Future)", "SI=F": "Argento (Silver Future)",
    "CL=F": "Petrolio WTI (Crude Oil)", "NG=F": "Gas Naturale",
    "EURUSD=X": "Cambio EUR / USD", "DX-Y.NYB": "US Dollar Index (DXY)",
    "XLK": "USA — Tecnologia (SPDR)", "XLF": "USA — Finanziari (SPDR)",
    "XLC": "USA — Comunicazione (SPDR)", "XLV": "USA — Sanità (SPDR)",
    "XLY": "USA — Consumi Discrezionali (SPDR)", "XLP": "USA — Beni Prima Necessità (SPDR)",
    "XLE": "USA — Energia (SPDR)", "XLI": "USA — Industriali (SPDR)",
    "XLB": "USA — Materiali (SPDR)", "XLU": "USA — Utility (SPDR)",
    "XLRE": "USA — Immobiliare (SPDR)", "TLT": "Treasury USA 20+ Anni",
    "GLD": "Oro Fisico Spot (GLD)", "SLV": "Argento Fisico Spot (SLV)",
    "SMH": "Semiconduttori (VanEck ETF)"
}
def get_base64_img(percorso_img):
    if os.path.exists(percorso_img):
        with open(percorso_img, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

def naviga_a(destinazione):
    corrente = st.session_state.get("modulo_attivo", "🏠 Home Page")
    if destinazione and destinazione != corrente:
        if destinazione == "🏠 Home Page":
            st.session_state["cronologia_moduli"] = []
        else:
            crono = st.session_state.get("cronologia_moduli", [])
            if not crono or crono[-1] != corrente:
                crono.append(corrente)
            st.session_state["cronologia_moduli"] = crono[-15:]
        st.session_state["modulo_attivo"] = destinazione

def invia_a_oms_finecox(ticker, entry, sl, tp, qty, side="BUY (Long)"):
    st.session_state["t40_oms_tk_in"] = str(ticker).strip().upper()
    st.session_state["t40_oms_ent_in"] = round(float(entry), 4 if float(entry) < 10 else 2)
    st.session_state["t40_oms_sl_in"] = round(float(sl), 4 if float(sl) < 10 else 2)
    st.session_state["t40_oms_tp_in"] = round(float(tp), 4 if float(tp) < 10 else 2)
    st.session_state["t40_oms_qty_in"] = max(0.01, round(float(qty), 2))
    st.session_state["t40_oms_side_sel"] = side
    naviga_a("🤖 Esecuzione OMS / EMS (Bracket API)")

def sync_file_github(percorso_file, contenuto_dict, messaggio_commit):
    gh_token = os.getenv("GITHUB_TOKEN")
    gh_repo = os.getenv("GITHUB_REPO")
    if not gh_token or not gh_repo:
        return False, "GITHUB_TOKEN o GITHUB_REPO non configurati."
    url_api = f"https://api.github.com/repos/{gh_repo}/contents/{percorso_file}"
    headers = {"Authorization": f"token {gh_token}", "Accept": "application/vnd.github.v3+json"}
    sha_esistente = None
    try:
        r_get = requests.get(url_api, headers=headers, timeout=10)
        if r_get.status_code == 200:
            sha_esistente = r_get.json().get("sha")
    except Exception:
        pass
    payload = {
        "message": messaggio_commit,
        "content": base64.b64encode(json.dumps(contenuto_dict, indent=4).encode("utf-8")).decode("utf-8")
    }
    if sha_esistente:
        payload["sha"] = sha_esistente
    try:
        r_put = requests.put(url_api, headers=headers, json=payload, timeout=10)
        return (r_put.status_code in (200, 201)), f"HTTP {r_put.status_code}"
    except Exception as ex:
        return False, str(ex)

def carica_json_cloud(percorso_file):
    if not os.path.exists(percorso_file):
        gh_token = os.getenv("GITHUB_TOKEN")
        gh_repo = os.getenv("GITHUB_REPO")
        if gh_token and gh_repo:
            try:
                url_api = f"https://api.github.com/repos/{gh_repo}/contents/{percorso_file}"
                headers = {"Authorization": f"token {gh_token}", "Accept": "application/vnd.github.v3+json"}
                res = requests.get(url_api, headers=headers, timeout=8)
                if res.status_code == 200:
                    raw_txt = base64.b64decode(res.json().get("content", "")).decode("utf-8")
                    with open(percorso_file, "w", encoding="utf-8") as f_init:
                        f_init.write(raw_txt)
            except Exception:
                pass
    if os.path.exists(percorso_file):
        try:
            with open(percorso_file, "r", encoding="utf-8") as f_r:
                dati = json.load(f_r)
            return dati if isinstance(dati, dict) else {}
        except Exception:
            return {}
    return {}

def salva_json_cloud(percorso_file, contenuto_dict, messaggio_commit):
    with open(percorso_file, "w", encoding="utf-8") as f_w:
        json.dump(contenuto_dict, f_w, indent=4)
    return sync_file_github(percorso_file, contenuto_dict, messaggio_commit)

def gestisci_alert_cloud(azione="leggi", nuovi_items=None, filtra_rimozione=None, msg_commit="Aggiornamento alert"):
    file_alerts = "alerts_geometrici_v2.json"
    db_alerts = carica_json_cloud(file_alerts)
    if azione == "leggi":
        return db_alerts, True, ""
    if azione == "aggiungi" and isinstance(nuovi_items, dict):
        db_alerts.update(nuovi_items)
        ok_gh, msg_gh = salva_json_cloud(file_alerts, db_alerts, msg_commit)
        return db_alerts, ok_gh, msg_gh
    if azione == "elimina" and callable(filtra_rimozione):
        chiavi_da_togliere = [k for k, v in db_alerts.items() if filtra_rimozione(k, v)]
        if chiavi_da_togliere:
            for k in chiavi_da_togliere:
                del db_alerts[k]
            ok_gh, msg_gh = salva_json_cloud(file_alerts, db_alerts, msg_commit)
            return db_alerts, ok_gh, msg_gh
        return db_alerts, True, "Nessun alert da rimuovere"
    return db_alerts, False, "Azione non valida"

def invia_messaggio_telegram_sbloccato(chat_id, testo_messaggio):
    if not BOT_TOKEN:
        return False
    payload = {"chat_id": int(chat_id), "text": str(testo_messaggio), "parse_mode": "HTML", "disable_web_page_preview": False}
    try:
        url_pulito = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        res = requests.post(url_pulito, data=json.dumps(payload), headers=TESTA_INTERNET, timeout=12)
        return res.status_code == 200
    except Exception:
        return False
def _parse_market_cap(val):
    try:
        if val is None or val == "" or str(val).upper() in ("NA", "N/A", "NONE"):
            return 0.0
        s = str(val).replace("$", "").replace(",", "").strip().upper()
        if s.endswith("T"):
            return float(s[:-1]) * 1e12
        if s.endswith("B"):
            return float(s[:-1]) * 1e9
        if s.endswith("M"):
            return float(s[:-1]) * 1e6
        return float(s)
    except Exception:
        return 0.0

@st.cache_data(ttl=86400, show_spinner=False)
def scarica_paniere_universale(macro_mercato, borsa_indice, cap_scelta):
    headers_nq = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://nasdaq.com",
        "Referer": "https://nasdaq.com"
    }
    try:
        if "USA" in macro_mercato:
            exch_param = "&exchange=NASDAQ" if "NASDAQ" in borsa_indice and "100" not in borsa_indice else ("&exchange=NYSE" if "NYSE" in borsa_indice else "")
            url_us = f"https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25&offset=0&download=true"
            res = requests.get(url_us, headers=headers_nq, timeout=15)
            if res.status_code == 200:
                rows_all = res.json().get("data", {}).get("rows", [])
                cand = []
                for r in rows_all:
                    sym = str(r.get("symbol", "")).strip()
                    if not sym or "^" in sym or "/" in sym or "." in sym or len(sym) > 5:
                        continue
                    mc = _parse_market_cap(r.get("marketCap", "0"))
                    if mc > 0:
                        cand.append((sym, mc))
                cand.sort(key=lambda x: x[1], reverse=True)
                if borsa_indice == "S&P 500":
                    top = cand[:500]
                    sel = [s for s, mc in top if mc >= 10_000_000_000] if "Large Cap" in cap_scelta else [s for s, _ in top]
                elif borsa_indice == "NASDAQ 100":
                    sel = [s for s, _ in cand[:100]]
                else:
                    if "Large Cap" in cap_scelta:
                        sel = [s for s, mc in cand if mc >= 10_000_000_000]
                    elif "Mid Cap" in cap_scelta:
                        sel = [s for s, mc in cand if 2_000_000_000 <= mc < 10_000_000_000]
                    else:
                        sel = [s for s, mc in cand if 300_000_000 <= mc < 2_000_000_000]
                if len(sel) > 15:
                    return ",".join(list(dict.fromkeys(sel))), f"🌐 Live {borsa_indice} ({len(sel)} titoli)"

        elif "Italia" in macro_mercato:
            q_it = yf.EquityQuery("and", [yf.EquityQuery("eq", ["region", "it"]), yf.EquityQuery("eq", ["exchange", "MIL"])])
            res_it = yf.screen(q_it, size=250, sortField="intradaymarketcap", sortAsc=False)
            titoli_mi = [(str(q.get("symbol", "")).strip(), float(q.get("marketCap", 0) or 0)) for q in res_it.get("quotes", []) if str(q.get("symbol", "")).endswith(".MI")]
            if borsa_indice == "FTSE MIB":
                sel = [s for s, _ in titoli_mi[:40]]
            elif "Mid" in borsa_indice:
                sel = [s for s, _ in titoli_mi[40:100]]
            elif "Small" in borsa_indice:
                sel = [s for s, mc in titoli_mi[100:] if mc >= 30_000_000]
            else:
                sel = [s for s, _ in titoli_mi]
            return ",".join(list(dict.fromkeys(sel))), f"🌐 Live Italia ({len(sel)} titoli .MI)"

        elif "Europa" in macro_mercato:
            return FALLBACK_EU, f"📋 Listino Europa Top ({len(FALLBACK_EU.split(','))} titoli)"

        elif "Crypto" in macro_mercato:
            stable = {"USDT", "USDC", "DAI", "FDUSD", "TUSD", "USDE", "BUSD", "WBTC", "STETH"}
            res_cp = requests.get("https://api.coinpaprika.com/v1/tickers", timeout=15)
            if res_cp.status_code == 200:
                dati_cp = sorted(res_cp.json(), key=lambda x: int(x.get("rank") or 999999))
                coins = [f"{str(c.get('symbol','')).upper()}-USD" for c in dati_cp if str(c.get("symbol","")).upper() not in stable and str(c.get("symbol","")).isalnum()]
                coins = list(dict.fromkeys(coins))
                lista_c = coins[:30] if "TOTAL 1 & 2" in borsa_indice else coins[30:200]
                return ",".join(lista_c), f"🌐 Live CoinPaprika ({len(lista_c)} crypto)"

        elif "Futures" in macro_mercato:
            mappa_fut = {
                "Indici Azionari USA (ES, NQ, YM, RTY)": "ES=F,NQ=F,YM=F,RTY=F,^GSPC,^NDX,^DJI,^RUT",
                "Indici Azionari Europa (DAX, STOXX, FTSE MIB)": "^GDAXI,^STOXX50E,FTSEMIB.MI,^FCHI",
                "Metalli & Energia (Oro, Argento, Petrolio, Gas)": "GC=F,SI=F,HG=F,CL=F,BZ=F,NG=F",
                "Obbligazioni & Valute (T-Note, Bund, EUR/USD)": "ZB=F,ZN=F,EURUSD=X,JPY=X,GBPUSD=X,DX-Y.NYB",
            }
            lista_f = mappa_fut.get(borsa_indice, ",".join(dict.fromkeys(",".join(mappa_fut.values()).split(","))))
            return lista_f, f"🌐 Listino Futures & Indici ({len(lista_f.split(','))} strumenti)"

        elif "Settori" in macro_mercato:
            mappa_s = {
                "USA — Tutti gli 11 Settori SPDR (XLK, XLF, XLC...)": "XLK,XLF,XLC,XLV,XLY,XLP,XLE,XLI,XLB,XLU,XLRE",
                "USA — Settori Ciclici & Growth (XLK, XLY, XLC, XLF, XLI)": "XLK,XLY,XLC,XLF,XLI",
                "USA — Settori Difensivi & Real Asset (XLV, XLP, XLU, XLB, XLRE, XLE)": "XLV,XLP,XLU,XLB,XLRE,XLE",
                "Europa — Settori STOXX 600 (.DE — Banche, Tech, Auto, Difesa...)": "EXV1.DE,EXV3.DE,EXV4.DE,EXV5.DE,EXH1.DE,EXH4.DE",
                "Macro & Tematici USA (Semiconduttori, Biotech, Bond, Oro, Difesa)": "SMH,SOXX,XBI,ITA,TLT,HYG,GLD,SLV,URA",
            }
            lista_s = mappa_s.get(borsa_indice, "XLK,XLF,XLC,XLV,XLY,XLP,XLE,XLI,XLB,XLU,XLRE")
            return lista_s, f"🌐 Listino ETF Settoriali ({len(lista_s.split(','))} ETF)"
    except Exception:
        pass

    if "Italia" in macro_mercato:
        return FALLBACK_ITA, "📋 Listino Italia Fallback"
    if "Europa" in macro_mercato:
        return FALLBACK_EU, "📋 Listino Europa Fallback"
    if "Crypto" in macro_mercato:
        return FALLBACK_CRYPTO, "📋 Listino Crypto Fallback"
    return FALLBACK_USA, "📋 Listino USA Fallback"

@st.cache_data(ttl=86400, show_spinner=False)
def ottieni_descrizione_ticker(simbolo):
    if simbolo in NOMI_STRUMENTI_NOTI:
        return NOMI_STRUMENTI_NOTI[simbolo]
    try:
        info = yf.Ticker(simbolo).fast_info
        nome = getattr(info, "shortName", None) or getattr(info, "longName", None)
        if not nome:
            info_d = yf.Ticker(simbolo).info
            nome = info_d.get("shortName") or info_d.get("longName")
        if nome:
            return str(nome).strip()
    except Exception:
        pass
    return simbolo.replace("-USD", " (Crypto)").replace(".MI", " (Milano)")
  
def calc_vp(df, div=200):
    if df is None or df.empty:
        return None, None, None, [], []
    p_min, p_max = float(df["Low"].min()), float(df["High"].max())
    if p_max - p_min <= 0:
        return p_min, p_min, p_min, [], []
    bins = np.linspace(p_min, p_max, div + 1)
    vols = np.zeros(div)
    highs, lows, volumes = df["High"].values, df["Low"].values, df["Volume"].values
    for h, l, v in zip(highs, lows, volumes):
        if v <= 0 or h == l:
            continue
        mask = (bins[1:] >= l) & (bins[:-1] <= h)
        vols[mask] += v / max(1, np.sum(mask))
    prices = [float((bins[i] + bins[i + 1]) / 2) for i in range(div)]
    vols_list = vols.tolist()
    poc_idx = vols_list.index(max(vols_list))
    poc = prices[poc_idx]
    v_total, v_target = sum(vols_list), sum(vols_list) * 0.70
    v_current, idx_b, idx_a = vols_list[poc_idx], poc_idx, poc_idx
    while v_current < v_target:
        v_s = vols_list[idx_b - 1] if idx_b > 0 else 0
        v_p = vols_list[idx_a + 1] if idx_a < div - 1 else 0
        if v_s == 0 and v_p == 0:
            break
        if v_s >= v_p:
            idx_b -= 1
            v_current += v_s
        else:
            idx_a += 1
            v_current += v_p
    return poc, prices[min(div - 1, idx_a)], prices[max(0, idx_b)], prices, vols_list

def applica_crosshair_tv(fig, height=None, hovermode="x", sync_all_x=True):
    layout_upd = dict(hovermode=hovermode, spikedistance=-1, hoverdistance=-1)
    if height is not None:
        layout_upd["height"] = height
    fig.update_layout(**layout_upd)
    x_upd = dict(showspikes=True, spikemode="across", spikesnap="cursor", spikedash="dash", spikecolor="rgba(148, 163, 184, 0.85)", spikethickness=1)
    if sync_all_x:
        x_upd["matches"] = "x"
    fig.update_xaxes(**x_upd)
    fig.update_yaxes(showspikes=True, spikemode="across+toaxis", spikesnap="cursor", spikedash="dash", spikecolor="rgba(148, 163, 184, 0.85)", spikethickness=1)
    return fig

def genera_report_pdf(titolo_doc, sottotitolo_doc, sezioni_testo, tabelle_dict=None):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=40, bottomMargin=36)
    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("QTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=6)
    st_sub = ParagraphStyle("QSub", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#475569"), spaceAfter=16)
    st_h2 = ParagraphStyle("QH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1d4ed8"), spaceBefore=12, spaceAfter=6)
    st_body = ParagraphStyle("QBody", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#1e293b"), spaceAfter=8)

    story = [
        Paragraph(titolo_doc, st_title),
        Paragraph(f"{sottotitolo_doc} | Generato il {pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')}", st_sub),
    ]

    for titolo_sez, corpo_sez in sezioni_testo:
        story.append(Paragraph(titolo_sez, st_h2))
        for riga in str(corpo_sez).split("\n"):
            if riga.strip():
                story.append(Paragraph(riga.strip(), st_body))

    if tabelle_dict:
        for nome_tab, df_tab in tabelle_dict.items():
            if df_tab is not None and not df_tab.empty:
                story.append(Spacer(1, 10))
                story.append(Paragraph(nome_tab, st_h2))
                dati_t = [list(df_tab.columns)] + df_tab.astype(str).values.tolist()
                t_obj = Table(dati_t, repeatRows=1)
                t_obj.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]))
                story.append(t_obj)

    doc.build(story)
    return buf.getvalue()
