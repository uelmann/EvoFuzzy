"""
CLAUDE CODE — previsione a 7 giorni con ribilancio GIORNALIERO, feature GREZZE,
attention cross-sectional. Fan-out su Modal: un container per (braccio, fold).

Il carico e' imbarazzantemente parallelo — 16 fold x 2 bracci = 32 addestramenti del tutto
indipendenti, perche' ogni fold riparte da zero sulla sua finestra. In sequenza sul Mac sono
~4 ore; in parallelo il tempo totale e' quello del fold PIU' LENTO, ~15 minuti.

CPU, niente GPU: 4.561 parametri su 43 token con batch 32 sono matrici troppo piccole perche'
una GPU vinca — il tempo se ne va nel lanciare i kernel, non nell'eseguirli. Regola CPU-only
del progetto rispettata senza costo.

EPOCHS 40 (non 70): la curva di holdout misurata a 160 epoche si assesta entro l'epoca 16 e
poi oscilla di +/-0.003, quanto l'intero miglioramento. Media SWA sulle epoche 25-40.

DUE BRACCI
  p10       BCE su "sei nel top 10% dei rendimenti a 7 giorni"
  relrisk   -(eccesso medio del paniere) / (drawdown medio del suo percorso a 7 giorni)

Entrambe le loss sono PER-ASSET o a livello di paniere ma senza confronto trasversale negli
input: niente z-score, niente membership gaussiane, solo log monotono per-asset. Quindi
l'attention e' l'unico punto in cui un asset vede gli altri.

LIBRO A FALDE SOVRAPPOSTE: H=7 con ribilancio giornaliero significa 7 selezioni attive insieme,
si rinnova 1/7 al giorno (turnover ~0.11). NON si compongono rendimenti a 7 giorni ogni giorno
— quello era il bug axial2 (MWG usciva 11.241.284x invece di 326x). Verificato: MWG = 0.875
netSh, 44.5% CAGR, 17.3x sotto questo protocollo.
"""
from __future__ import annotations
import json
from pathlib import Path
import modal

APP_NAME, VOL_Q = "claude-feat", "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.4.3", "pandas==3.0.1", "pyarrow", "scipy==1.18.0",
                       "matplotlib", "torch==2.12.1")   # allineato al locale: con torch 2.4.1 i punteggi uscivano tutti nan
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4"}))
app = modal.App(APP_NAME, image=image)

PANEL, OUT_DIR = "/data/quant/btcb/full/panel.parquet", "/data/quant/claude_code/dd7"
LAG_S, LAG_L, STD_WIN = 14, 28, 63
MCAP_TOP, MCAP_TRAIN, WINDOW, NAN_FRAC, NAN_RECENT, PEG = 50, 150, 200, 0.10, 4, 0.002
STABLES = ["USDT","USDC","USDE","USDS","DAI","BUSD","TUSD","FDUSD","USDD","PYUSD","USDP",
           "GUSD","LUSD","FRAX","SUSD","USDX","EURT","EURS","STETH","WBTC","WETH","WEETH",
           "WSTETH","CBBTC","RETH","SOLVBTC","BSC-USD","USDT0","USD1","RLUSD","BUIDL",
           "USDF","USDG","XAUT","PAXG"]
TOP_K, COST_BPS = 5, 10.0
D_MODEL, N_BLOCKS, D_FF, DROPOUT = 16, 2, 32, 0.20
EPOCHS, LR, WD, CLIP, BATCH, PATIENCE = 40, 1e-3, 1e-4, 1.0, 32, 18
SWA_LAST = 15
SEEDS, N_BAG, SWA_AFTER = (42, 43, 44, 45, 46), 1, 8
SOFT_TAU, RANK_AUX = 0.35, 0.2
DD_FLOOR = 0.01      # pavimento sul drawdown medio
PEN_W = 0.05                      # weight of the one-sided (eff_k/k - 1)^2 barrier
ARMS = ("A_glu", "A_isab")        # i fold MANCANTI: 2019-2020 e' gia' sul disco
GPU_ARMS = ("A_glu", "A_isab")
FOLD_FROM = 3                     # i fold 0,1,2 (2019-05..2020-10) NON si ripagano
WARMUP, EP_BILEV, GLR = 100, 900, 1e-2   # riscaldamento | epoche | lr dei gate
STG_SIG, STG_LAM, STG_LR = 0.5, 0.05, 0.1    # Yamada ICML2020: sigma fisso, lr PROPRIO
RULE_G, RULE_EVERY = 0.05, 20                # DeepSeek: aggiornamento a REGOLA, no gradiente
M_IND, GLU_B = 4, 8               # punti inducenti | strozzatura della testa RankGLU
N_DECOY   = 5      # CANALI FINTI di puro rumore: il gate DEVE azzerarli
L0_LAMBDA = 0.02   # costo per feature tenuta viva. PER FEATURE, non sulla frazione:
                   # e' cio' che rende il meccanismo identico con 3 o con 100 input
L0_BETA, L0_GAMMA, L0_ZETA, L0_SHIFT = 2.0/3.0, -0.1, 1.1, 1.5986
TEST_WIN = None                   # nessun filtro: si riporta su TUTTO il campione
#   A_base    loss attuale: media_date(eccesso) / media_date(maxdd del paniere su H giorni)
#             MIOPE: ogni data e' un esempio a se', non vede mai una SEQUENZA
#   A_curve   loss sulla CURVA: rendimento del blocco / indice di Ulcer del blocco
#             blocchi contigui di T giorni con partenza casuale.
#             Ulcer = sqrt(media(dd^2)) invece di maxdd: il massimo passa gradiente solo a
#             DUE punti (picco e valle), l Ulcer a tutti.
#   A_curve usa la loss del notebook del PI, su TUTTO il periodo di training:
#       loss = corr(equity, retta) · (1 - min(2·maxdd, 0.9)) · (1 - frazione sott acqua)
#   Batch PIENO: un passo di gradiente per epoca, quindi 150 epoche invece di 40.
#   Tutti R_antisym, SOLO fold 0-4 (2018-11 -> 2021-05).
#   A_base      controllo                                              1.073 par
#   A_gate      gate APPRESO sull'uscita dell'attention (stile Qwen3)     +16
#               il contributo ottimo ~0.6 lo sceglie il modello, non io
#   A_mulhead   testa moltiplicativa: score = log(PRODOTTO delle 16 appartenenze)  +32
#   A_nmu       NAU+NMU (ICLR 2020): il modello SCEGLIE cosa moltiplicare
#               e cosa sommare.  prod_i (W_i*m_i + 1 - W_i),  W in [0,1]   +65
#   Tutti = R_antisym (attention antisimmetrica + logit moltiplicativo), SOLO fold 0-4
#   cioe' 2018-11 -> 2021-05, il periodo in cui il modello perdeva contro MWG.
#   A_base    dropout 0.20, wd 1e-4, training completo      il controllo
#   A_drop    dropout 0.40                                  regolarizzazione per rumore
#   A_wd      weight decay 1e-2  (100x)                      regolarizzazione per ampiezza
#   A_recent  training limitato alle ultime 1000 date        meno dati ma piu' pertinenti
#   Tutti su input GREZZI, attention a valori relativi, senza FFN.
#   R_relonly   controllo, 1.651 par
#   R_antisym   V senza bias -> antisimmetria ESATTA V(xi-xj) = -V(xj-xi)
#               + logit MOLTIPLICATIVO (MWG e un prodotto, non una somma). MENO parametri.
#   R_boost     due stadi: il 2 impara solo il RESIDUO del 1.  s = s1 + gamma*s2, gamma parte a 0
#   R_seq       selezione SEQUENZIALE: il 2 nome e scelto CONDIZIONATO al 1, ecc.
#   Tutti su input GREZZI, senza FFN salvo dove indicato.
#   R_relonly    controllo: out_i = sum_j a_ij * V(x_i - x_j), 1 confronto,  d=16
#   R_multihead  4 teste = 4 criteri di confronto simultanei,               d=32
#   R_softrank   rango soffice esplicito  sum_j sigmoid((x_i-x_j)/tau)
#                con tau APPRESA per testa: sceglie la scala del confronto
#   R_glu        reldiff + GLU moltiplicativo al posto dell FFN
#                MWG e un PRODOTTO: le somme+GELU lo rappresentano male
#   INPUT GREZZI: 19 feature con solo sign(x)*log(1+|x|), monotona e PER-ASSET.
#   Nessuno z-score, nessuna Phi: il confronto trasversale deve costruirselo il modello.
#   R_mlp        niente attention                     il pavimento
#   R_attnonly   attention STANDARD, senza FFN        (con z faceva 0.962)
#   R_relonly    attention a DIFFERENZE, senza FFN    (con z faceva 0.913)
#   A_mlp       SOLO FFN per-asset, nessun cross-asset          il pavimento (0.896)
#   A_reldiff   attention relativa + FFN                        il migliore finora (0.918)
#   A_relonly   attention relativa, SENZA FFN                   il cross-asset regge da solo?
#   A_attnonly  attention STANDARD senza FFN                    controllo: quella che degenera
#   TEST A — 19 feature cross-sectional calcolate a mano, nessun encoder temporale
#     A_mlp      niente attention          (il vincitore attuale a 3 feature: 0.791)
#     A_reldiff  attention a valori relativi, quella che NON puo' degenerare
#     A_attn     attention standard
#   TEST B — architettura proposta, esattamente come da specifica
#     B_gru      L=20 giorni x 8 feature grezze -> GRU(64) -> 2 CrossAssetBlock(64, 4 teste)
#                -> Head 64-32-1.  ~94k parametri: la sequenza la comprime la rete
L_SEQ, F_SEQ = 20, 8

#   big       2 blocchi, d16/ff32, dropout .20   la configurazione attuale, ~4.561 param
#   small     1 blocco,  d8 /ff16, dropout .35   ~700 param
#   tiny      1 blocco,  d4 /ff8,  dropout .45   ~200 param
#   mlp       nessuna attention, solo FFN        CONTROLLO: l'attention contribuisce qualcosa?
#   attnonly  attention SENZA FFN                CONTROLLO: tolta la via di fuga, si sveglia?
#   linear    una sola Linear sui canali         PAVIMENTO: quanto basta di modello?

SEEDSETS = ((42,43,44,45,46), (47,48,49,50,51), (52,53,54,55,56))
DBG = False   # meccanismo rimosso: job[2] e' l'indice del seme, non un flag
SUBSET = 50        # taglia dell insieme campionato: uguale a quella di inferenza
# (tag, label horizon in DAYS, rebalance step in DAYS, burn/retrain/embargo/hold in STEPS)
CFG = (("H=1 pred, reb GIORNALIERO", 1, 1, 1456, 182, 5, 260),)
N_FOLDS = 16      # tutti: il campione intero, unendo i pezzi gia' pagati
_OLD_NFOLDS = 16  # (D - BURN) / RETRAIN, verificato: 4292 date, burn 1456, retrain 182


def _core(SEL_ARM=None, SEL_FOLD=None, PRELOAD=None, SEED_IX=0) -> dict:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np, pandas as pd, torch, time as _t
    import torch.nn as nn, torch.nn.functional as F
    from scipy.stats import norm as nmr
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8)
    print(f"[HB] dispositivo: {DEV}", flush=True)
    try: torch.backends.mha.set_fastpath_enabled(False)   # in eval + molto padding da nan
    except Exception: pass
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)
    import pickle as _pk

    panel = pd.read_parquet(PANEL)
    pk = lambda *n: next(c for c in n if c in panel.columns)
    ci, cd, cc, cm, cs = pk("id"), pk("date"), pk("close"), pk("mcap","marketCap"), pk("symbol")
    panel[cd] = pd.to_datetime(panel[cd], utc=True).dt.normalize()
    panel[ci] = panel[ci].astype("int64")
    smap = panel.groupby(ci)[cs].last().astype(str)
    close = panel.pivot_table(index=cd, columns=ci, values=cc, aggfunc="last").sort_index()
    mcap = panel.pivot_table(index=cd, columns=ci, values=cm, aggfunc="last").reindex(
        index=close.index, columns=close.columns)
    ids = np.asarray(close.columns); symbols = smap.reindex(ids).fillna("?").astype(str).to_numpy()
    T, N = close.shape; px, mk = close.to_numpy(np.float64), mcap.to_numpy(np.float64)
    hi_ = panel.pivot_table(index=cd, columns=ci, values="high", aggfunc="last").reindex(
              index=close.index, columns=close.columns)
    lo_ = panel.pivot_table(index=cd, columns=ci, values="low", aggfunc="last").reindex(
              index=close.index, columns=close.columns)
    vol_ = panel.pivot_table(index=cd, columns=ci, values="volume", aggfunc="last").reindex(
              index=close.index, columns=close.columns)
    r1 = close.pct_change(1)
    rng = ((hi_ - lo_) / close.replace(0, np.nan)).clip(0, 5)
    pos = ((close - lo_) / (hi_ - lo_).replace(0, np.nan)).clip(0, 1)
    dv_ = (vol_ * close)
    lvr = np.log((vol_ / vol_.rolling(30).mean().replace(0, np.nan)).clip(1e-3, 1e3))

    # ---- SOLO LE TRE FEATURE DEL PI: nessun'altra, come da vincolo ----
    FEAT = [
        close.pct_change(LAG_S).to_numpy(np.float64),                     # ret14
        close.pct_change(LAG_L).to_numpy(np.float64),                     # ret28
        r1.rolling(STD_WIN).std().to_numpy(np.float64),                   # std63
    ]
    NF = len(FEAT)

    # ---- TEST B: 8 serie GIORNALIERE grezze, la sequenza la comprime il GRU ----
    SEQF = [r1.to_numpy(np.float64), r1.abs().to_numpy(np.float64),
            rng.to_numpy(np.float64), pos.to_numpy(np.float64),
            lvr.to_numpy(np.float64), np.sign(r1.to_numpy(np.float64)),
            (r1.rolling(5).std()).to_numpy(np.float64),
            np.log(np.clip(mcap.to_numpy(np.float64), 1.0, None))]
    assert len(SEQF) == F_SEQ
    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64); n10 = isna.rolling(10).sum().to_numpy(np.float64)
    POOL = MCAP_TOP          # training e inferenza sullo STESSO universo: top 50
    USE_MCAP = False
    ARM_ = SEL_ARM or "A_mlp"
    IS_GRU = ARM_.startswith("B_")
    USE_Z = False        # GREZZI, come richiesto
    NF_   = 3            # SOLO ret14, ret28, std63
    NDEC = 0 if IS_GRU else (N_DECOY if ARM_ in ("A_univ", "A_nogate", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev") else 0)
    NIN = F_SEQ if IS_GRU else ((2 * NF_ if USE_Z else NF_) + NDEC)    # B: 8 serie giornaliere | A: z + Phi per 19 feature
    NB, DM, DFF, DRP = (2, 64, 128, 0.10) if IS_GRU else (2, 16, 32, 0.20)
    HAS_ATT = True
    HAS_FFN = (ARM_ in ("A_calc", "A_univ", "A_nogate", "A_oddv", "A_disp", "A_ls", "A_isab", "A_glu", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev"))   # rimette il CALCOLO
    MODE = "reldiff"                            # tutti a valori relativi
    NH, SOFTRANK, USE_GLU = 1, False, False
    ANTISYM, BOOST, SEQSEL = True, False, False      # tutti antisimmetrici
    NB, DM, DFF = 2, 16, 32
    DRP, WD_ARM, TR_MAX = 0.20, WD, None
    GATE = MULHEAD = NMU = False
    CURVE  = (ARM_ in ("A_curve", "A_temp", "A_calc", "A_univ", "A_nogate", "A_oddv", "A_disp", "A_ls", "A_isab", "A_glu", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev"))
    ODDV   = (ARM_ in ("A_univ", "A_nogate", "A_oddv", "A_disp", "A_ls", "A_isab", "A_glu", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev"))   # V(d)=W1 d + W2 tanh(a d): DISPARI,
                                  # l'antisimmetria resta esatta, ma sblocca rango e
                                  # dispersione trasversali (medie di funzioni della COPPIA)
    GATES  = (ARM_ == "A_univ")   # il vecchio hard-concrete, resta solo per storia
    # --- QUATTRO VIE alla selezione dinamica degli input, tutte sopra A_glu ---
    STG   = (ARM_ == "A_stg")     # gaussiana: gradiente ESATTO, bassa varianza, lr proprio
    SMAX  = (ARM_ in ("A_smax", "A_bilev"))   # sparsemax per DATA (TabNet): zeri esatti
    # BILEVEL (DARTS, ICLR2019): i pesi si aggiornano sul TRAINING, i gate sull HOLDOUT.
    # E' la correzione dell errore di fondo: la selezione NON si puo' fare sull obiettivo
    # che stai adattando -- azzerare il rumore PEGGIORA la loss di training e MIGLIORA
    # il fuori campione. Serve un segnale fuori campione, e i 260 giorni di holdout
    # li calcoliamo gia' a ogni epoca e li buttiamo via.
    BILEV = (ARM_ == "A_bilev")
    RULE  = (ARM_ == "A_rule")    # regola, non gradiente (DeepSeek): aggira il budget passi
    #  A_dense: nessun gate. E' il CONTROLLO: se vince lui, il meccanismo non serve.
    # RAMO PARI: media_j |x_i - x_j| = quanto sono lontano dal gruppo, in unita' della
    # distanza tipica di OGGI (la temperatura adattiva normalizza gia' mean|d| a 1).
    # Con il ramo lineare (x_i - mu) l'FFN puo' ricavarsi da solo uno z-score, senza
    # che nessuno glielo dia. |d| invece di d^2: robusto alle code grasse.
    EVENV  = (ARM_ == "A_disp")          # A_ls NON ce l'ha: e' il controllo
    # LAYERSCALE: un peso per canale sull'uscita dell'attention. Finora la somma
    # h = input + attention era SECCA, e il ramo input ha scala fissata dal LayerNorm:
    # il modello non poteva dire "qui l'attention non serve". Parte da 1 = A_oddv.
    LSCALE = (ARM_ in ("A_disp", "A_ls"))
    # ISAB (Set Transformer, Lee 2019): M punti INDUCENTI appresi al posto di tutte le
    # coppie. I punti leggono la sezione trasversale, poi gli asset leggono i punti.
    # O(N^2) -> O(N*M): il collo di bottiglia E' la regolarizzazione, il modello impara
    # PROTOTIPI del giorno invece di memorizzare coppie. V(a_i - p_k) resta dispari.
    ISAB  = (ARM_ == "A_isab")
    # RankGLU (2026): testa con percorso lineare diretto SEMPRE presente + ramo
    # moltiplicativo LIMITATO dalla sigmoide. gamma parte da 0 -> si parte da A_oddv.
    RGLU  = (ARM_ in ("A_glu", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev"))   # tutti e 4 partono da A_glu
    # PESI DI CANALE DIPENDENTI DALLA QUERY: w_k -> w_k(a_i). Rompe la cecita' al primo
    # ordine (con w_k globale la parte in a_i si cancella nel softmax sui j). Il percorso
    # del valore V(a_i - a_j) resta intatto, quindi l'antisimmetria e' ancora esatta.
    QDEP   = (ARM_ in ("A_calc", "A_univ", "A_nogate", "A_oddv", "A_disp", "A_ls", "A_isab", "A_glu", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev"))
    # TEMPERATURA ADATTIVA: le differenze fra asset si dividono per la dispersione
    # DI QUELLA DATA, calcolata dal modello sui soli asset validi. Rende il confronto
    # invariante di scala senza z-score sugli input, senza Phi, senza ipotesi sulla
    # distribuzione: vale per qualunque dato, non solo per questi.
    ADATT  = (ARM_ in ("A_temp", "A_calc", "A_univ", "A_nogate", "A_oddv", "A_disp", "A_ls", "A_isab", "A_glu", "A_dense", "A_stg", "A_smax", "A_rule", "A_bilev"))
    MWGNET = (ARM_ == "A_mwgnet")
    srt = np.sort(mk, 1); cnt = (~np.isnan(mk)).sum(1)
    def _thr(k):
        th = np.full(T, np.nan); ok = cnt >= k
        th[ok] = srt[np.arange(T)[ok], cnt[ok]-k]; return th
    thr, thr_pool = _thr(MCAP_TOP), _thr(POOL)
    QUAL = ((nw < WINDOW*NAN_FRAC) & (n10 < NAN_RECENT)
            & ~np.isin(symbols, STABLES)[None,:] & ~(FEAT[2] < PEG))
    for f in FEAT: QUAL &= ~np.isnan(f)
    thr_max = _thr(MCAP_TOP)   # array ancorati al TOP 50: MWG torna al bersaglio corretto
    tr_ok   = QUAL & (mk > thr_max[:,None])      # array e griglia: SEMPRE il pool massimo,
                                                 # cosi' NMAX e gli indici coincidono fra i bracci
    train_ok = QUAL & (mk > thr_pool[:,None])    # da dove si CAMPIONA (top 50 in A, top 150 in B/C)
    inf_ok   = QUAL & (mk > thr[:,None])         # INFERENZA e LIBRO: sempre e solo top 50
    NEG = -1e9

    class FFN(nn.Module):
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.f = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            s.do = nn.Dropout(DROPOUT)
        def forward(s, h): return h + s.do(s.f(s.ln(h)))

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.l1, s.l2 = nn.LayerNorm(DM), nn.LayerNorm(DM)
            s.at = nn.MultiheadAttention(DM, 4 if IS_GRU else 2, dropout=DRP, batch_first=True) if HAS_ATT else None
            s.ff = (nn.Sequential(nn.Linear(DM, DFF), nn.GELU(),
                                  nn.Dropout(DRP), nn.Linear(DFF, DM)) if HAS_FFN else None)
            s.do = nn.Dropout(DRP)
            s.gate = nn.Parameter(torch.zeros(DM)) if GATE else None
            s.ls   = nn.Parameter(torch.ones(DM)) if LSCALE else None   # LayerScale, da 1
            if MODE in ('reldiff','relbias'):
                if ANTISYM:
                    # logit MOLTIPLICATIVO: prodotto dei confronti per canale, non somma.
                    # tanh(w*d) e' dispari, quindi il prodotto conserva la struttura di segno.
                    s.rw = nn.Parameter(torch.ones(DM))
                    s.rq = nn.Linear(DM, DM) if QDEP else None
                    if s.rq is not None:
                        # peso zero, bias uno -> all'inizio w_k(a_i) == 1 per ogni i:
                        # si parte ESATTAMENTE dal modello attuale, poi impara a divergere
                        nn.init.zeros_(s.rq.weight); nn.init.ones_(s.rq.bias)
                    s.rb = None
                    s.rv = nn.Linear(DM, DM, bias=False)   # senza bias -> V(-d) = -V(d) ESATTO
                    s.rv2 = nn.Linear(DM, DM, bias=False) if ODDV else None
                    s.ra  = nn.Parameter(torch.ones(DM)) if ODDV else None
                    s.rv3 = nn.Linear(DM, DM, bias=False) if EVENV else None
                    s.P   = nn.Parameter(torch.randn(M_IND, DM) * 0.5) if ISAB else None
                    if s.rv2 is not None:
                        nn.init.zeros_(s.rv2.weight)   # parte ESATTAMENTE da A_calc
                    if s.rv3 is not None:
                        nn.init.zeros_(s.rv3.weight)   # parte ESATTAMENTE da A_oddv
                else:
                    s.rb = nn.Sequential(nn.Linear(DM, DM), nn.GELU(), nn.Linear(DM, NH))
                    s.rv = nn.Linear(DM, DM); s.rq = None; s.rv2 = s.rv3 = None; s.ra = None; s.P = None
                s.at = None
                # tau per testa, appresa in log: sceglie la SCALA del confronto
                s.ltau = nn.Parameter(torch.zeros(NH)) if SOFTRANK else None
                s.rproj = nn.Linear(NH, DM) if SOFTRANK else None
            if USE_GLU:                       # GLU: (Wx) * sigmoid(Vx), moltiplicativo
                s.gw = nn.Linear(DM, DM); s.gv = nn.Linear(DM, DM)
        def _val(s, d):
            """Valore trasportato. tanh e' DISPARI, quindi V(-d) = -V(d) resta esatto,
               ma la media sui j smette di essere una demediazione: diventa rango morbido
               (con tanh) invece che solo scarto dalla media (con la parte lineare)."""
            v = s.rv(d)
            if s.rv2 is not None: v = v + s.rv2(torch.tanh(d * s.ra))   # DISPARI -> rango
            if s.rv3 is not None: v = v + s.rv3(d.abs())                # PARI    -> dispersione
            return v

        def _wk(s, a):
            """Peso per canale: globale, oppure UNO PER QUERY se QDEP."""
            return s.rw if s.rq is None else s.rq(a).unsqueeze(2)      # (B,N,1,D)

        def _scale(s, d, msk):
            """Temperatura adattiva: divide per la dispersione DI QUELLA DATA."""
            if not ADATT: return d
            if msk is None:
                sc = d.abs().mean((1, 2), keepdim=True)
            else:
                m_ = msk.expand(*d.shape[:3], 1)
                sc = (d.abs() * m_).sum((1, 2), keepdim=True) \
                     / m_.sum((1, 2), keepdim=True).clamp_min(1.0)
            return d / sc.clamp_min(1e-6)

        def _diff(s, a, pad):
            """x_i - x_j su tutte le coppie."""
            vm = (~pad).float()
            pm = (vm.unsqueeze(2) * vm.unsqueeze(1)).unsqueeze(-1)          # (B,N,N,1)
            return s._scale(a.unsqueeze(2) - a.unsqueeze(1), pm)

        def _attend(s, a, pad):
            """L'UNICO posto dove si calcola l'attention: forward e diagnostiche la usano
               entrambe, cosi' non possono piu' divergere. Ritorna (uscita, pesi)."""
            if s.P is not None:                                   # ---- ISAB ----
                B_ = a.shape[0]
                P_ = s.P.unsqueeze(0).expand(B_, -1, -1)           # (B,M,D)
                mj = (~pad).float().unsqueeze(1).unsqueeze(-1)     # (B,1,N,1)
                d1 = s._scale(P_.unsqueeze(2) - a.unsqueeze(1), mj)          # (B,M,N,D)
                l1 = torch.tanh(d1 * s._wk(P_)).add(1.0).clamp_min(1e-6).log().sum(-1, keepdim=True)
                l1 = l1.masked_fill(pad.unsqueeze(1).unsqueeze(-1), -1e9)
                w1 = torch.softmax(l1, 2)                          # sugli ASSET
                Pb = P_ + torch.einsum("bkjc,bkjd->bkd", w1, s._val(d1))     # punti del giorno
                d2 = s._scale(a.unsqueeze(2) - Pb.unsqueeze(1), None)        # (B,N,M,D)
                l2 = torch.tanh(d2 * s._wk(a)).add(1.0).clamp_min(1e-6).log().sum(-1, keepdim=True)
                w2 = torch.softmax(l2, 2)                          # sui PUNTI
                out = torch.einsum("bikc,bikd->bid", w2, s._val(d2))
                w_  = w2.squeeze(-1)
            else:                                                  # ---- tutte le coppie ----
                d  = s._diff(a, pad)
                lg = torch.tanh(d * s._wk(a)).add(1.0).clamp_min(1e-6).log().sum(-1, keepdim=True)
                lg = lg.masked_fill(pad.unsqueeze(1).unsqueeze(-1), -1e9)
                wf = torch.softmax(lg, 2)
                vh = s._val(d).reshape(*d.shape[:3], NH, DM // NH)
                out = torch.einsum("bijh,bijhd->bihd", wf, vh).reshape(*a.shape)
                w_  = wf.squeeze(-1)
            if s.ls is not None: out = out * s.ls
            if s.gate is not None: out = out * torch.sigmoid(s.gate)
            return out, w_

        @torch.no_grad()
        def attn_contrib(s, h, pad):
            """Quanto il ramo attention DIFFERENZIA gli asset fra loro, rispetto al flusso
               residuo. Zero = non tocca l'ordinamento, qualunque sia l'entropia. E' la
               metrica corretta anche per le varianti relative, dove pesi uniformi NON
               implicano uscita costante."""
            _dv = next(s.parameters()).device
            h = h.to(_dv); pad = pad.to(_dv)
            a = s.l1(h)
            if MODE in ("reldiff", "relbias"):
                out, _ = s._attend(a, pad)
            elif s.at is not None:
                out = s.at(a, a, a, key_padding_mask=pad, need_weights=False)[0]
            else:
                return None
            v = (~pad).float().unsqueeze(-1)
            n = v.sum(1, keepdim=True).clamp_min(2.0)
            sd = lambda t: (((t - (t*v).sum(1, keepdim=True)/n) * v) ** 2).sum(1).div(n.squeeze(1)).sqrt().mean()
            return float(sd(out) / sd(h).clamp_min(1e-9))

        @torch.no_grad()
        def attn_w(s, h, pad):
            """Pesi di attention per QUALUNQUE variante — serve a misurare l'entropia,
               che e' la metrica pre-registrata di questo test."""
            _dv = next(s.parameters()).device
            h = h.to(_dv); pad = pad.to(_dv)
            a = s.l1(h)
            if MODE in ("reldiff", "relbias"):
                _, w_ = s._attend(a, pad)
                return w_                       # (B,N,N) oppure (B,N,M) con ISAB
            elif s.at is not None:
                _, w = s.at(a, a, a, key_padding_mask=pad, need_weights=True,
                            average_attn_weights=True)
                return w
            return None

        def forward(s, h, pad):
            if s.at is not None or MODE in ("reldiff", "relbias"):
                a = s.l1(h)
                if MODE in ("reldiff", "relbias"):
                    out, _ = s._attend(a, pad)          # UN solo posto, vedi _attend
                    h = h + s.do(out)
                else:
                    h = h + s.do(s.at(a, a, a, key_padding_mask=pad, need_weights=False)[0])
            if USE_GLU:                       # moltiplicativo invece di somme+GELU
                z2 = s.l2(h)
                h = h + s.do(s.gw(z2) * torch.sigmoid(s.gv(z2)))
            elif s.ff is not None:
                h = h + s.do(s.ff(s.l2(h)))
            return h

    class MWGNet(nn.Module):
        """La forma di MWG con TUTTO appreso. 4 parametri per feature:
             tau  scala del confronto trasversale   (quanto e' locale)
             a    direzione e pendenza              (alto buono / basso buono)
             c    soglia dell appartenenza
             w    peso nel prodotto                 (w=0 -> feature ignorata)
           punteggio = log( PRODOTTO_k m_k^w_k ):  congiuntivo come MWG."""
        def __init__(s):
            super().__init__()
            s.ltau = nn.Parameter(torch.zeros(NIN))       # log della temperatura
            # a INIZIALIZZATO A ZERO: il gradiente sceglie il segno liberamente.
            # Con a=+1 per tutte, nessuna feature riusciva ad attraversare lo zero e
            # diventare "basso e' buono" -> la volatilita' restava col segno sbagliato.
            s.a    = nn.Parameter(torch.zeros(NIN))
            s.c    = nn.Parameter(torch.full((NIN,), 0.5))
            s.lw   = nn.Parameter(torch.zeros(NIN))       # log del peso nel prodotto
            s.bl, s.mkt, s.gru = nn.ModuleList([]), None, None   # compatibilita' diagnostiche
        def tokens(s, x): return x
        def forward(s, x, valid):
            _dv = next(s.parameters()).device
            x = x.to(_dv); valid = valid.to(_dv)
            pad = ~valid
            v = valid.float().unsqueeze(1)                          # (B,1,N)
            d = x.unsqueeze(2) - x.unsqueeze(1)                     # (B,N,N,F) confronti a coppie
            tau = s.ltau.exp().clamp(0.02, 50.0)
            p = (torch.sigmoid(d / tau) * v.unsqueeze(-1)).sum(2) \
                / v.sum(2).clamp_min(1.0).unsqueeze(-1)             # (B,N,F) frazione battuta
            m = torch.sigmoid(s.a * (p - s.c)).clamp(1e-4, 1.0)     # appartenenze
            w = s.lw.exp().clamp(0.0, 10.0)
            return (w * m.log()).sum(-1).masked_fill(pad, NEG)      # log del prodotto pesato

    class MLP(nn.Module):                     # name kept; this is the v5 CSRT
        def __init__(s):
            super().__init__()
            if IS_GRU:                          # FeatureEmbedding -> LayerNorm -> GRU condivisa
                s.emb = nn.Sequential(nn.Linear(F_SEQ, DM), nn.LayerNorm(DM))
                s.gru = nn.GRU(DM, DM, num_layers=1, batch_first=True)
                s.inp = None
            else:
                s.emb = s.gru = None
                s.inp = nn.Sequential(nn.Linear(NIN, DM), nn.LayerNorm(DM))
            s.bl = nn.ModuleList([Block() for _ in range(NB)])
            s.ln = nn.LayerNorm(DM)
            s.head = (nn.Sequential(nn.Linear(DM, 32), nn.ReLU(), nn.Linear(32, 1))
                      if IS_GRU else nn.Linear(DM, 1))
            if RGLU:      # percorso lineare diretto SEMPRE presente + ramo LIMITATO
                s.rg_v = nn.Linear(DM, GLU_B, bias=False)
                s.rg_g = nn.Linear(DM, GLU_B)
                s.rg_o = nn.Linear(GLU_B, 1, bias=False)
                s.rg_gamma = nn.Parameter(torch.zeros(1))   # parte da 0 = A_oddv esatto
            else:
                s.rg_v = None
            if MULHEAD or NMU:                       # appartenenze apprese in (0,1)
                s.ma = nn.Parameter(torch.ones(DM)); s.mb = nn.Parameter(torch.zeros(DM))
            if NMU:
                s.wmul = nn.Parameter(torch.full((DM,), 0.5))   # QUALI canali moltiplicare
                s.wadd = nn.Parameter(torch.zeros(DM))          # QUALI sommare
                s.gmix = nn.Parameter(torch.zeros(1))           # quanto pesa il prodotto
            s.mkt = None
            s.stg_mu = nn.Parameter(torch.full((NIN,), 0.5)) if STG else None
            s.sm = (nn.Sequential(nn.Linear(NIN, NIN), nn.GELU(), nn.Linear(NIN, NIN))
                    if SMAX else None)
            if RULE: s.register_buffer("rb_", torch.full((NIN,), 0.5))
            s.sel_on = not BILEV     # col bilevel la selezione parte SPENTA
            if GATES:
                # L0 "hard concrete": gate stocastici con ZERI ESATTI. Il costo e' PER
                # feature, quindi lo stesso lambda funziona con 3 input o con 100.
                s.la = nn.Parameter(torch.full((NIN,), 2.0))   # parte quasi tutto aperto
                _r = max(2, min(8, NIN))
                s.se = nn.Sequential(nn.Linear(NIN, _r), nn.GELU(), nn.Linear(_r, NIN))
                nn.init.zeros_(s.se[2].weight); nn.init.constant_(s.se[2].bias, 3.0)
            else:
                s.la = s.se = None
            if BOOST:                     # stadio 2: piccolo, impara SOLO cio' che il 1 manca
                s.bl2 = nn.ModuleList([Block() for _ in range(1)])
                s.ln2b = nn.LayerNorm(DM); s.head2 = nn.Linear(DM, 1)
                s.gamma = nn.Parameter(torch.zeros(1))     # parte a 0: si parte DALLO stadio 1
            else:
                s.bl2 = None
            if SEQSEL:                    # stato del paniere gia' scelto -> condiziona i successivi
                s.pick = nn.Linear(DM, DM, bias=False)
                s.pgate = nn.Parameter(torch.zeros(1))
        def z_l0(s):
            """Gate strutturale: in addestramento stocastico, in valutazione deterministico.
               Il clamp produce zeri e uni ESATTI, non solo piccoli."""
            if s.la is None: return None
            if s.training:
                u  = torch.rand_like(s.la).clamp(1e-6, 1.0 - 1e-6)
                sg = torch.sigmoid((torch.log(u) - torch.log1p(-u) + s.la) / L0_BETA)
            else:
                sg = torch.sigmoid(s.la)
            return (sg * (L0_ZETA - L0_GAMMA) + L0_GAMMA).clamp(0.0, 1.0)

        def l0_penalty(s):
            """Numero ATTESO di feature vive. E' questo che entra nella loss."""
            if s.stg_mu is not None:      # P(z>0) = Phi(mu/sigma), CDF gaussiana
                return 0.5 * (1.0 + torch.erf(s.stg_mu / (STG_SIG * (2.0 ** 0.5)))).sum()
            if s.la is None: return torch.zeros((), device=next(s.parameters()).device)
            return torch.sigmoid(s.la + L0_SHIFT).sum()

        def gate_in(s, x, valid):
            """L0 decide QUALI feature esistono; SE decide quali contano ADESSO."""
            if s.stg_mu is not None:                      # STG: gaussiana, gradiente esatto
                z = ((s.stg_mu + torch.randn_like(s.stg_mu) * STG_SIG) if s.training
                     else s.stg_mu).clamp(0.0, 1.0)
                x = x * z
            if s.sm is not None and s.sel_on:             # sparsemax PER DATA (TabNet)
                vf  = valid.float().unsqueeze(-1)
                ctx = torch.tanh((x * vf).sum(1) / vf.sum(1).clamp_min(1.0))   # (B,NIN)
                x = x * (_sparsemax(s.sm(ctx)) * float(NIN)).unsqueeze(1)
            if RULE: x = x * (s.rb_ > 0).float()          # regola: secco, fuori da backprop
            if s.la is not None: x = x * s.z_l0()
            if s.se is not None:
                vf  = valid.float().unsqueeze(-1)
                ctx = torch.tanh((x * vf).sum(1) / vf.sum(1).clamp_min(1.0))   # (B,NIN)
                x   = x * torch.sigmoid(s.se(ctx)).unsqueeze(1)
            return x

        def tokens(s, x):
            """Da input a un token per asset, qualunque sia il braccio."""
            x = x.to(next(s.parameters()).device)
            if s.gru is not None:
                B_, N_, L_, F_ = x.shape
                e = s.emb(x.reshape(B_*N_, L_, F_))
                return s.gru(e)[0][:, -1].reshape(B_, N_, -1)   # ultimo stato nascosto
            return s.inp(x)

        def forward(s, x, valid):
            _dv = next(s.parameters()).device
            x = x.to(_dv); valid = valid.to(_dv)
            x = s.gate_in(x, valid)
            pad = ~valid
            h = s.tokens(x)
            if False:                          # (B,N,L,F) -> token per asset
                pass
            if s.mkt is not None:                                  # token di contesto in testa
                h = torch.cat([s.mkt.expand(h.shape[0], 1, -1), h], 1)
                pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
            for b in s.bl: h = b(h, pad)
            z = s.ln(h)
            if NMU:
                m_ = torch.sigmoid(s.ma * z + s.mb)                    # appartenenze
                Wm = s.wmul.clamp(0.0, 1.0)                            # 1 = moltiplica, 0 = ignora
                mul = (Wm * m_ + 1.0 - Wm).clamp_min(1e-6).log().sum(-1)
                add = (z * s.wadd.clamp(-1.0, 1.0)).sum(-1)
                g_  = torch.sigmoid(s.gmix)
                out1 = (1.0 - g_) * add + g_ * mul
            elif MULHEAD:
                m_ = torch.sigmoid(s.ma * z + s.mb)
                out1 = m_.clamp_min(1e-6).log().sum(-1)                # log del PRODOTTO
            else:
                out1 = s.head(z).squeeze(-1)
                if s.rg_v is not None:                     # RankGLU: bounded dalla sigmoide
                    out1 = out1 + s.rg_gamma * s.rg_o(
                        s.rg_v(z) * torch.sigmoid(s.rg_g(z))).squeeze(-1)
            if s.bl2 is not None:                          # BOOSTING
                h2 = s.tokens(x)
                for b in s.bl2: h2 = b(h2, pad)
                out1 = out1 + s.gamma * s.head2(s.ln2b(h2)).squeeze(-1)
            if SEQSEL:                                     # SELEZIONE SEQUENZIALE
                sc = out1.masked_fill(pad, NEG)
                acc = torch.zeros_like(h[:, :1, :])         # riassunto dei nomi gia' scelti
                taken = torch.zeros_like(sc, dtype=torch.bool)
                outs = torch.full_like(sc, NEG)
                outs = torch.zeros_like(sc)
                for step in range(TOP_K):
                    adj = sc + s.pgate * (h * s.pick(acc)).sum(-1)   # penalizza chi somiglia ai presi
                    adj = adj.masked_fill(pad | taken, NEG)
                    p = torch.softmax(adj, 1)                        # scelta MORBIDA: porta il gradiente
                    j = adj.argmax(1, keepdim=True)                  # scelta SECCA: e' quella vera
                    oh = torch.zeros_like(p).scatter_(1, j, 1.0)
                    st = oh + p - p.detach()                         # avanti secca, indietro morbida
                    outs = outs + float(TOP_K - step) * st           # punteggio = ordine di scelta
                    taken = taken | (oh > 0.5)
                    acc = acc + (p.unsqueeze(-1) * h).sum(1, keepdim=True) / TOP_K
                return outs.masked_fill(pad, NEG)
            return out1.masked_fill(pad, NEG)
    if MWGNET: MLP = MWGNet
    print(f"[HB] braccio={SEL_ARM} parametri={sum(p.numel() for p in MLP().parameters()):,} "
          f"| blocchi={NB} d={DM} ff={DFF} drop={DRP} att={bool(HAS_ATT)} ffn={bool(HAS_FFN)}", flush=True)

    def lam(s, gain, rel, v, k=TOP_K):
        B, Nn = s.shape; vf = v.float(); gain = gain*vf
        ide = torch.sort(gain, 1, descending=True).values
        da = 1.0/torch.log2(torch.arange(2, Nn+2, dtype=torch.float32))
        idcg = (ide[:,:k]*da[:k]).sum(1).clamp_min(1e-9)
        rk = torch.argsort(torch.argsort(-s, 1), 1).float()
        di = torch.where(rk < k, 1.0/torch.log2(rk+2.0), torch.zeros_like(rk))*vf
        dn = ((gain.unsqueeze(2)-gain.unsqueeze(1))*(di.unsqueeze(2)-di.unsqueeze(1))).abs()/idcg.view(B,1,1)
        pos = (rel.unsqueeze(2) > rel.unsqueeze(1)) & v.unsqueeze(2) & v.unsqueeze(1)
        npz = pos.sum()
        if npz == 0: return s.sum()*0.0
        return (F.softplus(-(s.unsqueeze(2)-s.unsqueeze(1)))*dn*pos.float()).sum()/npz

    def _sparsemax(z, dim=-1):
        """Proiezione sul simplesso: somma a 1 con ZERI ESATTI e Jacobiano ESATTO
           (niente straight-through, niente gradiente distorto)."""
        zs, _ = torch.sort(z, dim=dim, descending=True)
        rg = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
        rg = rg.view(*([1] * (z.dim() - 1)), -1)
        cs = zs.cumsum(dim)
        km = ((1.0 + rg * zs > cs).to(z.dtype) * rg).max(dim, keepdim=True).values
        tau_ = (cs.gather(dim, km.long() - 1) - 1.0) / km
        return (z - tau_).clamp_min(0.0)

    def soft_topk_w(scores, valid, k=TOP_K, tau=SOFT_TAU):
        vf = valid.float(); n = vf.sum(1, keepdim=True).clamp_min(1.0)
        mu = (scores * vf).sum(1, keepdim=True) / n
        var = (((scores - mu) * vf) ** 2).sum(1, keepdim=True) / n
        sn = ((scores - mu) / var.sqrt().clamp_min(1e-6)).masked_fill(~valid, -1e4)
        kth = torch.topk(sn, k, 1).values[:, -1:].detach()
        w = torch.sigmoid((sn - kth) / tau) * vf
        return w / w.sum(1, keepdim=True).clamp_min(1e-6)

    def hard_topk_w(scores, valid, k=TOP_K, tau=SOFT_TAU):
        """Straight-through top-k: the FORWARD pass holds exactly k names at 1/k, the
           BACKWARD pass borrows the soft gradient. Cardinality is k by construction, so
           the degenerate 'basket becomes the universe' fixed point cannot be reached.
           It also closes the train/deploy gap: today the loss sees a soft ~16-name basket
           while the book is run on 5 hard names."""
        ws = soft_topk_w(scores, valid, k, tau)
        sn = scores.masked_fill(~valid, -1e9)
        hardm = torch.zeros_like(ws).scatter_(1, torch.topk(sn, k, 1).indices, 1.0 / k)
        return hardm + (ws - ws.detach())        # value = hard, gradient = soft

    def diagnose(m, idx, Xt, Vt):
        """score_sd = dev.std trasversale dei punteggi GREZZI; eff_k = 1/sum(w^2) dei pesi soft.
           Robusto ai nan: con un pool da 141 e solo ~42 validi molte righe sono quasi tutte
           mascherate, e una singola riga degenere renderebbe nan l'intera media."""
        m.eval(); sds, eks, ents, ctrs, nnan = [], [], [], [], 0
        with torch.no_grad():
            for i in range(0, len(idx), 128):
                c = idx[i:i+128]
                s_ = m(Xt[c], Vt[c]).cpu(); v = Vt[c].cpu()
                nnan += int(torch.isnan(s_.masked_fill(~v, 0.0)).sum())
                for row in range(s_.shape[0]):
                    vv = v[row]
                    if int(vv.sum()) < 2: continue
                    x = s_[row][vv]
                    if not torch.isfinite(x).all(): continue
                    sds.append(float(x.std()))
                # entropia dell'attention, normalizzata su log(n): 1.0 = uniforme = MORTA
                with torch.no_grad():
                    if len(m.bl):
                        h_ = m.tokens(Xt[c]); p_ = ~Vt[c]
                        if m.mkt is not None:
                            h_ = torch.cat([m.mkt.expand(h_.shape[0], 1, -1), h_], 1)
                            p_ = torch.cat([torch.zeros_like(p_[:, :1]), p_], 1)
                        ct = m.bl[0].attn_contrib(h_, p_)
                        if ct is not None: ctrs.append(ct)
                        aw = m.bl[0].attn_w(h_, p_)
                        if aw is not None:
                            if m.mkt is not None: aw = aw[:, 1:, 1:]
                            aw = aw.cpu()
                            q_ = aw.clamp_min(1e-12)
                            ent = -(q_ * q_.log()).sum(-1)
                            if aw.shape[-1] == v.shape[1]:       # tutte le coppie
                                nv = v.sum(1, keepdim=True).float().clamp_min(2.0)
                            else:                                # ISAB: righe lunghe M
                                nv = torch.full_like(ent[:, :1], float(aw.shape[-1]))
                            re = (ent / nv.log()).masked_select(v)
                            if re.numel(): ents.append(float(re.mean()))
                w = soft_topk_w(s_, v)
                e = 1.0 / (w ** 2).sum(1).clamp_min(1e-9)
                e = e[torch.isfinite(e) & (v.sum(1) >= TOP_K)]
                if e.numel(): eks.append(float(e.mean()))
        if nnan: print(f"[HB] ATTENZIONE: {nnan} punteggi nan su posizioni VALIDE", flush=True)
        # ---- i GATE: la lettura principale di questo test ----
        gz = seg = None
        with torch.no_grad():
            if getattr(m, "stg_mu", None) is not None:
                gz = m.stg_mu.detach().clamp(0.0, 1.0).cpu().tolist()
            elif hasattr(m, "rb_"):
                gz = (m.rb_ > 0).float().cpu().tolist()
            if getattr(m, "sm", None) is not None:             # maschera sparsemax per DATA
                gs = []
                for i in range(0, len(idx), 128):
                    c  = idx[i:i+128]
                    vf = Vt[c].float().unsqueeze(-1)
                    ct = torch.tanh((Xt[c] * vf).sum(1) / vf.sum(1).clamp_min(1.0))
                    gs.append((_sparsemax(m.sm(ct)) * float(NIN)).cpu())
                gs = torch.cat(gs)
                gz  = gs.mean(0).tolist()
                seg = {"media": gs.mean(0).tolist(), "sd_nel_tempo": gs.std(0).tolist(),
                       "frazione_a_zero": (gs == 0).float().mean(0).tolist()}
        if getattr(m, "la", None) is not None:
            with torch.no_grad():
                gz = m.z_l0().detach().cpu().tolist()          # deterministico: m.eval()
                if m.se is not None:
                    gs = []
                    for i in range(0, len(idx), 128):
                        c  = idx[i:i+128]
                        x_ = Xt[c] * m.z_l0()
                        vf = Vt[c].float().unsqueeze(-1)
                        ct = torch.tanh((x_ * vf).sum(1) / vf.sum(1).clamp_min(1.0))
                        gs.append(torch.sigmoid(m.se(ct)).cpu())
                    gs  = torch.cat(gs)                        # (date, NIN)
                    seg = {"media": gs.mean(0).tolist(), "sd_nel_tempo": gs.std(0).tolist()}
        return (float(np.mean(sds)) if sds else float("nan"),
                float(np.mean(eks)) if eks else float("nan"),
                float(np.mean(ents)) if ents else float("nan"),
                float(np.mean(ctrs)) if ctrs else float("nan"), gz, seg)

    def arm_loss(scores, valid, top10, exc, arm, path=None, fwd=None, ru=None):
        """Due obiettivi PER-ASSET. Nessuno dei due accoppia gli asset fra loro:
           se il modello impara la sezione trasversale, l'ha imparata dall'ATTENTION."""
        vf = valid.float(); den = vf.sum().clamp_min(1.0)
        s_ = scores.masked_fill(~valid, 0.0)              # -1e9 farebbe esplodere BCE/MSE
        if arm == "__mai__":                                   # probabilita' di stare nel top 10%
            l = F.binary_cross_entropy_with_logits(s_, top10, reduction="none")
            return (l * vf).sum() / den
        if CURVE:
            """Loss del notebook del PI, versione BACKPROP ('NNNET backprop try'):
                   base = (1 + media(r))^365 - 1                 CAGR annualizzato
                   loss = -( base * (1 - maxdd) * (1 - ddur/n) )
               Su TUTTO il periodo di training, batch pieno.
               NOTA: nel loro codice ddur nasce da argmin/nonzero/conteggi, quindi NON ha
               gradiente: e' un moltiplicatore costante. Replicato identico."""
            w = soft_topk_w(scores, valid)
            r = (w * fwd * valid.float()).sum(1) / H            # rendimento giornaliero
            V = torch.cumprod(1.0 + r.clamp(-0.95, 10.0), 0)
            dd = 1.0 - V / torch.cummax(V, 0).values.clamp_min(1e-6)
            maxdd = dd.max().clamp(max=0.99)                    # derivabile
            with torch.no_grad():                               # durata: senza gradiente
                u = (dd > 1e-6).float()
                run = best = 0.0
                for x in u.tolist():
                    run = run + 1 if x > 0 else 0.0
                    best = max(best, run)
                ddur = best / max(float(dd.shape[0]), best)
            base = (1.0 + r.mean().clamp(-0.5, 0.5)) ** 365 - 1.0
            return -(base * (1.0 - maxdd) * (1.0 - ddur))

        # ---- relrisk: eccesso medio diviso il DRAWDOWN medio del percorso del paniere ----
        w  = soft_topk_w(scores, valid)                    # pesi differenziabili sul top-5
        V  = (w.unsqueeze(1) * path).sum(-1)               # (B,H) valore del paniere giorno per giorno
        V  = torch.cat([torch.ones_like(V[:, :1]), V], 1)  # V_0 = 1
        dd = 1.0 - V / torch.cummax(V, dim=1).values.clamp_min(1e-6)
        kind = "maxdd"
        if kind == "maxdd":      risk = dd.max(1).values          # Calmar: solo il punto peggiore
        elif kind == "meandd":   risk = (dd.sum(1) / (dd > 0).float().sum(1).clamp_min(1.0))
        else:                    risk = dd.mean(1)                # media con gli zeri (vecchia)
        exc_b = (w * fwd * vf).sum(1) - ru                 # eccesso del paniere a fine finestra
        return -exc_b.mean() / risk.mean().clamp_min(DD_FLOOR)

    ALL, DIAG = {}, []
    for tag, H, STEP, BURN, RETR, EMB, HOLD in CFG:
        print(f"[HB] ===== {tag} : etichetta {H}g, ribilancio ogni {STEP}g =====", flush=True)
        start = max(WINDOW, STD_WIN, LAG_L)+1
        grid = np.arange(start, T-H, STEP); grid = grid[inf_ok[grid].sum(1) >= 10]  # griglia comune
        D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
        print(f"[HB] {D} punti di ribilancio, {dates[0].date()} -> {dates[-1].date()}", flush=True)

        X = (np.zeros((D, NMAX, L_SEQ, F_SEQ), np.float32) if IS_GRU
             else np.zeros((D, NMAX, NIN), np.float32))  # GREZZE: ret14, ret28, std63 (+ log mcap nel braccio C)
        IS50 = np.zeros((D, NMAX), bool)          # membri del pool che sono anche top 50
        ISTR = np.zeros((D, NMAX), bool)          # membri da cui si campiona in training
        VALID = np.zeros((D, NMAX), bool)
        FWD = np.zeros((D, NMAX), np.float32); REL = np.zeros((D, NMAX), np.int64)
        SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)
        RU = np.zeros(D, np.float32)
        PATH = np.zeros((D, H, NMAX), np.float32)   # V_s/V_0 per s=1..H
        R1D  = np.zeros((D, NMAX), np.float32)      # rendimento 1 giorno, per il libro
        TOP10 = np.zeros((D, NMAX), np.float32); EXC = np.zeros((D, NMAX), np.float32)
        # canali FINTI: rumore vero e proprio, ma con seme fisso -> sono feature stabili,
        # identiche in addestramento e in inferenza e identiche fra container. Servono a
        # verificare che il gate le butti: se le tiene, non sta selezionando.
        DEC = (np.random.default_rng(777)
                 .standard_normal((D, FEAT[0].shape[1], NDEC)).astype(np.float32)
               if NDEC else None)      # asse simboli COMPLETO: idx indicizza l'universo
        for j, t in enumerate(grid):
            idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
            if DEC is not None: X[j, :n, NIN-NDEC:] = DEC[j][idx]
            for k in range(NF):
                a = FEAT[k][t, idx]; sd = a.std()
                z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
                hi = nmr.cdf(z)
                gm.append(hi)                          # MWG usa tutte e tre
                if not IS_GRU:
                    if USE_Z:
                        X[j,:n,2*k] = z; X[j,:n,2*k+1] = hi
                    else:                              # GREZZO: monotono e per-asset
                        X[j,:n,k] = np.sign(a)*np.log1p(np.abs(a))
            if IS_GRU:                       # L giorni x F serie, z-score per (giorno, feature)
                for _l in range(L_SEQ):
                    tt = t - (L_SEQ - 1 - _l)
                    for _f in range(F_SEQ):
                        a2 = SEQF[_f][tt, idx]; s2 = np.nanstd(a2)
                        X[j,:n,_l,_f] = (np.clip((a2-np.nanmean(a2))/s2, -5, 5)
                                         if s2 > 0 else 0.0)
                X[j,:n] = np.nan_to_num(X[j,:n], nan=0.0)
            VALID[j,:n] = True; IS50[j,:n] = inf_ok[t, idx]; ISTR[j,:n] = train_ok[t, idx]
            r = np.nan_to_num(px[t+H, idx]/px[t, idx]-1.0, nan=0.0)   # label AND book: same H
            FWD[j,:n] = r.astype(np.float32); RU[j] = float(r.mean())
            REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
            rk_ = pd.Series(r).rank(pct=True).to_numpy()
            TOP10[j,:n] = (rk_ >= 0.90).astype(np.float32)      # nel top 10% di quella data
            EXC[j,:n]   = (r - r.mean()).astype(np.float32)     # eccesso sull'universo
            SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])
            for _s in range(1, H+1):
                PATH[j,_s-1,:n] = np.nan_to_num(px[t+_s, idx]/px[t, idx], nan=1.0)
            R1D[j,:n] = np.nan_to_num(px[t+1, idx]/px[t, idx]-1.0, nan=0.0)

        Xt = torch.from_numpy(X); Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
        Ft = torch.from_numpy(FWD); Ut = torch.from_numpy(RU)
        Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32))
        Tt = torch.from_numpy(TOP10); Et = torch.from_numpy(EXC)
        Pt = torch.from_numpy(PATH)
        V50 = VALID & IS50; V50t = torch.from_numpy(V50)   # inferenza: solo top 50
        K50 = int(V50.sum(1).max())
        gi50 = np.zeros((D, K50), np.int64); gv50 = np.zeros((D, K50), bool)
        for j in range(D):
            vv = np.flatnonzero(V50[j]); gi50[j,:len(vv)] = vv; gv50[j,:len(vv)] = True
        X50t = torch.from_numpy(X[np.arange(D)[:,None], gi50]).to(DEV)   # (D, K50, NIN) compatto
        G50t = torch.from_numpy(gv50).to(DEV)
        VTR = VALID & ISTR                                 # campionamento: il pool del braccio

        @torch.no_grad()
        def sc_idx(m, idx):
            m.eval()
            """Punteggi sull'insieme COMPATTO dei top 50, poi rimessi al loro posto nel
               vettore largo NMAX. Nessun padding: stessa forma del training, e si evita il
               fast path della MultiheadAttention che con molte posizioni vuote da' nan."""
            if not len(idx): return np.zeros((0, NMAX), np.float32)
            oc = np.concatenate([m(X50t[idx[i:i+128]], G50t[idx[i:i+128]]).cpu().numpy()
                                 for i in range(0, len(idx), 128)])          # (n, K50)
            o = np.full((len(idx), NMAX), -1e9, np.float32)
            for a, d in enumerate(idx):
                k = int(gv50[d].sum()); o[a, gi50[d][:k]] = oc[a, :k]
            return o

        def sharpe_on(days, score_of):
            """Stesso libro a falde sovrapposte, su una lista qualunque di date consecutive.
               Serve a misurare la performance DENTRO il training e confrontarla col fuori
               campione: e' la misura diretta dell'overfitting."""
            picks = {}
            for d in days:
                v = V50[d]; sc = np.where(v, np.nan_to_num(score_of(d), nan=-1e9), -1e9)
                picks[d] = np.argsort(-sc)[:TOP_K]
            gr, to, prev = [], [], set()
            for k, d in enumerate(days):
                act = [days[k-j] for j in range(H) if k-j >= 0]
                gr.append(float(np.mean([np.mean(R1D[d][picks[a]]) for a in act])))
                held = set()
                for a in act: held |= set(SYM[a][picks[a]])
                to.append(len(held ^ prev)/max(len(held), 1)); prev = held
            gr = np.asarray(gr); net = gr - np.asarray(to)*COST_BPS/1e4
            ppy = 365.0/STEP
            if net.std(ddof=1) <= 0: return float("nan")
            return float(net.mean()*ppy/(net.std(ddof=1)*np.sqrt(ppy)))

        def hlw(sc, idx):
            return float(np.mean([np.log1p(max(float(np.mean(
                FWD[d][np.argsort(-np.where(V50[d], sc[j], -1e9))[:TOP_K]])), -0.95))
                for j, d in enumerate(idx)]))

        def resample(tr, rng, K=SUBSET):
            """Un esempio di training = una giornata con K nomi pescati a caso dal POOL (top 150).
               Taglia identica all'inferenza, cosi' l'attention vede sempre insiemi della stessa
               dimensione. Si ripesca a OGNI epoca: i pesi non si azzerano, quindi il modello
               accumula e nel corso del training vede tutto il pool in molte combinazioni.
               Le etichette si RICALCOLANO sul sottoinsieme, cosi' ogni esempio e' una
               cross-section autosufficiente di K nomi, esattamente come una data di inferenza."""
            n = len(tr); gi = np.zeros((n, K), np.int64); gv = np.zeros((n, K), bool)
            for a, j in enumerate(tr):
                v = np.flatnonzero(VTR[j])
                if len(v) >= K: gi[a] = rng.choice(v, K, replace=False); gv[a] = True
                else:           gi[a, :len(v)] = v; gv[a, :len(v)] = True
            rowi = tr[:, None]
            Xs = X[rowi, gi]; Fs = FWD[rowi, gi]
            Ps = np.stack([PATH[tr[a]][:, gi[a]] for a in range(n)])        # (n, H, K)
            den = np.maximum(gv.sum(1), 1).astype(np.float32)
            Us = (Fs * gv).sum(1) / den                                     # media dell'insieme
            Es = ((Fs - Us[:, None]) * gv).astype(np.float32)
            ordr = np.argsort(np.argsort(-np.where(gv, Fs, -np.inf), 1), 1) # 0 = migliore
            Ts = ((ordr < np.ceil(0.10*den)[:, None]) & gv).astype(np.float32)
            t_ = torch.from_numpy
            return (t_(Xs), t_(gv), t_(Ts), t_(Es), t_(Ps), t_(Fs), t_(Us.astype(np.float32)))

        def train(tr, ho, seed, arm):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = MLP().to(DEV)
            _gp = [q for n_, q in m.named_parameters() if n_ == "stg_mu"]
            _op = [q for n_, q in m.named_parameters() if n_ != "stg_mu"]
            opt = torch.optim.AdamW(                       # i gate hanno lr 100x: senza,
                [{"params": _op},                          # 300 passi non bastano a chiuderli
                 {"params": _gp, "lr": STG_LR, "weight_decay": 0.0}],
                lr=LR, weight_decay=WD_ARM)
            EP = ((EP_BILEV if BILEV else 300) if CURVE else EPOCHS)   # batch pieno: 1 passo/epoca
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP, eta_min=LR/20)
            optg = (torch.optim.AdamW([q for n_, q in m.named_parameters()
                                       if n_.startswith("sm.")], lr=GLR, weight_decay=0.0)
                    if BILEV else None)
            best, bad, swa, sn = -1e9, 0, None, 0
            bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            for ep in range(EP):
                m.train()
                eX, eV, eT, eE, eP, eF, eU = (t.to(DEV) for t in resample(tr, rng))  # una sola volta
                if CURVE:
                    batches = [np.arange(len(tr))]      # TUTTO il periodo in un colpo
                else:
                    order = rng.permutation(len(tr))
                    batches = [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
                for c in batches:
                    opt.zero_grad()
                    l = arm_loss(m(eX[c], eV[c]), eV[c], eT[c],
                                 eE[c], arm, eP[c], eF[c], eU[c])
                    if GATES: l = l + L0_LAMBDA * m.l0_penalty()
                    if STG:   l = l + STG_LAM   * m.l0_penalty()
                    if torch.isfinite(l) and l.requires_grad:
                        l.backward(); nn.utils.clip_grad_norm_(m.parameters(), CLIP * (100.0 if CURVE else 1.0)); opt.step()
                sch.step()
                if BILEV and ep == WARMUP:
                    m.sel_on = True
                    print(f"[HB] selezione accesa all'epoca {ep}", flush=True)
                if BILEV and ep >= WARMUP:
                    # i GATE imparano da 260 giorni MAI visti dai pesi
                    hX, hV, hT, hE, hP, hF, hU = (t.to(DEV) for t in resample(ho, rng))
                    m.zero_grad()
                    lv = arm_loss(m(hX, hV), hV, hT, hE, arm, hP, hF, hU)
                    if torch.isfinite(lv) and lv.requires_grad:
                        lv.backward(); optg.step()
                    m.zero_grad()
                if RULE and ep % RULE_EVERY == RULE_EVERY - 1:
                    # Quanto peggiora la loss se DISTRUGGO la sezione trasversale del
                    # canale k? E' la misura vera di utilita', e non passa dal gradiente:
                    # nessun problema di budget di passi. Regola tipo DeepSeek: +g / -g.
                    with torch.no_grad():
                        m.eval(); c0 = batches[0]
                        _lf = lambda xx: float(arm_loss(m(xx, eV[c0]), eV[c0], eT[c0],
                                                        eE[c0], arm, eP[c0], eF[c0], eU[c0]))
                        _b = _lf(eX[c0]); _d = []
                        for _k in range(NIN):
                            _xp = eX[c0].clone()
                            _pm = torch.randperm(_xp.shape[1], device=_xp.device)
                            _xp[:, :, _k] = _xp[:, _pm, _k]
                            _d.append(_lf(_xp) - _b)
                        _dv = torch.tensor(_d, device=m.rb_.device)
                        m.rb_ += RULE_G * torch.sign(_dv - _dv.median())
                        m.train()
                if ep >= EP - SWA_LAST:              # v5: accumulate UNCONDITIONALLY
                    sd_ = {k: t.detach().clone() for k, t in m.state_dict().items()}
                    swa = sd_ if swa is None else {k: swa[k] + sd_[k] for k in sd_}
                    sn += 1
                v = hlw(sc_idx(m, ho), ho)
                if v > best: best, bad = v, 0
                else:
                    bad += 1
                    if bad >= PATIENCE and ep >= EP - SWA_LAST - 1: break
            if sn:                                        # v5: ALWAYS return the tail average
                m.load_state_dict({k: (t/sn if t.is_floating_point() else t)
                                   for k, t in swa.items()})
            return m

        folds, t = [], BURN
        while t+EMB < D:
            te = min(t+RETR, D); folds.append((t, t+EMB, te)); t = te
        if TEST_WIN is not None:
            _y0, _y1 = TEST_WIN
            folds = [f for f in folds
                     if dates[f[1]].year >= _y0 and dates[min(f[2]-1, D-1)].year <= _y1]
            print((f"[HB] finestra {TEST_WIN[0]}..{TEST_WIN[1]}: {len(folds)} fold "
                   f"({dates[folds[0][1]].date()} -> {dates[folds[-1][2]-1].date()})")
                  if folds else "[HB] ATTENZIONE: nessun fold nella finestra", flush=True)
        SA = dict(PRELOAD) if PRELOAD else {}
        if SEL_FOLD is not None:
            pass
        for ARM in ([SEL_ARM] if SEL_ARM else ()):
          import pickle as _pk
          S = {}
          _d0 = len(DIAG)
          for fi, (a1, b0, b1) in enumerate(folds):
              if SEL_FOLD is not None and fi != SEL_FOLD: continue
              t0 = _t.time(); ta = np.arange(0, a1)
              ho, tr = ta[-HOLD:], ta[:-HOLD-EMB]; te = np.arange(b0, b1)
              if TR_MAX is not None: tr = tr[-TR_MAX:]      # finestra corta e RECENTE
              if len(tr) < 60 or len(te) == 0: continue
              rk = []; models = []
              for sd_ in SEEDSETS[SEED_IX]:
                  for bag in range(N_BAG):
                      m = train(tr, ho, sd_*100+bag, ARM); models.append(m); o = sc_idx(m, te)
                      r = np.full_like(o, np.nan, dtype=np.float64)
                      for j, d in enumerate(te):
                          v = V50[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                      rk.append(r)
              av = np.nanmean(np.stack(rk), 0)
              for j, d in enumerate(te): S[d] = av[j]
              tr_ev = tr[-800:]                      # coda del training: campione ampio ma economico
              rk_is = []
              for _m in models:
                  oi = sc_idx(_m, tr_ev)
                  ri = np.full_like(oi, np.nan, dtype=np.float64)
                  for jj, dd_ in enumerate(tr_ev):
                      vv = V50[dd_]; ri[jj, vv] = pd.Series(oi[jj, vv]).rank(pct=True).to_numpy()
                  rk_is.append(ri)
              av_is = np.nanmean(np.stack(rk_is), 0)
              S_is = {d: av_is[jj] for jj, d in enumerate(tr_ev)}
              sh_is = sharpe_on(list(tr_ev), lambda d: S_is[d])
              S_oos = {d: av[jj] for jj, d in enumerate(te)}
              sh_oos = sharpe_on(list(te), lambda d: S_oos[d])
              ssd, ek, aent, actr, gz, seg = diagnose(m, te, X50t, G50t)
              _pars = None
              if MWGNET:                       # parametri APPRESI, leggibili
                  with torch.no_grad():
                      _pars = {"tau": m.ltau.exp().clamp(0.02,50).tolist(),
                               "a":   m.a.tolist(),
                               "c":   m.c.tolist(),
                               "w":   m.lw.exp().clamp(0,10).tolist()}
              DIAG.append({"tag": tag, "arm": ARM, "fold": fi, "score_sd": ssd,
                           "eff_k": ek, "attn_entropy": aent, "attn_contrib": actr, "pars": _pars,
                           "gate_l0": gz, "gate_adatt": seg, "sharpe_IS": sh_is, "sharpe_OOS": sh_oos, "n_univ": float(V50[te].sum(1).mean()), "n_pool": float(VTR[te].sum(1).mean())})
              if fi % 3 == 0:
                  print(f"[HB] {tag} [{ARM}] fold {fi:2d} soft_eff_k={ek:.1f}/"
                        f"{V50[te].sum(1).mean():.0f} sd={ssd:.4f} {_t.time()-t0:.0f}s", flush=True)

          SA[ARM] = S
        if SEL_FOLD is not None:
            return {"arm": SEL_ARM, "fold": SEL_FOLD,
                    "seed_ix": SEED_IX,
                    "S": {int(k): v.tolist() for k, v in SA.get(SEL_ARM, {}).items()},
                    "diag": DIAG}
        if TEST_WIN is not None and SA:
            _y0, _y1 = TEST_WIN
            SA = {a: {d: v for d, v in sd_.items() if _y0 <= dates[d].year <= _y1}
                  for a, sd_ in SA.items()}
        if len(SA) > 1:                      # date IDENTICHE per tutti: il bootstrap
            _cm = set.intersection(*[set(v) for v in SA.values()])   # appaiato lo esige
            SA = {a: {d: v for d, v in sd_.items() if d in _cm} for a, sd_ in SA.items()}
        ARMS_L = list(SA); oos = sorted(SA[ARMS_L[0]])
        print(f"[HB] libro su {len(oos)} date: {dates[oos[0]].date()} -> {dates[oos[-1]].date()}", flush=True)
        yrs = (dates[oos[-1]]-dates[oos[0]]).days/365; py = len(oos)/yrs
        def book(get):
            """H=7 con ribilancio giornaliero => 7 falde sovrapposte, ognuna tenuta H giorni.
               Il rendimento del giorno t e' la media delle falde attive: si rinnova 1/H al giorno.
               NON si compongono rendimenti a H giorni ogni giorno (bug axial2: 11.241.284x)."""
            picks = {}
            for d in oos:
                v = V50[d]; sc = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
                picks[d] = np.argsort(-sc)[:TOP_K]
            gr, to = [], []
            prev_set = set()
            for k, d in enumerate(oos):
                act = [oos[k-j] for j in range(H) if k-j >= 0]        # falde ancora aperte
                gr.append(float(np.mean([np.mean(R1D[d][picks[a]]) for a in act])))
                held = set()
                for a in act: held |= set(SYM[a][picks[a]])
                to.append(len(held ^ prev_set)/max(len(held), 1)); prev_set = held
            gr = np.asarray(gr); net = gr - np.asarray(to)*COST_BPS/1e4
            eq = np.cumprod(1+net); dd = 1-eq/np.maximum.accumulate(eq)
            return {"net_sharpe": float(net.mean()*py/(net.std(ddof=1)*np.sqrt(py))),
                    "gross_sharpe": float(gr.mean()*py/(gr.std(ddof=1)*np.sqrt(py))),
                    "net_cagr": float(eq[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
                    "turnover": float(np.mean(to)), "mult": float(eq[-1]),
                    "_eq": eq, "_net": net, "_d": [dates[d] for d in oos]}
        R = {a: book(lambda d, a=a: SA[a][d]) for a in ARMS_L}   # per seme: serve al riquadro
        BASE = sorted({a.split(chr(35))[0] for a in ARMS_L})
        AGG  = {b: {d: np.mean([SA[a][d] for a in ARMS_L
                                if a.split(chr(35))[0] == b], 0) for d in oos} for b in BASE}
        RA = {b: book(lambda d, b=b: AGG[b][d]) for b in BASE}   # UNA curva per braccio
        RA["MWG"] = book(lambda d: MWG[d])
        R["MWG"] = RA["MWG"]
        print("[HB] --- AGGREGATO (media dei ranghi su tutti i semi) ---", flush=True)
        for k, v in RA.items():
            _sp = [R[a]["net_sharpe"] for a in ARMS_L if a.split(chr(35))[0] == k]
            print(f"[HB] {tag} | {k:<8} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
                  f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} turn {v['turnover']:.2f} "
                  f"{v['mult']:.1f}x"
                  + (f"   [semi {min(_sp):.2f}..{max(_sp):.2f}]" if len(_sp) > 1 else ""), flush=True)
        print("[HB] --- per seme ---", flush=True)
        for k, v in R.items():
            print(f"[HB] {tag} | {k:<4} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
                  f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} turn {v['turnover']:.2f} "
                  f"{v['mult']:.1f}x", flush=True)
        rng = np.random.default_rng(0); n, B, L = len(oos), 5000, max(5, 40//STEP)
        ix = []
        for _ in range(B):
            o = []
            while len(o) < n:
                st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
            ix.append(np.array(o[:n]))
        sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
        bt = {}
        for a_ in BASE:                        # UN confronto per braccio, sull'aggregato
            ra, rb = RA[a_]["_net"], RA["MWG"]["_net"]
            dv = np.array([sh(ra[i_])-sh(rb[i_]) for i_ in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
            bt[a_] = {"delta": float(sh(ra)-sh(rb)), "ci": [float(lo), float(hi)],
                      "p": float((dv > 0).mean())}
            print(f"[HB] {tag} | AGGREGATO {a_:<8} - MWG: Delta={sh(ra)-sh(rb):+.3f} "
                  f"CI[{lo:+.3f},{hi:+.3f}] P={float((dv>0).mean()):.3f}", flush=True)
        for a_ in ARMS_L:
            ra, rb = R[a_]["_net"], R["MWG"]["_net"]
            dv = np.array([sh(ra[i_])-sh(rb[i_]) for i_ in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
            bt["seme_" + a_] = {"delta": float(sh(ra)-sh(rb)), "ci": [float(lo), float(hi)],
                      "p": float((dv > 0).mean())}
            print(f"[HB] {tag} | {a_:<12} - MWG: Delta={sh(ra)-sh(rb):+.3f} "
                  f"CI[{lo:+.3f},{hi:+.3f}] P={float((dv>0).mean()):.3f}", flush=True)
        ALL[tag] = {"results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                                for k, v in R.items()},
                    "boot": bt, "n": len(oos), "_RA": RA,
                    "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
                    "_R": R}

    import matplotlib.cm as _cm
    fig, ax = plt.subplots(1, len(ALL), figsize=(13, 7), squeeze=False)
    ax = ax.ravel()
    for i, (tag, A) in enumerate(ALL.items()):
        curves = list(A["_R"].items())
        base = sorted({k.split("#")[0] for k, _ in curves if k != "MWG"})
        cmap = {b: _cm.tab10(j % 10) for j, b in enumerate(base)}
        import numpy as _np2
        for b in base:                      # UNA curva: l'aggregato. La banda mostra i semi.
            seeds = [r["_eq"] for nm, r in curves if nm != "MWG" and nm.split("#")[0] == b]
            ragg  = A["_RA"][b]
            if len(seeds) > 1:
                lo_ = _np2.min(_np2.vstack(seeds), 0); hi_ = _np2.max(_np2.vstack(seeds), 0)
                ax[i].fill_between(ragg["_d"], lo_, hi_, color=cmap[b], alpha=0.13, lw=0)
            ax[i].plot(ragg["_d"], ragg["_eq"], lw=1.8, color=cmap[b],
                       label=f"{b} — Sharpe {ragg['net_sharpe']:.2f}")
        if "MWG" in A["_RA"]:                                   # MWG SEMPRE, sopra tutto
            r = A["_RA"]["MWG"]
            ax[i].plot(r["_d"], r["_eq"], lw=2.6, color="black",
                       label=f"MWG — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
        ax[i].set_yscale("log"); ax[i].set_title(tag, fontsize=12, weight="bold")
        ax[i].legend(loc="upper left", fontsize=9); ax[i].grid(alpha=.25, which="both")
        ax[i].set_ylabel("Equity OOS, netta 10bps (log)")
    fig.suptitle("Attention cross-asset — curva AGGREGATA sui semi, banda = escursione, contro MWG",
                 fontsize=13, y=1.01)
    fig.tight_layout(); png = out/"intero_full.png"; fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close(fig)
    (out/"tre1_diag.json").write_text(json.dumps(DIAG, indent=2))
    print("\n[HB] ========== DIAGNOSI COLLASSO ==========", flush=True)
    for tag in sorted(set(d["tag"] for d in DIAG)):
        for arm in ARMS:
            dd = [d for d in DIAG if d["tag"] == tag and d.get("arm") == arm]
            if not dd: continue
            print(f"[HB] {tag} [{arm:<4}]: soft_eff_k medio {np.mean([d['eff_k'] for d in dd]):5.1f} "
                  f"su {np.mean([d['n_univ'] for d in dd]):.0f} | deriva "
                  f"{dd[0]['eff_k']:.1f} -> {dd[-1]['eff_k']:.1f} | "
                  f"score_sd {np.mean([d['score_sd'] for d in dd]):.4f}", flush=True)
    def _js(o):                        # dump di comodo: mai far fallire la corsa per questo
        if isinstance(o, np.ndarray):  return o.tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        print(f"[HB] json: coercito {type(o).__name__}", flush=True); return str(o)
    (out/"intero_result.json").write_text(json.dumps(
        {k: {a: b for a, b in v.items() if not a.startswith("_")}   # _R e _RA hanno array
         for k, v in ALL.items()}, indent=2, default=_js))
    return {"ok": True}


if __name__ == "__main__":
    fixtopk()


@app.function(volumes={"/data/quant": quant_vol}, cpu=4.0, memory=6144, timeout=1800)
def rand_floor() -> dict:
    """PAVIMENTO CASUALE. Nessun addestramento: riusa i punteggi GIA' PAGATI su volume e
       ci aggiunge 3 repliche casuali, dentro lo stesso libro, stesse date, stesso top-5,
       stessi costi. Serve a sapere se 0.465 sia sopra o sotto il caso."""
    import matplotlib; matplotlib.use("Agg")
    import pickle as _pk, numpy as _np
    from pathlib import Path as _P
    pre = {}
    # SOLO il seme 0: A_glu#s1/#s2 hanno solo i fold 0-2 e farebbero collassare
    # l'intersezione delle date (che il bootstrap appaiato esige) a 531 giorni.
    for _f in ("sc_A_curve_1.pkl", "sc_A_glu_1.pkl", "sc_A_isab_1.pkl"):
        try:
            for _k, _v in _pk.loads((_P(OUT_DIR)/_f).read_bytes()).items():
                # A_curve ha TUTTI e tre i semi sul campione intero; A_glu/A_isab solo s0
                if _k.endswith("#s0") or (_k.startswith("A_curve") and len(_v) > 2000):
                    pre[_k] = _v
        except Exception as _e: print(f"[HB] salto {_f}: {_e}", flush=True)
    print(f"[HB] riusati dal volume, senza riaddestrare: {sorted(pre)}", flush=True)
    _k0 = sorted(pre)[0]
    _rg = _np.random.default_rng(12345)
    for _sx in range(3):
        pre[f"A_rand#s{_sx}"] = {_d: _rg.random(len(_v)) for _d, _v in pre[_k0].items()}
    o = _core(PRELOAD=pre)
    quant_vol.commit()
    return o


@app.function(timeout=300)
def probe() -> str:
    import hashlib, pathlib
    src = pathlib.Path("/root/claude_code_feat.py").read_text()
    ln = [l.strip() for l in src.split("\n") if "h_ = m.tokens" in l]
    return f"md5={hashlib.md5(src.encode()).hexdigest()[:12]} righe={len(src.splitlines())} | {ln}"


@app.function(volumes={"/data/quant": quant_vol}, cpu=2.0, memory=6144, gpu="T4", timeout=7200)
def run_fold_gpu(job) -> dict:
    import matplotlib; matplotlib.use("Agg")
    return _core(SEL_ARM=job[0], SEL_FOLD=job[1], SEED_IX=job[2] if len(job) > 2 else 0)


@app.function(volumes={"/data/quant": quant_vol}, cpu=4.0, memory=6144, timeout=7200)
def run_fold(job) -> dict:
    """Un container = un (braccio, fold). Indipendente da tutti gli altri."""
    import matplotlib; matplotlib.use("Agg")
    return _core(SEL_ARM=job[0], SEL_FOLD=job[1], SEED_IX=job[2] if len(job) > 2 else 0)


@app.function(volumes={"/data/quant": quant_vol}, cpu=2.0, memory=24576, timeout=21600)
def driver() -> dict:
    import numpy as _np, time as _t
    SEEDSETS_RUN = (0,)                # UN set (=5 modelli in media) per stare nei 20 min:
    jobs = [(a, f, sx) for a in ARMS for f in range(FOLD_FROM, N_FOLDS)   # gli altri set si
                       for sx in SEEDSETS_RUN]           # aggiungono dopo per UNIONE
    print(f"[HB] fan-out: {len(jobs)} container "
          f"({len(ARMS)} bracci x fold {FOLD_FROM}..{N_FOLDS-1} x {len(SEEDSETS)} set di semi)", flush=True)
    t0 = _t.time()
    # MISURATO su questo fold: A_curve (batch pieno) rende 7.3x su T4 ed e' anche piu'
    # economico; A_base (mini-batch) rende solo 2.4x, sotto la soglia di pareggio 3.1x,
    # quindi resta su CPU. Ogni braccio va dove conviene DAVVERO, non dove sembra.
    import threading as _th
    _js = {"gpu": [j for j in jobs if j[0] in GPU_ARMS],
           "cpu": [j for j in jobs if j[0] not in GPU_ARMS]}
    _out = {}
    def _go(fn, js, k): _out[k] = list(fn.map(js)) if js else []
    _t2 = [_th.Thread(target=_go, args=(run_fold_gpu, _js["gpu"], "gpu")),
           _th.Thread(target=_go, args=(run_fold,     _js["cpu"], "cpu"))]
    print(f"[HB] instradamento: {len(_js['gpu'])} su T4, {len(_js['cpu'])} su CPU", flush=True)
    for _x in _t2: _x.start()
    for _x in _t2: _x.join()
    res = _out.get("gpu", []) + _out.get("cpu", [])
    print(f"[HB] tutti i fold conclusi in {_t.time()-t0:.0f}s", flush=True)
    pre = {}
    for r in res:
        key = f"{r['arm']}#s{r['seed_ix']}"          # ogni replica ha il suo libro
        pre.setdefault(key, {})
        for k, v in r["S"].items():
            pre[key][int(k)] = _np.asarray(v, dtype=_np.float64)
    import pickle as _pk
    # UNIONE: i fold 0-2 stanno gia' sul disco, i 3-15 arrivano da questa corsa.
    # Il nuovo vince sui duplicati, ma non ce ne sono: le date sono disgiunte.
    _keep = ("A_curve", "A_glu", "A_isab")
    for _f in ("scores.pkl", "sc_A_curve_1.pkl", "sc_A_glu_1.pkl", "sc_A_isab_1.pkl"):
        try:
            for _k, _v in _pk.loads((Path(OUT_DIR)/_f).read_bytes()).items():
                if not _k.startswith(_keep): continue
                _m = dict(_v); _m.update(pre.get(_k, {})); pre[_k] = _m
        except Exception as _e: print(f"[HB] salto {_f}: {_e}", flush=True)
    print("[HB] dopo l'unione: " + " | ".join(f"{k}={len(v)} date"
          for k, v in sorted(pre.items())), flush=True)
    print(f"[HB] riusati dal volume senza riaddestrare: "
          f"{sorted(k for k in pre if k.startswith(_keep))}", flush=True)
    # PAVIMENTO CASUALE: punteggi casuali dentro lo STESSO libro, stesse date, stesso
    # top-5, stessi costi.
    _k0 = sorted(pre)[0]
    _rg = _np.random.default_rng(12345)
    for _sx in range(3):
        pre[f"A_rand#s{_sx}"] = {_d: _rg.random(len(_v)) for _d, _v in pre[_k0].items()}
    print("[HB] " + " | ".join(f"{k}={len(v)}" for k, v in sorted(pre.items())), flush=True)
    alld = [d for r in res for d in r.get("diag", [])]
    print(f"[HB] diagnostiche raccolte: {len(alld)}", flush=True)
    _by = {}                            # un file per BRACCIO con TUTTI i suoi semi:
    for _k, _v in pre.items():          # prima ogni seme sovrascriveva il precedente e
        _by.setdefault(_k.split(chr(35))[0], {})[_k] = _v      # ne sopravviveva uno solo
    for _a, _dd in _by.items():        # UNISCE col file esistente invece di sovrascriverlo
        _fp = Path(OUT_DIR)/f"sc_{_a}_{CFG[0][1]}.pkl"
        try:
            _old = _pk.loads(_fp.read_bytes())
            for _k2, _v2 in _old.items():
                _m2 = dict(_v2); _m2.update(_dd.get(_k2, {})); _dd[_k2] = _m2
        except Exception: pass
        _fp.write_bytes(_pk.dumps(_dd))
    (Path(OUT_DIR)/"scores_win.pkl").write_bytes(_pk.dumps(pre))  # NON sovrascrive la cache
    print(f"[HB] punteggi salvati: {len(pre)} serie", flush=True)
    o = _core(PRELOAD=pre)
    (Path(OUT_DIR)/"diag_all.json").write_text(json.dumps(alld))
    quant_vol.commit()
    return o
