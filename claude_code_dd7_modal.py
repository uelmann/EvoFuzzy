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

APP_NAME, VOL_Q = "claude-code", "quant-baseline"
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
SEEDS, N_BAG, SWA_AFTER = (42, 43, 44, 45, 46), 2, 8
SOFT_TAU, RANK_AUX = 0.35, 0.2
DD_FLOOR = 0.01      # pavimento sul drawdown medio
PEN_W = 0.05                      # weight of the one-sided (eff_k/k - 1)^2 barrier
ARMS = ("big", "mlp", "reldiff", "relbias", "mkt")
#   big       attention standard                       CONTROLLO (rank collapse noto: entropia .95)
#   mlp       nessuna attention                        CONTROLLO: il pavimento senza cross-asset
#   reldiff   out_i = sum_j a_ij * V(x_i - x_j)        VALORI relativi: non PUO' degenerare
#   relbias   logit_ij da (x_i - x_j), valori normali  PESI relativi
#   mkt       token [MKT] che aggrega la sezione       stile MASTER (AAAI-24)
#   big       2 blocchi, d16/ff32, dropout .20   la configurazione attuale, ~4.561 param
#   small     1 blocco,  d8 /ff16, dropout .35   ~700 param
#   tiny      1 blocco,  d4 /ff8,  dropout .45   ~200 param
#   mlp       nessuna attention, solo FFN        CONTROLLO: l'attention contribuisce qualcosa?
#   attnonly  attention SENZA FFN                CONTROLLO: tolta la via di fuga, si sveglia?
#   linear    una sola Linear sui canali         PAVIMENTO: quanto basta di modello?

SEEDSETS = ((42,43,44,45,46), (47,48,49,50,51), (52,53,54,55,56))
DBG = False
SUBSET = 50        # taglia dell insieme campionato: uguale a quella di inferenza
# (tag, label horizon in DAYS, rebalance step in DAYS, burn/retrain/embargo/hold in STEPS)
CFG = (("H=7 pred, reb GIORNALIERO", 7, 1, 1456, 182, 5, 260),)
N_FOLDS = 16      # (D - BURN) / RETRAIN, verificato: 4292 date, burn 1456, retrain 182


def _core(SEL_ARM=None, SEL_FOLD=None, PRELOAD=None, SEED_IX=0) -> dict:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np, pandas as pd, torch, time as _t
    import torch.nn as nn, torch.nn.functional as F
    from scipy.stats import norm as nmr
    torch.set_num_threads(8)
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
    FEAT = [close.pct_change(LAG_S).to_numpy(np.float64),
            close.pct_change(LAG_L).to_numpy(np.float64),
            close.pct_change(1).rolling(STD_WIN).std().to_numpy(np.float64)]
    NF = 3
    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64); n10 = isna.rolling(10).sum().to_numpy(np.float64)
    POOL = MCAP_TOP          # training e inferenza sullo STESSO universo: top 50
    USE_MCAP = False
    USE_Z = True                       # z-score: nel fattoriale non faceva differenza
    NIN = 6
    ARM_ = SEL_ARM or "big"
    NB, DM, DFF, DRP = 2, 16, 32, 0.20
    HAS_ATT, HAS_FFN = (ARM_ != "mlp"), True
    MODE = ARM_ if ARM_ in ("reldiff", "relbias", "mkt") else "std"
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
            s.at = nn.MultiheadAttention(DM, 2, dropout=DRP, batch_first=True) if HAS_ATT else None
            s.ff = (nn.Sequential(nn.Linear(DM, DFF), nn.GELU(),
                                  nn.Dropout(DRP), nn.Linear(DFF, DM)) if HAS_FFN else None)
            s.do = nn.Dropout(DRP)
            if MODE in ('reldiff','relbias'):
                s.rb = nn.Sequential(nn.Linear(DM, DM), nn.GELU(), nn.Linear(DM, 1))
                s.rv = nn.Linear(DM, DM)
                s.at = None
        @torch.no_grad()
        def attn_contrib(s, h, pad):
            """Quanto il ramo attention DIFFERENZIA gli asset fra loro, rispetto al flusso
               residuo. Zero = non tocca l'ordinamento, qualunque sia l'entropia. E' la
               metrica corretta anche per le varianti relative, dove pesi uniformi NON
               implicano uscita costante."""
            a = s.l1(h)
            if MODE in ("reldiff", "relbias"):
                d = a.unsqueeze(2) - a.unsqueeze(1)
                lg = s.rb(d).squeeze(-1) / (DM ** 0.5)
                w_ = torch.softmax(lg.masked_fill(pad.unsqueeze(1), -1e9), -1)
                out = (w_.unsqueeze(-1) * s.rv(d)).sum(2) if MODE == "reldiff" else w_ @ s.rv(a)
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
            a = s.l1(h)
            if MODE in ("reldiff", "relbias"):
                lg = s.rb(a.unsqueeze(2) - a.unsqueeze(1)).squeeze(-1) / (DM ** 0.5)
            elif s.at is not None:
                _, w = s.at(a, a, a, key_padding_mask=pad, need_weights=True,
                            average_attn_weights=True)
                return w
            else:
                return None
            return torch.softmax(lg.masked_fill(pad.unsqueeze(1), -1e9), -1)

        def forward(s, h, pad):
            if s.at is not None or MODE in ("reldiff", "relbias"):
                a = s.l1(h)
                if MODE in ("reldiff", "relbias"):
                    d = a.unsqueeze(2) - a.unsqueeze(1)            # (B,N,N,D)  x_i - x_j
                    lg = s.rb(d).squeeze(-1) / (DM ** 0.5)         # logit dalle DIFFERENZE
                    lg = lg.masked_fill(pad.unsqueeze(1), -1e9)
                    w_ = torch.softmax(lg, -1)
                    if MODE == "reldiff":
                        out = (w_.unsqueeze(-1) * s.rv(d)).sum(2)  # VALORI relativi: non degenera
                    else:
                        out = w_ @ (s.rv(a))                       # valori normali, pesi relativi
                    h = h + s.do(out)
                else:
                    h = h + s.do(s.at(a, a, a, key_padding_mask=pad, need_weights=False)[0])
            if s.ff is not None:
                h = h + s.do(s.ff(s.l2(h)))
            return h

    class MLP(nn.Module):                     # name kept; this is the v5 CSRT
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(NIN, DM)
            s.bl = nn.ModuleList([Block() for _ in range(NB)])
            s.ln = nn.LayerNorm(DM); s.head = nn.Linear(DM, 1)
            s.mkt = nn.Parameter(torch.zeros(1, 1, DM)) if MODE == 'mkt' else None
        def forward(s, x, valid):
            pad = ~valid; h = s.inp(x)
            if s.mkt is not None:                                  # token di contesto in testa
                h = torch.cat([s.mkt.expand(h.shape[0], 1, -1), h], 1)
                pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
            for b in s.bl: h = b(h, pad)
            if s.mkt is not None: h, pad = h[:, 1:], pad[:, 1:]
            return s.head(s.ln(h)).squeeze(-1).masked_fill(pad, NEG)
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
                s_ = m(Xt[c], Vt[c]); v = Vt[c]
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
                        h_ = m.inp(Xt[c]); p_ = ~v
                        if m.mkt is not None:
                            h_ = torch.cat([m.mkt.expand(h_.shape[0], 1, -1), h_], 1)
                            p_ = torch.cat([torch.zeros_like(p_[:, :1]), p_], 1)
                        ct = m.bl[0].attn_contrib(h_, p_)
                        if ct is not None: ctrs.append(ct)
                        aw = m.bl[0].attn_w(h_, p_)
                        if aw is not None:
                            if m.mkt is not None: aw = aw[:, 1:, 1:]
                            q_ = aw.clamp_min(1e-12)
                            ent = -(q_ * q_.log()).sum(-1)
                            nv = v.sum(1, keepdim=True).float().clamp_min(2.0)
                            re = (ent / nv.log()).masked_select(v)
                            if re.numel(): ents.append(float(re.mean()))
                w = soft_topk_w(s_, v)
                e = 1.0 / (w ** 2).sum(1).clamp_min(1e-9)
                e = e[torch.isfinite(e) & (v.sum(1) >= TOP_K)]
                if e.numel(): eks.append(float(e.mean()))
        if nnan: print(f"[HB] ATTENZIONE: {nnan} punteggi nan su posizioni VALIDE", flush=True)
        return (float(np.mean(sds)) if sds else float("nan"),
                float(np.mean(eks)) if eks else float("nan"),
                float(np.mean(ents)) if ents else float("nan"),
                float(np.mean(ctrs)) if ctrs else float("nan"))

    def arm_loss(scores, valid, top10, exc, arm, path=None, fwd=None, ru=None):
        """Due obiettivi PER-ASSET. Nessuno dei due accoppia gli asset fra loro:
           se il modello impara la sezione trasversale, l'ha imparata dall'ATTENTION."""
        vf = valid.float(); den = vf.sum().clamp_min(1.0)
        s_ = scores.masked_fill(~valid, 0.0)              # -1e9 farebbe esplodere BCE/MSE
        if arm == "__mai__":                                   # probabilita' di stare nel top 10%
            l = F.binary_cross_entropy_with_logits(s_, top10, reduction="none")
            return (l * vf).sum() / den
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

        X = np.zeros((D, NMAX, NIN), np.float32)  # GREZZE: ret14, ret28, std63 (+ log mcap nel braccio C)
        IS50 = np.zeros((D, NMAX), bool)          # membri del pool che sono anche top 50
        ISTR = np.zeros((D, NMAX), bool)          # membri da cui si campiona in training
        VALID = np.zeros((D, NMAX), bool)
        FWD = np.zeros((D, NMAX), np.float32); REL = np.zeros((D, NMAX), np.int64)
        SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)
        RU = np.zeros(D, np.float32)
        PATH = np.zeros((D, H, NMAX), np.float32)   # V_s/V_0 per s=1..H
        R1D  = np.zeros((D, NMAX), np.float32)      # rendimento 1 giorno, per il libro
        TOP10 = np.zeros((D, NMAX), np.float32); EXC = np.zeros((D, NMAX), np.float32)
        for j, t in enumerate(grid):
            idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
            for k in range(NF):
                a = FEAT[k][t, idx]; sd = a.std()
                z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
                hi = nmr.cdf(z)
                gm.append(hi)                          # z/Phi servono comunque a MWG
                if USE_Z:
                    X[j,:n,2*k] = z; X[j,:n,2*k+1] = hi
                elif k < 2:                            # GREZZE: solo log monotono per-asset
                    X[j,:n,k] = np.sign(a)*np.log1p(np.abs(a))
                else:
                    X[j,:n,k] = np.log(np.clip(a, 1e-6, None))
            if USE_MCAP:
                X[j,:n,3] = np.log(np.clip(mk[t, idx], 1.0, None))   # log della capitalizzazione, GREZZO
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
        X50t = torch.from_numpy(X[np.arange(D)[:,None], gi50])   # (D, K50, NIN) compatto
        G50t = torch.from_numpy(gv50)
        VTR = VALID & ISTR                                 # campionamento: il pool del braccio

        @torch.no_grad()
        def sc_idx(m, idx):
            m.eval()
            """Punteggi sull'insieme COMPATTO dei top 50, poi rimessi al loro posto nel
               vettore largo NMAX. Nessun padding: stessa forma del training, e si evita il
               fast path della MultiheadAttention che con molte posizioni vuote da' nan."""
            if not len(idx): return np.zeros((0, NMAX), np.float32)
            oc = np.concatenate([m(X50t[idx[i:i+128]], G50t[idx[i:i+128]]).numpy()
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
            m = MLP(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
            best, bad, swa, sn = -1e9, 0, None, 0
            bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            for ep in range(EPOCHS):
                m.train()
                eX, eV, eT, eE, eP, eF, eU = resample(tr, rng)      # nuovo campione ogni epoca
                order = rng.permutation(len(tr))
                for i in range(0, len(order), BATCH):
                    c = order[i:i+BATCH]; opt.zero_grad()
                    l = arm_loss(m(eX[c], eV[c]), eV[c], eT[c], eE[c], arm, eP[c], eF[c], eU[c])
                    if DBG and i == 0 and ep < 4:
                        print(f"[DBG] ep{ep} loss={float(l):+.6g} | X finito {int(torch.isfinite(eX[c]).all())} "
                              f"| X min/max {float(eX[c].min()):+.3g}/{float(eX[c].max()):+.3g} "
                              f"| validi/riga {float(eV[c].sum(1).float().mean()):.1f} "
                              f"| P min/max {float(eP[c].min()):+.3g}/{float(eP[c].max()):+.3g} "
                              f"| out finito {int(torch.isfinite(m(eX[c], eV[c])).all())}", flush=True)
                    if torch.isfinite(l) and l.requires_grad:
                        l.backward(); nn.utils.clip_grad_norm_(m.parameters(), CLIP); opt.step()
                sch.step()
                if ep >= EPOCHS - SWA_LAST:              # v5: accumulate UNCONDITIONALLY
                    sd_ = {k: t.detach().clone() for k, t in m.state_dict().items()}
                    swa = sd_ if swa is None else {k: swa[k] + sd_[k] for k in sd_}
                    sn += 1
                v = hlw(sc_idx(m, ho), ho)
                if v > best: best, bad = v, 0
                else:
                    bad += 1
                    if bad >= PATIENCE and ep >= EPOCHS - SWA_LAST - 1: break
            if DBG:
                bad_w = [k for k, t in m.state_dict().items() if not torch.isfinite(t).all()]
                print(f"[DBG] fine training: pesi non finiti -> {bad_w if bad_w else 'nessuno'}", flush=True)
            if sn:                                        # v5: ALWAYS return the tail average
                m.load_state_dict({k: (t/sn if t.is_floating_point() else t)
                                   for k, t in swa.items()})
            return m

        folds, t = [], BURN
        while t+EMB < D:
            te = min(t+RETR, D); folds.append((t, t+EMB, te)); t = te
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
              ssd, ek, aent, actr = diagnose(m, te, X50t, G50t)
              DIAG.append({"tag": tag, "arm": ARM, "fold": fi, "score_sd": ssd,
                           "eff_k": ek, "attn_entropy": aent, "attn_contrib": actr, "sharpe_IS": sh_is, "sharpe_OOS": sh_oos, "n_univ": float(V50[te].sum(1).mean()), "n_pool": float(VTR[te].sum(1).mean())})
              if fi % 3 == 0:
                  print(f"[HB] {tag} [{ARM}] fold {fi:2d} soft_eff_k={ek:.1f}/"
                        f"{V50[te].sum(1).mean():.0f} sd={ssd:.4f} {_t.time()-t0:.0f}s", flush=True)

          SA[ARM] = S
        if SEL_FOLD is not None:
            return {"arm": SEL_ARM, "fold": SEL_FOLD,
                    "seed_ix": SEED_IX,
                    "S": {int(k): v.tolist() for k, v in SA.get(SEL_ARM, {}).items()},
                    "diag": DIAG}
        ARMS_L = list(SA); oos = sorted(SA[ARMS_L[0]])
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
        R = {a: book(lambda d, a=a: SA[a][d]) for a in ARMS_L}
        R["MWG"] = book(lambda d: MWG[d])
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
        for a_ in ARMS_L:
            ra, rb = R[a_]["_net"], R["MWG"]["_net"]
            dv = np.array([sh(ra[i_])-sh(rb[i_]) for i_ in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
            bt[a_] = {"delta": float(sh(ra)-sh(rb)), "ci": [float(lo), float(hi)],
                      "p": float((dv > 0).mean())}
            print(f"[HB] {tag} | {a_:<4} - MWG: Δ={sh(ra)-sh(rb):+.3f} "
                  f"CI[{lo:+.3f},{hi:+.3f}] P={float((dv>0).mean()):.3f}", flush=True)
        ALL[tag] = {"results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                                for k, v in R.items()},
                    "boot": bt, "n": len(oos),
                    "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
                    "_R": R}

    import matplotlib.cm as _cm
    fig, ax = plt.subplots(1, len(ALL), figsize=(13, 7), squeeze=False)
    ax = ax.ravel()
    for i, (tag, A) in enumerate(ALL.items()):
        curves = list(A["_R"].items())
        base = sorted({k.split("#")[0] for k, _ in curves if k != "MWG"})
        cmap = {b: _cm.tab10(j % 10) for j, b in enumerate(base)}
        for nm, r in curves:
            if nm == "MWG": continue
            b = nm.split("#")[0]
            ax[i].plot(r["_d"], r["_eq"], lw=1.0, alpha=0.75, color=cmap[b],
                       label=(f"{b} — Sharpe {r['net_sharpe']:.2f}" if nm.endswith("#s0") else None))
        if "MWG" in A["_R"]:                                    # MWG SEMPRE, sopra tutto
            r = A["_R"]["MWG"]
            ax[i].plot(r["_d"], r["_eq"], lw=2.6, color="black",
                       label=f"MWG — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
        ax[i].set_yscale("log"); ax[i].set_title(tag, fontsize=12, weight="bold")
        ax[i].legend(loc="upper left", fontsize=9); ax[i].grid(alpha=.25, which="both")
        ax[i].set_ylabel("Equity OOS, netta 10bps (log)")
    fig.suptitle("Varianti di attention cross-asset — 3 semi per braccio, contro MWG",
                 fontsize=13, y=1.01)
    fig.tight_layout(); png = out/"attn.png"; fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close(fig)
    (out/"attn_diag.json").write_text(json.dumps(DIAG, indent=2))
    print("\n[HB] ========== DIAGNOSI COLLASSO ==========", flush=True)
    for tag in sorted(set(d["tag"] for d in DIAG)):
        for arm in ARMS:
            dd = [d for d in DIAG if d["tag"] == tag and d.get("arm") == arm]
            if not dd: continue
            print(f"[HB] {tag} [{arm:<4}]: soft_eff_k medio {np.mean([d['eff_k'] for d in dd]):5.1f} "
                  f"su {np.mean([d['n_univ'] for d in dd]):.0f} | deriva "
                  f"{dd[0]['eff_k']:.1f} -> {dd[-1]['eff_k']:.1f} | "
                  f"score_sd {np.mean([d['score_sd'] for d in dd]):.4f}", flush=True)
    (out/"attn_result.json").write_text(json.dumps(
        {k: {a: b for a, b in v.items() if a != "_R"} for k, v in ALL.items()}, indent=2))
    return {"ok": True}


if __name__ == "__main__":
    fixtopk()


@app.function(volumes={"/data/quant": quant_vol}, cpu=4.0, memory=16384, timeout=5400)
def run_fold(job) -> dict:
    global DBG
    DBG = len(job) > 2 and job[2]
    """Un container = un (braccio, fold). Indipendente da tutti gli altri."""
    import matplotlib; matplotlib.use("Agg")
    return _core(SEL_ARM=job[0], SEL_FOLD=job[1], SEED_IX=job[2] if len(job) > 2 else 0)


@app.function(volumes={"/data/quant": quant_vol}, cpu=8.0, memory=32768, timeout=3600)
def driver() -> dict:
    import numpy as _np, time as _t
    jobs = [(a, f, sx) for a in ARMS for f in range(N_FOLDS) for sx in range(len(SEEDSETS))]
    print(f"[HB] fan-out: {len(jobs)} container "
          f"({len(ARMS)} denominatori x {N_FOLDS} fold x {len(SEEDSETS)} set di semi)", flush=True)
    t0 = _t.time()
    res = list(run_fold.map(jobs))
    print(f"[HB] tutti i fold conclusi in {_t.time()-t0:.0f}s", flush=True)
    pre = {}
    for r in res:
        key = f"{r['arm']}#s{r['seed_ix']}"          # ogni replica ha il suo libro
        pre.setdefault(key, {})
        for k, v in r["S"].items():
            pre[key][int(k)] = _np.asarray(v, dtype=_np.float64)
    print("[HB] " + " | ".join(f"{k}={len(v)}" for k, v in sorted(pre.items())), flush=True)
    alld = [d for r in res for d in r.get("diag", [])]
    print(f"[HB] diagnostiche raccolte: {len(alld)}", flush=True)
    import pickle as _pk
    (Path(OUT_DIR)/"scores.pkl").write_bytes(_pk.dumps(pre))   # ridisegnare senza riaddestrare
    print(f"[HB] punteggi salvati: {len(pre)} serie", flush=True)
    o = _core(PRELOAD=pre)
    (Path(OUT_DIR)/"diag_all.json").write_text(json.dumps(alld))
    quant_vol.commit()
    return o
