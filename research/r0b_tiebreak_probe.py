"""R0b: is the plain-shuffle null inflation a TIE-BREAKING artefact of the judged metric?

Feeds degenerate scores through the HOUSE metric functions on fold 24's real
cross-sections. If a constant score reproduces the inflated null tail-IC, the
anomaly is a metric bug, not leakage.
"""
import numpy as np, pandas as pd
from nfn.data import load_pack
from btcb.model import make_expanding_folds
from btcb.phase4v2 import per_date_tail_metrics

pack = load_pack("/tmp/p7edata/pack.npz")
dates = pd.DatetimeIndex(pd.to_datetime(pack.dates, utc=True))
folds = make_expanding_folds(pd.DatetimeIndex(sorted(set(dates))), horizon=14)
F = {int(f.fold_id): f for f in folds}

def frame_for(fold_id, score_fn, seed=0):
    f = F[fold_id]
    rows=[]
    rng=np.random.default_rng(seed)
    for di in range(len(pack.starts)):
        d = dates[di]
        if not (d >= pd.Timestamp(f.val_start) and d <= pd.Timestamp(f.val_end)): continue
        a,b = int(pack.starts[di]), int(pack.ends[di])
        ids = pack.ids[a:b].astype(int); ex = pack.excess[a:b].astype(float)
        sc = score_fn(len(ids), ids, rng)
        for i in range(len(ids)):
            rows.append((d, int(ids[i]), float(sc[i]), float(ex[i])))
    df = pd.DataFrame(rows, columns=["date","id","score","excess_h14"])
    return df.sort_values(["date","id"]).reset_index(drop=True)   # house row order

SCORES = {
 "constant (all ties)"      : lambda n,ids,rng: np.zeros(n),
 "two-level step (heavy ties)": lambda n,ids,rng: (np.arange(n) < n//2).astype(float),
 "random continuous"        : lambda n,ids,rng: rng.standard_normal(n),
 "id ascending (proxy age)" : lambda n,ids,rng: -ids.astype(float),
 "id descending"            : lambda n,ids,rng:  ids.astype(float),
}
print(f"{'fold':>5}  {'score':<28} {'tail_ic_top':>12} {'overlap':>9} {'rankic':>9} {'n':>5}")
for fold_id in (24, 21, 15, 5):
    for nm, fn in SCORES.items():
        df = frame_for(fold_id, fn)
        if df.empty: continue
        m = per_date_tail_metrics(df, "score")
        print(f"{fold_id:>5}  {nm:<28} {m.get('tail_ic_top',float('nan')):>12.4f} "
              f"{m.get('overlap',float('nan')):>9.4f} {m.get('rankic',float('nan')):>9.4f} {m.get('n_dates',0):>5}")
    print()
print("REFERENCE — published null means (models trained on shuffled labels):")
print("  fold 24: plain-shuffle 0.2313 (P4v2) | vol-matched 0.3482 (7.e) / 0.4086 (7.c)")
print("  fold 21: plain-shuffle 0.1828 (P4v2) | vol-matched 0.1592 (7.e) / 0.2870 (7.c)")
print("  fold 15: plain-shuffle 0.0280 (P4v2) | vol-matched 0.1272 (7.e) / 0.1239 (7.c)")
print("  fold  5: plain-shuffle -0.0111(P4v2) | vol-matched -0.0029(7.e) / -0.0352 (7.c)")
