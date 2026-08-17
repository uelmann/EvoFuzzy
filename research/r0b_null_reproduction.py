"""R0b proper: retrain a plain-shuffle null cell on fold 24 and measure the tie structure.

Only change tested: how ties in the null's predictions are resolved.
Nothing about the model, the shuffle or the metric definition is altered.
"""
import numpy as np, pandas as pd, lightgbm as lgb
from nfn.data import load_pack
from btcb.model import make_expanding_folds
from btcb.phase4v2 import per_date_tail_metrics

pack = load_pack("/tmp/p7edata/pack.npz")
dates = pd.DatetimeIndex(pd.to_datetime(pack.dates, utc=True))
folds = {int(f.fold_id): f for f in make_expanding_folds(pd.DatetimeIndex(sorted(set(dates))), horizon=14)}

def rows_between(t0, t1):
    out=[]
    for di in range(len(pack.starts)):
        if dates[di] >= pd.Timestamp(t0) and dates[di] <= pd.Timestamp(t1):
            out.append(np.arange(int(pack.starts[di]), int(pack.ends[di])))
    return np.concatenate(out) if out else np.array([],dtype=int)

def run(fold_id, shuffle_seed, plain=True):
    f=folds[fold_id]
    tr = rows_between(f.train_start, f.train_end)
    va = rows_between(f.val_start, f.val_end)
    # inner holdout = last 90 calendar days of train (Phase 2/4 convention)
    cut = pd.Timestamp(f.train_end) - pd.Timedelta(days=90)
    d_tr = dates[pack.date_id[tr]]
    itr = tr[d_tr <= cut]; iho = tr[d_tr > cut]
    y = pack.y_top.astype(float).copy()
    rng = np.random.default_rng(shuffle_seed)
    for idx in (itr, iho):                      # joint within-date permutation
        dd = pack.date_id[idx]
        for u in np.unique(dd):
            loc = idx[dd==u]
            if len(loc)>1: y[loc] = y[loc][rng.permutation(len(loc))]
    ds = lgb.Dataset(pack.z[itr], label=y[itr], free_raw_data=False)
    dv = lgb.Dataset(pack.z[iho], label=y[iho], reference=ds, free_raw_data=False)
    params=dict(objective="binary", metric="auc", num_leaves=31, learning_rate=0.03,
                min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, verbosity=-1, seed=42+fold_id,
                deterministic=True, force_row_wise=True, num_threads=4)
    bst = lgb.train(params, ds, num_boost_round=3000, valid_sets=[dv],
                    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    bi = int(bst.best_iteration or 0) or 3000
    p = bst.predict(pack.z[va], num_iteration=bi)
    df = pd.DataFrame({"date": dates[pack.date_id[va]], "id": pack.ids[va].astype(int),
                       "score": p, "excess_h14": pack.excess[va].astype(float)})
    df = df.sort_values(["date","id"]).reset_index(drop=True)
    # tie structure
    uniq = df.groupby("date")["score"].nunique(); nper = df.groupby("date")["score"].size()
    tie_frac = float(1 - (uniq/nper).mean())
    m_asis = per_date_tail_metrics(df, "score")
    # identical metric, ties resolved at random instead of by row order
    d2 = df.copy()
    d2["score"] = d2["score"] + np.random.default_rng(7).standard_normal(len(d2))*1e-12
    d2 = d2.sample(frac=1.0, random_state=3).sort_values("date", kind="mergesort").reset_index(drop=True)
    m_rand = per_date_tail_metrics(d2, "score")
    return bi, tie_frac, m_asis, m_rand

print(f"{'fold':>5} {'seed':>5} {'best_it':>8} {'tied%':>7} | {'tailIC asis':>12} {'ov asis':>8} | {'tailIC rand':>12} {'ov rand':>8}")
agg={}
for fid in (24,21,15,5):
    A=[];B=[];OA=[];OB=[]
    for ss in (101,102,103,104,105):
        bi,tf,ma,mr = run(fid, ss)
        A.append(ma["tail_ic_top"]); OA.append(ma["overlap"])
        B.append(mr["tail_ic_top"]); OB.append(mr["overlap"])
        print(f"{fid:>5} {ss:>5} {bi:>8} {100*tf:>6.1f}% | {ma['tail_ic_top']:>12.4f} {ma['overlap']:>8.4f} | {mr['tail_ic_top']:>12.4f} {mr['overlap']:>8.4f}")
    agg[fid]=(np.mean(A),np.mean(OA),np.mean(B),np.mean(OB))
    print(f"{fid:>5} {'MEAN':>5} {'':>8} {'':>7} | {np.mean(A):>12.4f} {np.mean(OA):>8.4f} | {np.mean(B):>12.4f} {np.mean(OB):>8.4f}\n")
print("PUBLISHED plain-shuffle null means (P4v2): f24=0.2313 f21=0.1828 f15=0.0280 f5=-0.0111")
print("\nR0b KILL CRITERION: fold-24 null mean must fall below +0.05 for the artefact to be confirmed.")
for fid in (24,21,15,5):
    a,oa,b,ob = agg[fid]
    print(f"  fold {fid}: as-coded {a:+.4f} -> random-tiebreak {b:+.4f}   (overlap {oa:.4f} -> {ob:.4f})")
