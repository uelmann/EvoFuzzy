"""Integrity and architecture tests. Synthetic data only — no panel, no lookahead, no survivorship."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import torch

from csrank.config import config_path_for_step, load_config
from csrank.data import assert_folds_no_overlap, build_pit_universe, make_n_folds
from csrank.features import features_for_id
from csrank.loss import soft_spearman_loss
from csrank.model import ContextAwareRanker, build_model


def _synth_ohlcv(n_days=120, seed=0, scale=100.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D", tz="UTC").normalize()
    r = rng.normal(0, 0.02, size=n_days)
    close = scale * np.exp(np.cumsum(r))
    high = close * (1.0 + rng.uniform(0.0, 0.03, size=n_days))
    low = close * (1.0 - rng.uniform(0.0, 0.03, size=n_days))
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.uniform(1e6, 5e6, size=n_days)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "dv": vol,
            "mcap": close * 1e6,
        }
    )


def test_no_lookahead_features():
    df = _synth_ohlcv(150, seed=1)
    df["id"] = 1
    df["symbol"] = "AAA"
    t = pd.Timestamp("2020-03-01", tz="UTC").normalize()
    drop = ["id", "symbol", "close", "dv", "mcap", "yz_vol_for_null"]
    feat_cut = features_for_id(df[df["date"] <= t])
    row_cut = feat_cut.loc[feat_cut["date"] == t].drop(columns=drop)
    feat_full = features_for_id(df)
    row_full = feat_full.loc[feat_full["date"] == t].drop(columns=drop)
    pd.testing.assert_frame_equal(
        row_cut.reset_index(drop=True),
        row_full.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )
    bad = df.copy()
    bad.loc[bad["date"] > t, ["open", "high", "low", "close", "dv", "mcap"]] = 1e12
    feat_bad = features_for_id(bad)
    row_bad = feat_bad.loc[feat_bad["date"] == t].drop(columns=drop)
    pd.testing.assert_frame_equal(
        row_cut.reset_index(drop=True),
        row_bad.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )


def test_no_survivorship_delisted_until_last_bar():
    dates = pd.date_range("2021-01-01", periods=200, freq="D", tz="UTC").normalize()
    rows = []
    for i in range(1, 61):
        start = 0 if i != 60 else 120
        end = 200 if i != 1 else 90
        for d in dates[start:end]:
            mcap = 1e11 if i in (1, 60) else 1e9 * (61 - i)
            dv = mcap * 0.01
            rows.append(
                {
                    "date": d,
                    "id": i,
                    "symbol": f"C{i:03d}",
                    "open": 1.0,
                    "high": 1.1,
                    "low": 0.9,
                    "close": 1.0,
                    "volume": dv,
                    "dv": dv,
                    "mcap": mcap,
                }
            )
    panel = pd.DataFrame(rows)
    pit, _, _ = build_pit_universe(panel, n=50, window=30)
    pit["date"] = pd.to_datetime(pit["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    mid_dead = pd.Timestamp("2021-02-15", tz="UTC").normalize()
    after_dead = pd.Timestamp("2021-05-01", tz="UTC").normalize()
    before_late = pd.Timestamp("2021-03-01", tz="UTC").normalize()
    after_late = pd.Timestamp("2021-06-15", tz="UTC").normalize()
    assert 1 in set(pit.loc[pit["date"] == mid_dead, "id"].astype(int)), "delisted name missing before last bar"
    assert 1 not in set(pit.loc[pit["date"] == after_dead, "id"].astype(int)), "delisted name survived after last bar"
    assert 60 not in set(pit.loc[pit["date"] == before_late, "id"].astype(int)), "late list appeared before listing"
    assert 60 in set(pit.loc[pit["date"] == after_late, "id"].astype(int)), "late list missing after listing"


def _rand_batch(B=3, N=20, L=60, F=7, n_pad=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, L, F, generator=g)
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[:, N - n_pad :] = False
    x = x.masked_fill(~valid.unsqueeze(-1).unsqueeze(-1), 0.0)
    return x, valid


def _equivariance(model, atol=1e-4):
    model.eval()
    x, valid = _rand_batch()
    perm = torch.randperm(x.size(1))
    with torch.no_grad():
        y = model(x, valid)
        y2 = model(x[:, perm], valid[:, perm])
    assert torch.allclose(y[:, perm], y2, atol=atol, rtol=1e-4), (
        f"max abs {(y[:, perm] - y2).abs().max().item():.3e}"
    )


def test_permutation_equivariance_attention():
    m = ContextAwareRanker(n_feat=7, d_model=32, n_heads=4, encoder="gru", stage2="attention", stage4=False, head="linear")
    m.assert_no_asset_identity()
    _equivariance(m)


def test_permutation_equivariance_context_and_rankglu():
    m = ContextAwareRanker(
        n_feat=7,
        d_model=32,
        n_heads=4,
        encoder="gru",
        stage2="attention",
        stage4=True,
        head="rankglu",
        context_k=4,
        rankglu_bottleneck=8,
    )
    m.assert_no_asset_identity()
    _equivariance(m, atol=1e-4)


def test_permutation_equivariance_zscore():
    m = ContextAwareRanker(n_feat=7, d_model=32, n_heads=4, encoder="gru", stage2="zscore", stage4=False, head="linear")
    _equivariance(m)


def test_mask_isolation_no_zero_impute():
    m = ContextAwareRanker(n_feat=7, d_model=32, n_heads=4, encoder="gru", stage2="attention", stage4=True, head="linear")
    m.eval()
    x, valid = _rand_batch(n_pad=5, seed=3)
    with torch.no_grad():
        y0 = m(x, valid)
        x2 = x.clone()
        x2[:, ~valid[0]] = torch.randn_like(x2[:, ~valid[0]]) * 50
        y1 = m(x2, valid)
    live = valid[0]
    assert torch.allclose(y0[:, live], y1[:, live], atol=1e-5, rtol=1e-4)


def test_param_budget_all_steps():
    for step in ("a1", "a0", "a2", "a3", "a4"):
        cfg = load_config(config_path_for_step(step))
        model, n, d = build_model(cfg, n_feat=7)
        assert n < 100_000, f"{step} n_params={n} d={d}"
        model.assert_no_asset_identity()


def test_folds_no_overlap():
    dates = pd.date_range("2018-01-01", "2026-08-01", freq="D", tz="UTC").normalize()
    folds = make_n_folds(dates, n_folds=18, min_train_days=730, inner_val_days=90, horizon=1, embargo_extra=3)
    assert len(folds) == 18
    assert_folds_no_overlap(folds, dates, horizon=1, embargo_extra=3)
    for f in folds:
        assert f.train_fit_end < f.val_start <= f.val_end < f.test_start <= f.test_end


def test_loss_is_soft_spearman_not_ndcg():
    from csrank import loss as loss_mod

    src = inspect.getsource(loss_mod)
    assert not hasattr(loss_mod, "ndcg")
    assert not hasattr(loss_mod, "lambda_rank")
    assert "soft_spearman_loss" in src
    scores = torch.randn(4, 12)
    y = torch.randn(4, 12)
    valid = torch.ones(4, 12, dtype=torch.bool)
    L = soft_spearman_loss(scores, y, valid)
    assert torch.isfinite(L)


def test_pred_covers_folds_and_resume_paths(tmp_path, monkeypatch):
    from csrank import run as run_mod
    from csrank.run import fold_pred_path, pred_covers_folds, seed_pred_path

    df = pd.DataFrame({"fold_id": list(range(18)) * 2, "score": 1.0})
    assert pred_covers_folds(df, 18)
    assert not pred_covers_folds(df[df["fold_id"] != 17], 18)
    assert not pred_covers_folds(pd.DataFrame({"score": [1.0]}), 18)
    assert not pred_covers_folds(pd.DataFrame(), 18)
    p = seed_pred_path("/tmp/csrank_work", "a1", 42)
    assert p.name == "a1_seed42.parquet"
    assert fold_pred_path("/tmp/csrank_work", "a1", 43, 16).name == "a1_seed43_fold16.parquet"

    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    rows = [
        {
            "date": pd.Timestamp("2020-01-01", tz="UTC"),
            "id": 1,
            "score": 0.1,
            "y": 0.0,
            "ret1": 0.0,
            "vol": 0.1,
            "fold_id": f,
            "seed": 42,
        }
        for f in range(18)
    ]
    pd.DataFrame(rows).to_parquet(pred_dir / "a1_seed42.parquet", index=False)

    def boom(*_a, **_k):
        raise AssertionError("train_fold should not run on a complete seed parquet")

    monkeypatch.setattr(run_mod, "train_fold", boom)
    monkeypatch.setattr(
        run_mod,
        "metrics_for_seed",
        lambda _pred, _cfg: {"rankic_mean": 0.01, "rankic_nw_t": 1.0, "beats_own_null": False},
    )
    monkeypatch.setattr(run_mod, "_count_params", lambda _cfg, _n_feat: (14081, 64))
    rec = run_mod.run_seed(
        {"step": "a1", "data": {"n_folds": 18}},
        tmp_path,
        42,
        meta={"n_feat": 7, "cache_dir": str(tmp_path / "cache")},
    )
    assert rec["resumed"] is True
    assert rec["n_params"] == 14081
    assert rec["seed"] == 42


def test_a1_has_zero_cs_attention_params():
    cfg = load_config(config_path_for_step("a1"))
    m, n, _ = build_model(cfg, n_feat=7)
    assert m.cs_attn is None
    assert m.ctx_attn is None
    names = [name for name, _ in m.named_parameters()]
    assert not any("cs_attn" in nm or "ctx_attn" in nm for nm in names)
    assert n > 0
