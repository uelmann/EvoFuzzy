"""Phase 7.e unit checks. Run: python -m nfn_htsk.test_nfn_htsk"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nfn.constants import MEMBERSHIP_C_INIT, N_FEATURES, N_MEMBERSHIPS, N_RULES
from nfn_htsk.constants import (
    DROPRULE_P,
    FCM_K,
    HTSK_D_EFF,
    HTSK_S_INIT,
    N_PARAMS_EXPECTED,
    assert_only_four_cures,
)
from nfn_htsk.diag import firing_stats
from nfn_htsk.fcm import centers_to_membership_anchors, fuzzy_cmeans
from nfn_htsk.model import build_nfn_htsk
from nfn_htsk.verdict import pathology_cured


@dataclass
class _Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    horizon: int = 14


class _Pack:
    def __init__(self, n_dates=40, per_date=12, seed=0):
        rng = np.random.default_rng(seed)
        n = n_dates * per_date
        self.z = rng.standard_normal((n, int(N_FEATURES))).astype(np.float32)
        self.date_id = np.repeat(np.arange(n_dates), per_date).astype(np.int32)
        self.starts = (np.arange(n_dates) * per_date).astype(np.int32)
        self.ends = ((np.arange(n_dates) + 1) * per_date).astype(np.int32)
        self.dates = pd.date_range("2020-01-01", periods=n_dates, freq="D", tz="UTC").to_numpy()


def test_config_equality():
    rec = assert_only_four_cures()
    assert rec["passed"]
    assert abs(HTSK_S_INIT - math.sqrt(3.0)) < 1e-12, HTSK_S_INIT
    assert HTSK_D_EFF == 3
    assert FCM_K == int(N_RULES) == 24
    assert abs(DROPRULE_P - 0.25) < 1e-12
    print(f"  config equality OK: {rec['n_arch_keys']} arch + {rec['n_craft_keys']} craft keys frozen")


def test_model_shapes_and_params():
    import torch

    m = build_nfn_htsk(42)
    assert m.n_params() == int(N_PARAMS_EXPECTED), (m.n_params(), N_PARAMS_EXPECTED)
    s = m.scales().detach().numpy()
    assert np.allclose(s, float(HTSK_S_INIT), atol=1e-5), s.mean()
    z = torch.randn(16, int(N_FEATURES))
    mm = torch.randn(16, 3)
    m.eval()
    lt, lb, extra = m(z, mm)
    assert lt.shape == (16,) and lb.shape == (16,)
    r = extra["r"].detach().numpy()
    assert r.shape == (16, int(N_RULES))
    assert (r >= 0).all(), "ReLU output must be non-negative"
    assert (r == 0).any(), "LN+ReLU should zero the below-average rules"
    u = extra["u"].detach().numpy()
    assert (u < 0).all(), "log-space firing is a sum of log-memberships, must be negative"
    print(f"  n_params={m.n_params()} s_init={s.mean():.6f} zeroed_share={(r == 0).mean():.3f}")


def test_droprule_train_vs_eval():
    import torch

    m = build_nfn_htsk(7)
    # The frozen init has w=0 and a zero-initialised FiLM output layer, so
    # h = r·wt is identically 0 and no rule-level noise can reach the logits.
    # Give the consequents a non-zero value, i.e. the state after step 1.
    with torch.no_grad():
        m.w.copy_(torch.randn(int(N_RULES)))
    z = torch.randn(64, int(N_FEATURES))
    mm = torch.randn(64, 3)
    m.eval()
    a, _, _ = m(z, mm)
    b, _, _ = m(z, mm)
    assert torch.allclose(a, b), "eval() must be deterministic — DropRule off"
    m.train()
    torch.manual_seed(0)
    c, _, _ = m(z, mm)
    torch.manual_seed(1)
    d, _, _ = m(z, mm)
    assert not torch.allclose(c, d), "train() must be stochastic — DropRule on"
    # inverted dropout: the expected firing is preserved, so eval needs no rescale
    torch.manual_seed(0)
    reps = torch.stack([m.droprule(m.firing(z)[0]) for _ in range(200)]).mean(dim=0)
    m.eval()
    base = m.firing(z)[0]
    rel = float((reps - base).abs().mean() / base.abs().mean().clamp(min=1e-9))
    assert rel < 0.05, f"inverted dropout should preserve the mean, rel err {rel:.4f}"
    print(f"  DropRule on in train(), off in eval(); mean preserved (rel err {rel:.4f})")


def test_layernorm_kills_saturation():
    """The pathology check: v0 firing collapses, cured firing does not."""
    import torch

    from nfn.model import build_nfn

    z = torch.randn(512, int(N_FEATURES))
    v0 = build_nfn(42)
    v0.eval()
    with torch.no_grad():
        prim = v0.primitives(z).clamp(0, 1)
        u0 = (prim + 1e-6).log() @ v0.exponents().t()
        r0 = torch.exp(u0).numpy()
    v2 = build_nfn_htsk(42)
    v2.eval()
    with torch.no_grad():
        r2, _u2 = v2.firing(z)
    s0 = firing_stats(r0, tag="v0")
    s2 = firing_stats(r2.numpy(), tag="v2")
    assert s0["mean_firing"] < s2["mean_firing"], (s0["mean_firing"], s2["mean_firing"])
    assert s2["entropy_norm_mean"] > 0.0
    print(
        f"  v0 mean firing={s0['mean_firing']:.3e} H={s0['entropy_norm_mean']:.4f} "
        f"dead={s0['dead_rule_fraction']:.3f}"
    )
    print(
        f"  v2 mean firing={s2['mean_firing']:.3e} H={s2['entropy_norm_mean']:.4f} "
        f"dead={s2['dead_rule_fraction']:.3f} sparsity={s2['sample_sparsity']:.3f}"
    )


def test_fcm_and_anchor_mapping():
    rng = np.random.default_rng(3)
    x = np.concatenate(
        [rng.standard_normal((300, int(N_FEATURES))) + 2.0, rng.standard_normal((300, int(N_FEATURES))) - 2.0]
    )
    res = fuzzy_cmeans(x, k=int(FCM_K), seed=1)
    assert res["centers"].shape == (int(FCM_K), int(N_FEATURES))
    assert 0.0 < res["fpc"] <= 1.0
    anchors = centers_to_membership_anchors(res["centers"])
    assert anchors.shape == (int(N_FEATURES), int(N_MEMBERSHIPS))
    assert (np.diff(anchors, axis=1) >= 0).all(), "anchors must stay ordered low→mid→high"
    m = build_nfn_htsk(5, c_init=anchors)
    assert np.allclose(m.c.detach().numpy(), anchors.astype(np.float32), atol=1e-6)
    assert m.fcm_init is True
    base = build_nfn_htsk(5)
    assert np.allclose(base.c.detach().numpy(), np.tile(np.asarray(MEMBERSHIP_C_INIT), (int(N_FEATURES), 1)))
    print(f"  FCM k={res['k']} iters={res['n_iter']} fpc={res['fpc']:.4f} anchors ordered")


def test_fcm_train_only_guard():
    from nfn_htsk.fcm import assert_train_only

    pack = _Pack(n_dates=40, per_date=12)
    fold = _Fold(
        fold_id=1,
        train_start=pd.Timestamp("2020-01-01", tz="UTC"),
        train_end=pd.Timestamp("2020-01-25", tz="UTC"),
        val_start=pd.Timestamp("2020-01-30", tz="UTC"),
        val_end=pd.Timestamp("2020-02-09", tz="UTC"),
    )
    good = np.arange(0, 12 * 20, dtype=np.int64)  # dates 0..19 → up to 2020-01-20
    rec = assert_train_only(pack, good, fold=fold, forbidden_date_ids=np.arange(29, 40))
    assert rec["passed"]
    leaked = np.arange(0, 12 * 35, dtype=np.int64)  # reaches 2020-02-04 > val_start
    try:
        assert_train_only(pack, leaked, fold=fold, forbidden_date_ids=np.arange(29, 40))
    except RuntimeError as exc:
        assert "train-only assert FAILED" in str(exc)
    else:
        raise AssertionError("future dates were not caught by the FCM guard")
    print(f"  FCM guard: accepts train-only ({rec['max_date']} < {rec['val_start']}), rejects leakage")


def test_pathology_verdict_is_mechanical():
    cured = pathology_cured(0.008, 12.0, 0.10)
    assert cured["pathology_cured"] is True and not cured["failed_diagnostics"]
    # each bar fails independently and is named
    assert pathology_cured(0.011, 12.0, 0.10)["failed_diagnostics"] == ["seed_dispersion"]
    assert pathology_cured(0.008, 7.99, 0.10)["failed_diagnostics"] == ["mean_best_epoch"]
    assert pathology_cured(0.008, 12.0, 0.20)["failed_diagnostics"] == ["dead_rule_fraction"]
    assert pathology_cured(float("nan"), 12.0, 0.1)["pathology_cured"] is False
    print("  PATHOLOGY-CURED bars fire independently; nan never passes")


def test_dead_rule_definition():
    """Dead = never activated across samples; per-sample zeroing is not death."""
    n, r = 200, int(N_RULES)
    rng = np.random.default_rng(0)
    x = rng.random((n, r))
    # every rule alive, but ~half zeroed per sample (the LN-ReLU signature)
    x[rng.random((n, r)) < 0.5] = 0.0
    st = firing_stats(x, tag="t")
    assert st["dead_rule_fraction"] == 0.0, st["dead_rule_fraction"]
    assert 0.3 < st["sample_sparsity"] < 0.7, st["sample_sparsity"]
    # now genuinely kill 6 of 24 rules
    x[:, :6] = 0.0
    st2 = firing_stats(x, tag="t")
    assert abs(st2["dead_rule_fraction"] - 6.0 / r) < 1e-9, st2["dead_rule_fraction"]
    print(f"  dead-rule frac {st['dead_rule_fraction']:.3f} → {st2['dead_rule_fraction']:.3f} (6/24)")


def main():
    tests = [
        test_config_equality,
        test_model_shapes_and_params,
        test_droprule_train_vs_eval,
        test_layernorm_kills_saturation,
        test_fcm_and_anchor_mapping,
        test_fcm_train_only_guard,
        test_pathology_verdict_is_mechanical,
        test_dead_rule_definition,
    ]
    for t in tests:
        print(f"[test] {t.__name__}")
        t()
    print(f"\nOK — {len(tests)} Phase 7.e checks passed")


if __name__ == "__main__":
    main()
