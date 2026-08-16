"""Phase 7.e NFN-HTSK report + charts. Analysis only. Nothing adopted."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from btcb.constants import DEATH_CONVENTION, PHASE2C_PRED_SHA256
from nfn.constants import FIREWALL, FIREWALL_PHASE7
from nfn.report import _delta, _fmt, _metric_row, _null_table, _pct
from nfn_htsk.constants import (
    BEST_EPOCH_DEFINITION,
    CURES,
    DEAD_RULE_DEFINITION,
    FCM_TRAIN_ONLY_ASSERT,
    PHASE7E_CRITERION,
    PHASE7E_NULL_REGISTRATION,
)


def _sci(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "nan"
        return f"{float(x):.{nd}e}"
    except Exception:
        return str(x)


def _path_row(r: dict) -> str:
    return (
        f"| {r.get('label')} | {r.get('n_cells')} | {_sci(r.get('mean_firing'))} "
        f"| {_fmt(r.get('log10_mean_firing'), 2)} | {_fmt(r.get('entropy_norm'), 4)} "
        f"| {_fmt(r.get('dead_rule_fraction'), 4)} | {_fmt(r.get('sample_sparsity'), 4)} |"
    )


def write_phase7e(
    path: Path,
    *,
    grid: dict,
    books: dict,
    null: dict,
    hygiene: list[dict],
    hygiene_seed_fold: list[dict],
    seed_metrics: dict,
    verdict: dict,
    rules: list[dict],
    movement: list[dict],
    pathology: dict,
    firing_rows: dict,
    fcm_summary: dict,
    extra: dict,
    arch: dict,
) -> str:
    lines = [
        "# BTC-BEATER Phase 7.e — NFN-HTSK (the four documented cures)",
        "",
        "**BACKTEST AND ANALYSIS ONLY.** Nothing adopted. No schedules, no live components, "
        "no product changes. CPU only, zero GPU. Frozen products untouched. Master only.",
        "",
        "Supersedes Phase 7.c if 7.c had not completed; the 7.c training craft is inherited in full.",
        "",
        "## Firewall (verbatim)",
        "",
        f"> {FIREWALL}",
        "",
        f"> {FIREWALL_PHASE7}",
        "",
        f"Firewall grep: passed=`{extra.get('firewall_passed')}` "
        f"config-equality assert=`{arch.get('passed')}` "
        f"({arch.get('n_arch_keys')} architecture keys + {arch.get('n_craft_keys')} craft keys).",
        "",
        "## Death-in-position convention (verbatim)",
        "",
        f"> {DEATH_CONVENTION}",
        "",
        "## Pre-registered criteria (verbatim, before results)",
        "",
        f"> {PHASE7E_CRITERION}",
        "",
        "### Diagnostic definitions pinned before the run",
        "",
        f"> {BEST_EPOCH_DEFINITION}",
        "",
        f"> {DEAD_RULE_DEFINITION}",
        "",
        f"> {FCM_TRAIN_ONLY_ASSERT}",
        "",
        "## 1 — Config diff vs Phase 7 / Phase 7.c (the four cures, nothing else)",
        "",
        "| # | cure | source | Phase 7 / 7.c | Phase 7.e |",
        "|---|------|--------|---------------|-----------|",
    ]
    for c in CURES:
        lines.append(
            f"| {c['id']} | {c['name']} | {c['source']} | `{c['phase7']}` | `{c['phase7e']}` |"
        )
    lines.extend(
        [
            "",
            "Everything else is asserted equal at import and the run aborts on drift: 33 frozen "
            "features, 3 memberships, 198 primitives, 24 log-space rules, FiLM(8) regime gate, twin "
            "tail-aware heads, the loss (weighted BCE + listwise top-k CE + L1(e)), the 2.c folds "
            "(purge/embargo h+3), h=14, canonical pricing, and the full Phase 7.c craft "
            "(3-epoch trailing-mean selection + SWA over the best 3, ES floor 10 / patience 8 / cap 40, "
            "5-init intra-fold bagging, warm-start across folds, AdamW 1e-4 cosine→1e-5, wd 1e-4, "
            "clip 1.0, inner holdout last 120 train dates purged by h+3, seeds {42,43,44}).",
            "",
            f"n_params = `{extra.get('n_params')}` (Phase 7 = 5488, + 48 for the rule LayerNorm affine "
            f"= expected `{arch.get('n_params_expected')}`). gpu=`{extra.get('gpu_used')}`.",
            "",
            f"- 2.c pred cache sha256 = `{extra.get('pred_sha256')}` (expected `{PHASE2C_PRED_SHA256}`)",
            f"- CMC panel sha256 = `{extra.get('cmc_panel_sha256')}` readonly_ok=`{extra.get('cmc_readonly_ok')}`",
            f"- seeds = `{extra.get('seeds')}` bags = `{extra.get('n_bag')}` folds = `{extra.get('n_folds')}`",
            f"- window `{extra.get('start')}` → `{extra.get('end')}`",
            f"- HTSK s_init = `{_fmt(arch.get('htsk_s_init'), 6)}` (= 1.0·sqrt(d_eff={arch.get('htsk_d_eff')}))",
            f"- {PHASE7E_NULL_REGISTRATION}",
            "",
            "### FCM train-only guard",
            "",
            f"Folds clustered = `{fcm_summary.get('n_folds')}`; guard passed on every fold = "
            f"`{fcm_summary.get('all_passed')}`; max clustering date < val_start on every fold = "
            f"`{fcm_summary.get('all_before_val')}`; mean fit rows = `{_fmt(fcm_summary.get('mean_fit_rows'), 0)}`; "
            f"mean FCM iterations = `{_fmt(fcm_summary.get('mean_iter'), 1)}`; converged share = "
            f"`{_fmt(fcm_summary.get('converged_frac'), 3)}`; mean FPC = `{_fmt(fcm_summary.get('mean_fpc'), 4)}`; "
            f"mean empty clusters = `{_fmt(fcm_summary.get('mean_empty_clusters'), 2)}` of {fcm_summary.get('k')}.",
            "",
            "## 2 — Pathology table (the point of this phase)",
            "",
            "Firing-strength distribution on the inner-holdout rows, averaged over cells.",
            "",
            "| model | cells | mean firing | log10 mean | norm. entropy | dead-rule frac | sample sparsity |",
            "|-------|-------|-------------|------------|---------------|----------------|-----------------|",
        ]
    )
    for key in ("v0_epoch0", "v2_epoch0", "v0_selected", "v2_selected"):
        row = (firing_rows or {}).get(key)
        if row:
            lines.append(_path_row(row))
    lines.extend(
        [
            "",
            "`dead-rule frac` is the pre-registered statistic (rules never activated across samples). "
            "`sample sparsity` is the per-sample share of zeroed rules — for HTSK-LN-ReLU that is ≈0.5 "
            "**by construction** (ReLU after a zero-mean LayerNorm), which is the cure working, not a "
            "defect; it is reported and never used in a verdict.",
            "",
            "### Head-to-head: v0 vs v1 vs v2",
            "",
            "| statistic | Phase 7 v0 | Phase 7.c v1 | Phase 7.e v2 | bar |",
            "|-----------|------------|--------------|--------------|-----|",
            f"| mean best_epoch | {_fmt(pathology.get('v0_mean_best_epoch'), 2)} "
            f"| {_fmt(pathology.get('v1_mean_best_epoch'), 2)} "
            f"| {_fmt(pathology.get('v2_mean_best_epoch'), 2)} | ≥ 8 |",
            f"| best_epoch ≤ 2 share | {_fmt(pathology.get('v0_epoch_le2_frac'), 3)} "
            f"| {_fmt(pathology.get('v1_epoch_le2_frac'), 3)} "
            f"| {_fmt(pathology.get('v2_epoch_le2_frac'), 3)} | — |",
            f"| dead-rule fraction | {_fmt(pathology.get('v0_dead_rule_fraction'), 4)} "
            f"| {_fmt(pathology.get('v1_dead_rule_fraction'), 4)} "
            f"| {_fmt(pathology.get('v2_dead_rule_fraction'), 4)} | < 0.20 |",
            f"| firing entropy (norm.) | {_fmt(pathology.get('v0_entropy'), 4)} "
            f"| {_fmt(pathology.get('v1_entropy'), 4)} "
            f"| {_fmt(pathology.get('v2_entropy'), 4)} | — |",
            f"| seed dispersion tail-IC(top) | {_fmt(pathology.get('v0_dispersion'), 4)} "
            f"| {_fmt(pathology.get('v1_dispersion'), 4)} "
            f"| {_fmt(pathology.get('v2_dispersion'), 4)} | ≤ 0.010 |",
            "",
            f"Phase 7.c v1 column availability: `{pathology.get('v1_available')}` "
            f"({pathology.get('v1_note')}).",
            "",
            "## 3 — Hygiene (per seed × fold, bags aggregated)",
            "",
            "| seed | fold | sel. epoch (mean) | SWA window | SWA span | 5-init spread | n_holdout | elapsed_s | cache |",
            "|------|------|-------------------|------------|----------|---------------|-----------|-----------|-------|",
        ]
    )
    for h in hygiene_seed_fold:
        win = h.get("selected_epoch_window") or []
        win_s = ",".join(str(x) for x in win) if isinstance(win, list) else str(win)
        lines.append(
            f"| {h.get('seed')} | {h.get('fold_id')} | {_fmt(h.get('selected_epoch'), 1)} "
            f"| {win_s} | {h.get('swa_span')} | {_fmt(h.get('bag_spread'))} "
            f"| {h.get('n_holdout_dates')} | {_fmt(h.get('elapsed'), 1)} | {h.get('n_cache_hits')}/{h.get('n_bags')} |"
        )
    lines.extend(
        [
            "",
            "## 4 — Judgment grid vs frozen spread",
            "",
            "| signal | tail-IC top | NW-t | tail-IC bot | overlap | monster | RankIC | trail-18m tail-IC | n |",
            "|--------|-------------|------|-------------|---------|---------|--------|-------------------|---|",
            _metric_row("frozen spread", grid.get("frozen_spread") or {}),
        ]
    )
    if grid.get("nfn_v0_ensemble"):
        lines.append(_metric_row("NFN v0 ensemble (Phase 7)", grid.get("nfn_v0_ensemble") or {}))
    if grid.get("nfn_v1_ensemble"):
        lines.append(_metric_row("NFN v1 ensemble (Phase 7.c)", grid.get("nfn_v1_ensemble") or {}))
    for s, met in sorted(seed_metrics.items()):
        lines.append(_metric_row(f"NFN-HTSK seed {s}", met or {}))
    lines.append(_metric_row("NFN-HTSK ensemble", grid.get("nfn_ensemble") or {}))
    lines.extend(
        [
            "",
            f"Seed dispersion tail-IC(top) = `{_fmt(verdict.get('seed_dispersion_tail_ic'))}` (need ≤ 0.010). "
            f"Δtail-IC = `{_delta(verdict.get('delta_tail_ic'))}` "
            f"Δoverlap = `{_delta(verdict.get('delta_overlap'))}` vs the frozen spread.",
            "",
            "### Per-cycle tail-IC(top)",
            "",
            "| signal | " + " | ".join(str(c) for c in (extra.get("cycle_labels") or [])) + " |",
            "|--------|" + "|".join("---" for _ in (extra.get("cycle_labels") or [])) + "|",
        ]
    )
    for name, vals in (extra.get("cycles") or {}).items():
        lines.append(f"| {name} | " + " | ".join(_fmt(v) for v in vals) + " |")
    lines.extend(
        [
            "",
            "## 5 — Vol-matched null",
            "",
            f"Design `{null.get('null_design')}` judged=`{null.get('judged')}` "
            f"passed=`{null.get('passed')}` tail-IC verdict=`{(null.get('tail_ic_top') or {}).get('verdict')}` "
            f"Stouffer z=`{_fmt((null.get('tail_ic_top') or {}).get('stouffer_z'), 3)}`.",
            "",
            "### tail-IC(top)",
            "",
        ]
    )
    lines.extend(_null_table(null.get("tail_ic_top_cells") or [], "real_tail_ic_top"))
    lines.extend(["", "### overlap", ""])
    lines.extend(_null_table(null.get("overlap_cells") or [], "real_overlap"))
    lines.extend(
        [
            "",
            "## 6 — Crude-14d books (information only)",
            "",
            "| book | total | CAGR | Sharpe | MaxDD | RankIC | n_form | forced |",
            "|------|-------|------|--------|-------|--------|--------|--------|",
        ]
    )
    for name, packed in (books or {}).items():
        lines.append(
            f"| {name} | {_pct(packed.get('total'))} | {_pct(packed.get('cagr'))} "
            f"| {_fmt(packed.get('sharpe'), 3)} | {_pct(packed.get('maxdd'))} "
            f"| {_fmt(packed.get('rankic'))} | {packed.get('n_formations')} "
            f"| {packed.get('n_forced', packed.get('forced_n'))} |"
        )
    lines.extend(["", "## 7 — Interpretability", "", "### Top rules (last fold, seed 42 bag 0, by |w|·L1(e))", ""])
    for rec in rules[:8]:
        lines.append(
            f"- **r_{rec.get('rule')}** w=`{_fmt(rec.get('weight'), 3)}` "
            f"L1(e)=`{_fmt(rec.get('l1_e'), 3)}`: `{rec.get('formula')}`"
        )
    lines.extend(
        [
            "",
            f"Realized d_eff (primitives per rule with e > 0.05) at the selected epoch = "
            f"`{_fmt(extra.get('effective_d'), 2)}` (init d_eff = {arch.get('htsk_d_eff')}).",
            "",
            "### FCM cluster occupancy (last fold, seed 42 bag 0)",
            "",
            "| cluster | rows | share |",
            "|---------|------|-------|",
        ]
    )
    occ = (fcm_summary.get("last_occupancy") or [])
    tot_occ = float(sum(occ)) if occ else 0.0
    for i, cnt in enumerate(occ):
        share = (float(cnt) / tot_occ) if tot_occ > 0 else float("nan")
        lines.append(f"| {i} | {int(cnt)} | {_fmt(share, 4)} |")
    if not occ:
        lines.append("| — | — | — |")
    lines.extend(
        [
            "",
            "### Membership movement from init (top-20 features)",
            "",
            "| feature | movement | c | s | c_init (FCM) | s_init (HTSK) |",
            "|---------|----------|---|---|--------------|---------------|",
        ]
    )
    for rec in movement[:20]:
        lines.append(
            f"| {rec.get('feature')} | {_fmt(rec.get('movement'))} | {rec.get('c')} | {rec.get('s')} "
            f"| {rec.get('c_init')} | {rec.get('s_init')} |"
        )
    lines.extend(
        [
            "",
            "## 8 — Mechanical verdicts",
            "",
            f"- **{verdict.get('label')}**",
            f"- clause (a) deltas: `{verdict.get('clause_a')}` ΔIC `{_delta(verdict.get('delta_tail_ic'))}` "
            f"(bar +0.010) Δov `{_delta(verdict.get('delta_overlap'))}` (bar +0.015)",
            f"- clause (b) seed dispersion: `{verdict.get('clause_b')}` "
            f"`{_fmt(verdict.get('seed_dispersion_tail_ic'))}` (bar ≤ 0.010)",
            f"- clause (c) vol-matched null: `{verdict.get('clause_c')}` `{verdict.get('null_verdict')}`",
            f"- failed clauses: `{verdict.get('failed_clauses') or 'none'}`",
            "",
            f"- **PATHOLOGY-CURED = `{verdict.get('pathology_cured')}`**",
            f"  - mean best_epoch `{_fmt(verdict.get('mean_best_epoch'), 2)}` ≥ 8 → `{verdict.get('epoch_ok')}`",
            f"  - dead-rule fraction `{_fmt(verdict.get('dead_rule_fraction'), 4)}` < 0.20 → `{verdict.get('dead_ok')}`",
            f"  - seed dispersion `{_fmt(verdict.get('dispersion'), 4)}` ≤ 0.010 → `{verdict.get('disp_ok')}`",
            f"  - failed diagnostics: `{verdict.get('failed_diagnostics') or 'none'}`",
            "",
        ]
    )
    if verdict.get("ledger"):
        lines.extend([f"- Ledger clause: **{verdict.get('ledger')}**", ""])
    lines.extend(
        [
            "Mechanical, no post-hoc adjustment. Nothing adopted.",
            "",
            "## Plain language",
            "",
            extra.get("plain", ""),
            "",
            "## Notes",
            "",
            f"- Elapsed s=`{_fmt(extra.get('elapsed_sec'), 1)}`. GPU=`{extra.get('gpu_used', False)}`.",
            "- Frozen spread is the 2.c cache (not retrained).",
            "- Phase 7 v0 firing at the selected epoch is reconstructed exactly from the Phase-7 "
            "per-fold metas (trained c, s and exponents) — v0 was not retrained.",
            "- Crude 14d CAGR/MaxDD is an information check only.",
            "",
            "COMBO, SPREAD-LS BOOK-HYBRID, LONG-TIDE, and BTC-BEATER v1 untouched.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def plot_firing_hist(v0_vals, v2_vals, path: Path) -> None:
    """log10 firing histograms, v0 vs v2."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, vals, name, color in (
        (axes[0], v0_vals, "Phase 7 v0  r = exp(log-firing)", "#c44"),
        (axes[1], v2_vals, "Phase 7.e v2  r = ReLU(LN(log-firing))", "#2a6"),
    ):
        v = np.asarray([x for x in (vals or []) if np.isfinite(x)], dtype=float)
        if v.size:
            pos = v[v > 0]
            if pos.size:
                ax.hist(np.log10(pos), bins=60, color=color, alpha=0.8)
            zero_share = float((v <= 0).mean())
            ax.set_title(f"{name}\nzeroed share={zero_share:.3f} n={v.size}", fontsize=9)
        else:
            ax.set_title(f"{name}\n(no data)", fontsize=9)
        ax.set_xlabel("log10 firing strength")
        ax.set_ylabel("count")
    fig.suptitle("Firing-strength distribution at the selected epoch", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_epoch_hist_p7e(v0_epochs, v2_epochs, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.arange(0.5, 41.5, 1.0)
    v0 = [float(x) for x in (v0_epochs or []) if x is not None]
    v2 = [float(x) for x in (v2_epochs or []) if x is not None]
    if v0:
        ax.hist(v0, bins=bins, alpha=0.55, color="#c44", label=f"v0 best_epoch n={len(v0)} mean={np.mean(v0):.2f}")
    if v2:
        ax.hist(v2, bins=bins, alpha=0.55, color="#2a6", label=f"v2 best_epoch n={len(v2)} mean={np.mean(v2):.2f}")
    ax.axvline(8.0, color="#333", ls="--", lw=1.0, label="PATHOLOGY-CURED bar 8")
    ax.set_xlabel("selected epoch")
    ax.set_ylabel("cells")
    ax.set_title("best_epoch distribution: Phase 7 v0 vs Phase 7.e NFN-HTSK")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_tail_ic_null_p7e(grid: dict, null: dict, path: Path) -> None:
    labels, vals, colors = [], [], []
    for key, lab, col in (
        ("frozen_spread", "frozen spread", "#888"),
        ("nfn_v0_ensemble", "NFN v0", "#c44"),
        ("nfn_v1_ensemble", "NFN v1", "#d90"),
        ("nfn_ensemble", "NFN-HTSK v2", "#2a6"),
    ):
        met = (grid or {}).get(key)
        if not met:
            continue
        v = met.get("tail_ic_top")
        if v is None or not np.isfinite(float(v)):
            continue
        labels.append(lab)
        vals.append(float(v))
        colors.append(col)
    cells = (null or {}).get("tail_ic_top_cells") or []
    p95 = np.nanmean([c.get("p95") for c in cells if c.get("p95") is not None]) if cells else float("nan")
    nullmean = np.nanmean([c.get("mean") for c in cells if c.get("mean") is not None]) if cells else float("nan")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors)
    if np.isfinite(p95):
        ax.axhline(p95, color="crimson", ls="--", lw=1.2, label=f"vol-matched null p95 mean {p95:.3f}")
    if np.isfinite(nullmean):
        ax.axhline(nullmean, color="crimson", ls=":", lw=1.0, label=f"null mean {nullmean:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("tail-IC (top-half)")
    ax.set_title("Phase 7.e NFN-HTSK vs frozen spread, with vol-matched null overlay")
    if np.isfinite(p95) or np.isfinite(nullmean):
        ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def update_ledger_p7e(path: Path, verdict: dict, extra: dict) -> None:
    if not path.exists():
        return
    text = path.read_text()
    if "Phase 7.e NFN-HTSK" in text:
        return
    block = (
        "\n## Phase 7.e NFN-HTSK (record only; nothing adopted)\n\n"
        f"- **{verdict.get('label')}** clauses a/b/c = "
        f"{verdict.get('clause_a')}/{verdict.get('clause_b')}/{verdict.get('clause_c')}\n"
        f"- PATHOLOGY-CURED `{verdict.get('pathology_cured')}` "
        f"(mean best_epoch `{verdict.get('mean_best_epoch')}` ≥ 8, "
        f"dead-rule frac `{verdict.get('dead_rule_fraction')}` < 0.20, "
        f"dispersion `{verdict.get('dispersion')}` ≤ 0.010)\n"
        f"- dispersion v0→v2 `{extra.get('v0_dispersion')}` → `{verdict.get('seed_dispersion_tail_ic')}`\n"
        f"- Δtail-IC `{verdict.get('delta_tail_ic')}` Δoverlap `{verdict.get('delta_overlap')}`\n"
    )
    if verdict.get("ledger"):
        block += f"- Ledger: {verdict.get('ledger')}\n"
    path.write_text(text.rstrip() + "\n" + block)
