"""Markdown + JSON report. Mechanical. Nothing adopted."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from csrank import PROTOCOL


REF_A0 = {"rankic_mean": 0.0803, "rankic_nw_t": 7.80}

METRIC_ORDER = [
    "rankic_mean",
    "rankic_nw_t",
    "n_folds_positive",
    "sharpe_gross",
    "sharpe_net",
    "maxdd",
    "turnover_ann",
]


def _fmt(x, nd=4) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(v):
        return "nan"
    return f"{v:.{nd}f}"


def _ms(blob: dict | None, nd=4) -> str:
    if not blob:
        return "nan"
    return f"{_fmt(blob.get('mean'), nd)} ± {_fmt(blob.get('std'), nd)}"


def render_step_md(
    step: str,
    cfg: dict,
    agg: dict,
    per_seed: list[dict],
    extra: dict,
    addendum: str,
) -> str:
    n_params = extra.get("n_params")
    d_used = extra.get("d_model")
    beats = "YES" if agg.get("beats_own_null") else "NO"
    lines = [
        f"# CSRANK {step.upper()} — Poh context-aware listwise ranker",
        "",
        "**BACKTEST AND ANALYSIS ONLY.** Nothing adopted. Frozen products untouched.",
        "",
        "## Protocol (verbatim)",
        "",
        f"> {PROTOCOL}",
        "",
        "## Config",
        "",
        f"- step=`{step}` encoder=`{cfg['model']['encoder']}` stage2=`{cfg['model']['stage2']}` "
        f"stage4=`{cfg['model']['stage4']}` head=`{cfg['model']['head']}`",
        f"- d_model requested=`{cfg['model']['d_model']}` used=`{d_used}` n_params=`{n_params}` "
        f"(budget < {cfg['model']['max_params']})",
        f"- lookback=`{cfg['data']['lookback']}` h=`{cfg['data']['horizon']}` n_folds=`{cfg['data']['n_folds']}` "
        f"seeds=`{cfg['train']['seeds']}`",
        f"- PIT top-`{cfg['data']['universe_n']}` trailing-30d median dollar volume (mcap fallback)",
        f"- features=`{extra.get('feat_cols')}`",
        f"- loss=soft Spearman IC (tau={cfg['train']['soft_spearman_tau']}); not LambdaRank/NDCG",
        "",
        "## Seed-mean metrics (mean ± std across seeds)",
        "",
        "| metric | mean ± std |",
        "|---|---|",
    ]
    for k in METRIC_ORDER:
        lines.append(f"| {k} | {_ms(agg.get(k))} |")
    lines.append(f"| beats_own_null | **{beats}** ({agg.get('n_seeds_beat_null')}/{agg.get('n_seeds')} seeds) |")
    lines.append(
        f"| null RankIC mean | {_ms(agg.get('null_rankic_mean'))} |",
    )
    lines.append(
        f"| null RankIC p95 | {_ms(agg.get('null_rankic_p95'))} |",
    )
    lines.extend(
        [
            "",
            "### Decile mean CS-demeaned forward return (low score → high)",
            "",
            "| decile | mean ± std |",
            "|---|---|",
        ]
    )
    for i, blob in enumerate(agg.get("decile_mean_y") or []):
        lines.append(f"| D{i} | {_ms(blob)} |")
    lines.extend(
        [
            "",
            f"### Beats own null? **{beats}**",
            "",
            "Null design: signal-side vol-matched shuffle of scores within date × vol quintile, "
            "15 replicates, no retrain. A seed beats the null if its OOS mean RankIC exceeds that "
            "seed's null p95. The step beats its own null if at least 4/5 seeds do.",
            "",
            f"Published A0 reference bar (not a substitute for this protocol's A0): "
            f"RankIC {REF_A0['rankic_mean']:.4f}, NW-t {REF_A0['rankic_nw_t']:.2f}.",
            "",
            "## Per seed",
            "",
            "| seed | RankIC | NW-t | folds+ | Sharpe net | turnover_ann | beats null |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for p in per_seed:
        lines.append(
            f"| {p.get('seed')} | {_fmt(p.get('rankic_mean'))} | {_fmt(p.get('rankic_nw_t'), 2)} | "
            f"{p.get('n_folds_positive')}/{p.get('n_folds')} | {_fmt(p.get('sharpe_net'))} | "
            f"{_fmt(p.get('turnover_ann'), 2)} | {p.get('beats_own_null')} |"
        )
    if extra.get("churn"):
        ch = extra["churn"]
        lines.extend(
            [
                "",
                "## Universe entries / exits",
                "",
                f"mean n={_fmt(ch.get('mean_n'), 2)} mean enter/day={_fmt(ch.get('mean_enter'), 3)} "
                f"mean exit/day={_fmt(ch.get('mean_exit'), 3)} "
                f"enter events={ch.get('n_enter_events')} exit events={ch.get('n_exit_events')}",
            ]
        )
    eq = extra.get("equity") or {}
    if eq:
        lines.extend(
            [
                "",
                "## Equity (same book as the metrics)",
                "",
                f"Long-short extreme 5/5, 10 bps, Barroso–Santa-Clara 15%, lev cap 2. "
                f"Mean across seeds, start=1. Mean net last=`{_fmt(eq.get('eq_net_last_mean'))}` "
                f"mean gross last=`{_fmt(eq.get('eq_gross_last_mean'))}` "
                f"mean-net maxDD=`{_fmt(eq.get('maxdd_mean_net'))}`.",
                "",
                f"Chart: `charts/csrank_{step}_equity.png`. Overlay: `charts/csrank_a0_vs_a1_equity.png`.",
            ]
        )
    lines.extend(["", "## Addendum (frozen before results)", "", addendum.strip(), ""])
    return "\n".join(lines) + "\n"


def render_summary_table(steps: dict[str, dict]) -> str:
    lines = [
        "# CSRANK ablation — Poh (2021) + RankGLU (Xiao 2026)",
        "",
        "**BACKTEST AND ANALYSIS ONLY.** Nothing adopted.",
        "",
        "A1 ran first and alone. Later steps run only if registered in this table.",
        "",
        "| step | RankIC | NW-t | folds+ | Sharpe gross | Sharpe net | maxDD | turnover_ann | beats own null |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for step in ("a1", "a0", "a2", "a3", "a4"):
        if step not in steps:
            continue
        agg = steps[step]["agg"]
        beats = "YES" if agg.get("beats_own_null") else "NO"
        lines.append(
            f"| {step} | {_ms(agg.get('rankic_mean'))} | {_ms(agg.get('rankic_nw_t'), 2)} | "
            f"{_ms(agg.get('n_folds_positive'), 2)} | {_ms(agg.get('sharpe_gross'))} | "
            f"{_ms(agg.get('sharpe_net'))} | {_ms(agg.get('maxdd'))} | "
            f"{_ms(agg.get('turnover_ann'), 2)} | **{beats}** |"
        )
    if "a0" in steps and "a1" in steps:
        from csrank.backtest import attention_beats_zscore

        ok, msg = attention_beats_zscore(steps["a0"]["agg"], steps["a1"]["agg"])
        lines.extend(
            [
                "",
                "## A0 vs A1 (does attention beat CS z-score?)",
                "",
                f"**{'YES' if ok else 'NO'}** — {msg}",
                "",
                "If NO, the ladder stops. RankGLU (A2) and Poh stage 4 (A3) are not run. "
                "Attention is not adding a stable cross-asset interaction beyond normalisation.",
            ]
        )
    lines.extend(
        [
            "",
            f"Published A0 reference bar: RankIC {REF_A0['rankic_mean']:.4f}, NW-t {REF_A0['rankic_nw_t']:.2f}.",
            "",
        ]
    )
    return "\n".join(lines)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
