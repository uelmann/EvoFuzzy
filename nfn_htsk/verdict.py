"""Phase 7.e mechanical verdicts: LIVE / PARKED and PATHOLOGY-CURED.

Both are computed from the pre-registered thresholds only. No post-hoc
adjustment, no tie-breaking, no discretion.
"""

from __future__ import annotations

import numpy as np

from nfn.verdict import _f, mechanical_verdict as mechanical_verdict_v0
from nfn.verdict_v1 import mean_selected_epoch
from nfn_htsk.constants import (
    PATHOLOGY_DEAD_RULE_MAX,
    PATHOLOGY_DISPERSION_MAX,
    PATHOLOGY_MEAN_EPOCH_MIN,
    PHASE7E_LEDGER,
)


def mean_dead_rule_fraction(hygiene: list[dict]) -> float:
    """Mean pre-registered dead-rule fraction at the selected epoch.

    Bags averaged first, then seed×fold — same shape as the best_epoch statistic.
    """
    buckets: dict[tuple[int, int], list[float]] = {}
    for h in hygiene or []:
        if h.get("status") not in (None, "ok"):
            continue
        fs = h.get("firing_selected") or {}
        if fs.get("status") != "ok":
            continue
        try:
            v = float(fs.get("dead_rule_fraction"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(v):
            continue
        buckets.setdefault((int(h.get("seed", -1)), int(h.get("fold_id", -1))), []).append(v)
    if not buckets:
        return float("nan")
    return float(np.mean([float(np.mean(vs)) for vs in buckets.values()]))


def pathology_cured(dispersion, mean_epoch, dead_frac) -> dict:
    d = _f(dispersion)
    e = _f(mean_epoch)
    k = _f(dead_frac)
    epoch_ok = bool(np.isfinite(e) and e >= float(PATHOLOGY_MEAN_EPOCH_MIN))
    dead_ok = bool(np.isfinite(k) and k < float(PATHOLOGY_DEAD_RULE_MAX))
    disp_ok = bool(np.isfinite(d) and d <= float(PATHOLOGY_DISPERSION_MAX))
    cured = bool(epoch_ok and dead_ok and disp_ok)
    failed = []
    if not epoch_ok:
        failed.append("mean_best_epoch")
    if not dead_ok:
        failed.append("dead_rule_fraction")
    if not disp_ok:
        failed.append("seed_dispersion")
    return {
        "pathology_cured": cured,
        "epoch_ok": epoch_ok,
        "dead_ok": dead_ok,
        "disp_ok": disp_ok,
        "mean_best_epoch": e,
        "dead_rule_fraction": k,
        "dispersion": d,
        "failed_diagnostics": failed,
        "bars": {
            "mean_best_epoch_min": float(PATHOLOGY_MEAN_EPOCH_MIN),
            "dead_rule_fraction_max": float(PATHOLOGY_DEAD_RULE_MAX),
            "seed_dispersion_max": float(PATHOLOGY_DISPERSION_MAX),
        },
    }


def mechanical_verdict_p7e(
    grid: dict,
    null: dict,
    seed_metrics: dict[int, dict],
    hygiene: list[dict],
) -> dict:
    base = mechanical_verdict_v0(grid, null, seed_metrics)
    base["label"] = "NFN-HTSK LIVE" if base.get("live") else "NFN-HTSK PARKED"
    mean_ep = mean_selected_epoch(hygiene)
    dead = mean_dead_rule_fraction(hygiene)
    path = pathology_cured(base.get("seed_dispersion_tail_ic"), mean_ep, dead)
    base.update(path)
    base["mean_selected_epoch"] = mean_ep
    base["ledger"] = PHASE7E_LEDGER if (path["pathology_cured"] and not base.get("live")) else None
    base["nothing_adopted"] = True
    return base
