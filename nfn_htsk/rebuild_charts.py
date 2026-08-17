"""Regenerate the two Phase 7.e distribution charts faithfully, from saved parameters.

The in-run versions plotted per-cell means (firing) and raw counts (epochs), which
misrepresent both comparisons. This recomputes the true per-sample x rule firing
distribution and a density-normalized epoch histogram including Phase 7.c.

Recomputes NO metric and NO verdict — presentation only.

    python -m nfn_htsk.rebuild_charts <pack.npz> <meta_dir> <out_dir>

`meta_dir` holds v0_s{seed}_f{fold}.json (Phase 7 per-fold metas) and
v2_s{seed}_f{fold}.json (Phase 7.e per-fold metas), pulled from the volume.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nfn.data import load_pack
from nfn_htsk.diag import firing_from_params, rows_for_dates

DIAG_FOLDS = (19, 23, 27)
SEEDS = (42, 43, 44)
MAX_ROWS = 6000


def _holdout_ids(meta: dict, n_dates: int) -> np.ndarray:
    """The trainer used the last n_holdout dates of the fold train window."""
    n_ho = int(meta.get("n_holdout_dates") or 120)
    end = int(meta.get("n_train_dates") or 0) + n_ho
    ids = np.arange(max(0, end - n_ho), end, dtype=np.int64)
    return ids[ids < n_dates]


def _firing_v0(pack, meta: dict, ho_ids: np.ndarray) -> np.ndarray:
    mem = meta["membership"]
    idx = rows_for_dates(pack, ho_ids, max_rows=MAX_ROWS)
    r, _u = firing_from_params(
        np.asarray(pack.z, float)[idx],
        np.asarray(mem["c"], float),
        np.asarray(mem["s"], float),
        np.asarray(meta["exponents"], float),
    )
    return r.ravel()


def _firing_v2(pack, meta: dict, ho_ids: np.ndarray) -> np.ndarray:
    """r = ReLU(LayerNorm(u)). The LN affine is not carried in the meta json, so the
    identity affine (its initialization) is used; this is a distribution plot, not a
    metric, and every metric in the report came from the in-run model itself."""
    mem = meta["membership"]
    idx = rows_for_dates(pack, ho_ids, max_rows=MAX_ROWS)
    z = np.asarray(pack.z, float)[idx]
    c = np.asarray(mem["c"], float)
    s = np.maximum(np.asarray(mem["s"], float), 1e-6)
    mu = 1.0 / (1.0 + np.exp(-np.clip((z[:, :, None] - c[None]) / s[None], -60, 60)))
    flat = mu.reshape(len(z), -1)
    prim = np.clip(np.concatenate([flat, 1.0 - flat], axis=1), 0.0, 1.0)
    u = np.log(prim + 1e-6) @ np.asarray(meta["exponents"], float).T
    un = (u - u.mean(1, keepdims=True)) / (u.std(1, keepdims=True) + 1e-5)
    return np.maximum(un, 0.0).ravel()


def plot_firing(pack, meta_dir: Path, out: Path) -> None:
    v0_parts, v2_parts = [], []
    for fold in DIAG_FOLDS:
        for seed in SEEDS:
            p0 = meta_dir / f"v0_s{seed}_f{fold}.json"
            p2 = meta_dir / f"v2_s{seed}_f{fold}.json"
            if not (p0.exists() and p2.exists()):
                continue
            m0, m2 = json.loads(p0.read_text()), json.loads(p2.read_text())
            ho = _holdout_ids(m2, len(pack.dates))
            if len(ho) < 5:
                continue
            v0_parts.append(_firing_v0(pack, m0, ho))
            v2_parts.append(_firing_v2(pack, m2, ho))
    v0, v2 = np.concatenate(v0_parts), np.concatenate(v2_parts)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, v, name, col in (
        (axes[0], v0, "Phase 7 v0   r = exp(log-firing)", "#c44"),
        (axes[1], v2, "Phase 7.e v2   r = ReLU(LN(log-firing))", "#2a6"),
    ):
        ax.hist(np.log10(v[v > 0]), bins=80, color=col, alpha=0.85)
        ax.set_title(
            f"{name}\nper-sample x rule firing, n={v.size:,}  "
            f"exactly-zero share={float((v <= 0).mean()):.3f}",
            fontsize=9,
        )
        ax.set_xlabel("log10 firing strength")
        ax.set_ylabel("count")
        ax.axvline(np.log10(1e-4), color="k", ls=":", lw=1.2)
        ax.text(
            np.log10(1e-4), ax.get_ylim()[1] * 0.92, " dead-rule threshold 1e-4", fontsize=7.5, va="top"
        )
    fig.suptitle(
        "Firing-strength distribution at the selected epoch — neither model is saturated", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"v0 n={v0.size} zero%={100 * (v0 <= 0).mean():.2f} median={np.median(v0):.3e}")
    print(f"v2 n={v2.size} zero%={100 * (v2 <= 0).mean():.2f} median={np.median(v2):.3e}")


def plot_epochs(p7e_json: Path, p7c_json: Path, p7_json: Path, out: Path) -> None:
    def epochs(path: Path, key: str) -> list[float]:
        if not path.exists():
            return []
        blob = json.loads(path.read_text())
        vals = []
        for h in blob.get("hygiene") or []:
            if h.get("status") not in (None, "ok"):
                continue
            e = h.get(key, h.get("best_epoch"))
            if e is not None:
                vals.append(float(e))
        return vals

    series = [
        (epochs(p7_json, "best_epoch"), "Phase 7 v0", "#c44"),
        (epochs(p7c_json, "selected_epoch"), "Phase 7.c v1", "#d90"),
        (epochs(p7e_json, "selected_epoch"), "Phase 7.e v2 (HTSK)", "#2a6"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bins = np.arange(0.5, 41.5, 1.0)
    for vals, lab, col in series:
        if not vals:
            continue
        ax.hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.5,
            color=col,
            label=f"{lab}  n={len(vals)}  mean={np.mean(vals):.2f}",
        )
    ax.axvline(8.0, color="#222", ls="--", lw=1.3, label="PATHOLOGY-CURED bar = 8")
    ax.set_xlabel("selected epoch")
    ax.set_ylabel("density (share of cells)")
    ax.set_title("best_epoch distribution — v1 craft alone clears the bar, the four cures pull it back")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    pack_path = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/p7edata/pack.npz")
    meta_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/p7edata")
    out_dir = Path(sys.argv[3] if len(sys.argv) > 3 else "charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = load_pack(pack_path)
    plot_firing(pack, meta_dir, out_dir / "btcb_phase7e_firing_hist.png")
    plot_epochs(
        Path("reports/btcb_phase7e_nfn_htsk.json"),
        Path("reports/btcb_phase7c_nfn_v1.json"),
        Path("reports/btcb_phase7_nfn.json"),
        out_dir / "btcb_phase7e_epochs.png",
    )
    print("charts rebuilt")


if __name__ == "__main__":
    main()
