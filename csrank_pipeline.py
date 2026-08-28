"""
CSRANK — Poh (2021) context-aware listwise ranker + RankGLU head.

BACKTEST / ANALYSIS ONLY. CPU only. Zero GPU. Frozen products untouched.
A1 runs first and alone.

Usage:
  modal run --detach --timestamps csrank_pipeline.py --step a1
  modal run --detach --timestamps csrank_pipeline.py --step a0
  modal run --detach --timestamps csrank_pipeline.py --step a2
  modal run --detach --timestamps csrank_pipeline.py --step a3
  modal run --detach --timestamps csrank_pipeline.py --step a4
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal

APP_NAME = "quant-csrank-poh-rankglu"
VOL_Q = "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy",
        "pandas==2.2.2",
        "pyarrow",
        "scipy",
        "matplotlib",
        "pyyaml",
        "pytest",
        "scikit-learn",
        "lightgbm",
    )
    .pip_install("torch", extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"})
    .add_local_python_source("baseline", "btcb", "csrank")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("tests", remote_path="/root/tests")
    .add_local_file("pytest.ini", remote_path="/root/pytest.ini")
    .add_local_file("reports/csrank_addendum.md", remote_path="/root/csrank_addendum.md")
)

app = modal.App(APP_NAME, image=image)
WORK = Path("/data/quant/btcb/csrank")
CMC_PANEL = Path("/data/quant/btcb/full/panel.parquet")
CMC_SHA = "c8062ed5d524584c1369e2dab1a075e51c1e6b7c2ad90982bf810ee76eb11249"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cfg_path(step: str) -> Path:
    p = Path("/root/configs") / f"csrank_{step}.yaml"
    return p if p.exists() else Path("configs") / f"csrank_{step}.yaml"


def _addendum() -> str:
    for p in (Path("/root/csrank_addendum.md"), Path("reports/csrank_addendum.md")):
        if p.exists():
            return p.read_text()
    raise RuntimeError("missing csrank addendum")


def _run_unit_tests() -> None:
    import pytest

    test_py = Path("/root/tests/test_csrank.py")
    if not test_py.exists():
        test_py = Path("tests/test_csrank.py")
    rc = pytest.main(["-q", str(test_py)])
    if rc != 0:
        raise RuntimeError(f"csrank unit tests failed rc={rc}")


@app.function(timeout=60 * 60 * 4, retries=0, volumes={"/data/quant": quant_vol}, cpu=4, memory=16384)
def seed_job(item: dict) -> dict:
    from csrank.config import load_config
    from csrank.run import run_seed

    step = str(item["step"])
    seed = int(item["seed"])
    cfg = load_config(_cfg_path(step))
    meta = json.loads(Path(item["meta_path"]).read_text())
    rec = run_seed(cfg, WORK, seed, meta=meta)
    quant_vol.commit()
    return rec


@app.function(timeout=60 * 60 * 8, retries=0, volumes={"/data/quant": quant_vol}, cpu=8, memory=32768)
def run_step_job(step: str) -> dict:
    from csrank.backtest import aggregate_seeds, attention_beats_zscore
    from csrank.config import feature_names, load_config
    from csrank.report import render_step_md, render_summary_table, write_json
    from csrank.run import _jsonable, _plot_step, prepare

    t0 = time.time()
    addendum = _addendum()
    if "A1 (CS z-score, zero extra params) runs first and alone." not in addendum:
        raise RuntimeError("addendum protocol line missing")
    _run_unit_tests()
    cfg = load_config(_cfg_path(step))
    step = str(cfg["step"])
    print(f"[csrank] STEP {step} CPU only; n_params printed per fold", flush=True)
    if not CMC_PANEL.exists():
        raise RuntimeError(f"missing panel {CMC_PANEL}")
    sha = _file_sha256(CMC_PANEL)
    print(f"[csrank] panel sha256={sha} match={sha == CMC_SHA}", flush=True)
    meta = prepare(cfg, WORK, panel_path=CMC_PANEL)
    meta_path = Path(meta["cache_dir"]) / "meta.json"
    quant_vol.commit()

    seeds = [int(s) for s in cfg["train"]["seeds"]]
    items = [{"step": step, "seed": s, "meta_path": str(meta_path)} for s in seeds]
    recs = list(seed_job.map(items))
    agg = aggregate_seeds(recs)
    extra = {
        "n_params": recs[0].get("n_params") if recs else None,
        "d_model": recs[0].get("d_model") if recs else None,
        "feat_cols": feature_names(cfg),
        "churn": (meta.get("extra") or {}).get("churn"),
        "n_dates": meta.get("n_dates"),
        "elapsed_sec": float(time.time() - t0),
        "panel_sha256": sha,
        "gpu_used": False,
    }
    rep_dir = Path("/data/quant/btcb/reports")
    chart_dir = Path("/data/quant/btcb/charts")
    for d in (rep_dir, chart_dir):
        d.mkdir(parents=True, exist_ok=True)
    md = render_step_md(step, cfg, agg, recs, extra, addendum)
    (rep_dir / f"csrank_{step}.md").write_text(md)
    payload = {"step": step, "config": cfg, "agg": _jsonable(agg), "per_seed": _jsonable(recs), "extra": _jsonable(extra)}
    write_json(rep_dir / f"csrank_{step}.json", payload)
    _plot_step(agg, recs, chart_dir, step)

    summary = {}
    for st in ("a1", "a0", "a2", "a3", "a4"):
        p = rep_dir / f"csrank_{st}.json"
        if p.exists():
            summary[st] = json.loads(p.read_text())
    table = render_summary_table(summary)
    if "a0" in summary and "a1" in summary:
        ok, msg = attention_beats_zscore(summary["a0"]["agg"], summary["a1"]["agg"])
        table += f"\nSTOP_LADDER={str(not ok).upper()}\nREASON={msg}\n"
        print(f"[csrank] attention_beats_zscore={ok} {msg}", flush=True)
        if not ok:
            print("[csrank] STOP: attention does not beat CS z-score clearly/stably. A2+ not run.", flush=True)
    (rep_dir / "csrank_poh_rankglu.md").write_text(table)
    quant_vol.commit()
    print(
        f"[csrank] STEP {step} DONE RankIC={agg['rankic_mean']['mean']:.4f}±{agg['rankic_mean']['std']:.4f} "
        f"beats_null={agg['beats_own_null']} n_params={extra.get('n_params')} "
        f"elapsed={time.time()-t0:.1f}s gpu=false nothing_adopted=true",
        flush=True,
    )
    return {
        "step": step,
        "rankic_mean": agg["rankic_mean"],
        "rankic_nw_t": agg["rankic_nw_t"],
        "beats_own_null": agg.get("beats_own_null"),
        "n_params": extra.get("n_params"),
        "elapsed_sec": extra.get("elapsed_sec"),
        "gpu_used": False,
    }


@app.local_entrypoint()
def main(step: str = "a1"):
    print(f"[local] CSRANK step={step} (detach-safe spawn)...", flush=True)
    fc = run_step_job.spawn(step)
    print("[local] spawned run_step_job; waiting", flush=True)
    summary = fc.get()
    import shutil
    import subprocess

    art = Path("artifacts")
    pulls = [
        (f"reports/csrank_{step}.md", "reports"),
        (f"reports/csrank_{step}.json", "reports"),
        ("reports/csrank_poh_rankglu.md", "reports"),
        (f"charts/csrank_{step}_rankic.png", "charts"),
        (f"charts/csrank_{step}_decile.png", "charts"),
    ]
    for remote, kind in pulls:
        name = Path(remote).name
        dest = art / kind / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = f"/data/quant/btcb/{remote}"
        subprocess.run(["modal", "volume", "get", VOL_Q, src, str(dest), "--force"], check=False)
        local = Path("reports" if kind == "reports" else "charts") / name
        if dest.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, local)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print(f"[local] DONE step={step}", flush=True)
