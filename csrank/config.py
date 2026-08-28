"""YAML config with frozen defaults. No test-fold tuning knobs besides the ablation flags."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from csrank import (
    DEFAULT_D,
    DEFAULT_HORIZON,
    DEFAULT_K,
    DEFAULT_LOOKBACK,
    DEFAULT_N_FOLDS,
    DEFAULT_SEEDS,
    MAX_PARAMS,
)

ROOT = Path(__file__).resolve().parents[1]


def _defaults() -> dict[str, Any]:
    return {
        "step": "a1",
        "description": "",
        "data": {
            "panel": "/data/quant/btcb/full/panel.parquet",
            "universe_n": 50,
            "lookback": DEFAULT_LOOKBACK,
            "min_lookback": DEFAULT_LOOKBACK,
            "horizon": DEFAULT_HORIZON,
            "usable_from": "2017-09-30",
            "n_folds": DEFAULT_N_FOLDS,
            "min_train_days": 730,
            "inner_val_days": 90,
            "embargo_extra": 3,
            "return_horizons": [1, 5, 10, 21],
            "yz_window": 20,
            "volume_norm_window": 20,
            "feature_clip": 10.0,
            "pit_dv_window": 30,
            "pit_dv_min_periods": 10,
        },
        "model": {
            "encoder": "gru",
            "d_model": DEFAULT_D,
            "n_heads": 4,
            "tcn_kernel": 3,
            "tcn_dilations": [1, 2, 4, 8, 16],
            "context_k": DEFAULT_K,
            "stage2": "zscore",
            "stage4": False,
            "head": "linear",
            "rankglu_bottleneck": 12,
            "rankglu_gamma_init": 1.0,
            "max_params": MAX_PARAMS,
        },
        "train": {
            "seeds": list(DEFAULT_SEEDS),
            "lr": 0.001,
            "weight_decay": 0.0001,
            "batch_dates": 16,
            "max_epochs": 30,
            "patience": 8,
            "grad_clip": 1.0,
            "soft_spearman_tau": 1.0,
            "min_list": 10,
        },
        "backtest": {
            "n_side": 5,
            "cost_bps": 10.0,
            "target_vol": 0.15,
            "vol_span": 63,
            "max_leverage": 2.0,
            "n_null": 15,
            "null_shuffle_seeds": list(range(101, 116)),
            "ann": 365,
        },
    }


def _deep_update(base: dict, extra: dict) -> dict:
    out = deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None) -> dict[str, Any]:
    cfg = _defaults()
    if path is None:
        return cfg
    p = Path(path)
    if not p.is_absolute():
        cand = ROOT / p
        p = cand if cand.exists() else p
    blob = yaml.safe_load(p.read_text()) or {}
    if not isinstance(blob, dict):
        raise ValueError(f"config {p} is not a mapping")
    return _deep_update(cfg, blob)


def config_path_for_step(step: str) -> Path:
    return ROOT / "configs" / f"csrank_{step}.yaml"


def feature_names(cfg: dict) -> list[str]:
    data = cfg["data"]
    names = [f"ret_{int(h)}" for h in data["return_horizons"]]
    names.append(f"yz_vol_{int(data['yz_window'])}")
    names.append("range_norm")
    names.append("vol_norm")
    return names
