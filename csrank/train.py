"""Per-fold training. Early-stop on inner-val RankIC. No test-fold tuning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats

from baseline.seedutil import seed_everything
from csrank.data import Fold, SequenceCache, date_mask
from csrank.loss import soft_spearman_loss
from csrank.model import build_model, count_params


def _seed_torch(seed: int) -> None:
    seed_everything(int(seed))
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(False)


def _spearman_np(score: np.ndarray, y: np.ndarray, valid: np.ndarray) -> float:
    m = valid & np.isfinite(score) & np.isfinite(y)
    if int(m.sum()) < 5:
        return float("nan")
    a = score[m]
    b = y[m]
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return float("nan")
    res = stats.spearmanr(a, b)
    c = getattr(res, "correlation", None)
    if c is None:
        c = getattr(res, "statistic", np.nan)
    arr = np.asarray(c, dtype=float).reshape(-1)
    return float(arr[0]) if arr.size and np.isfinite(arr[0]) else float("nan")


def mean_rankic(scores: np.ndarray, y: np.ndarray, valid: np.ndarray) -> float:
    ics = []
    for i in range(scores.shape[0]):
        v = _spearman_np(scores[i], y[i], valid[i])
        if np.isfinite(v):
            ics.append(v)
    return float(np.mean(ics)) if ics else float("nan")


def _batch_tensors(cache: SequenceCache, idx: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(np.ascontiguousarray(cache.X[idx])).to(device)
    valid = torch.from_numpy(np.ascontiguousarray(cache.valid[idx])).to(device)
    y = torch.from_numpy(np.ascontiguousarray(cache.y[idx])).to(device)
    return x, valid, y


@dataclass
class FoldTrainResult:
    scores: np.ndarray
    n_params: int
    d_model: int
    best_epoch: int
    best_val_ic: float
    n_epochs: int


def train_fold(
    cache: SequenceCache,
    fold: Fold,
    cfg: dict,
    seed: int,
    device: str = "cpu",
) -> FoldTrainResult:
    torch.set_num_threads(2)
    _seed_torch(seed)
    tcfg = cfg["train"]
    model, n_params, d_used = build_model(cfg, n_feat=cache.n_feat)
    print(f"[csrank] fold={fold.fold_id} seed={seed} n_params={n_params} d={d_used}", flush=True)
    model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    fit_idx = date_mask(cache, fold.train_start, fold.train_fit_end)
    val_idx = date_mask(cache, fold.val_start, fold.val_end)
    test_idx = date_mask(cache, fold.test_start, fold.test_end)
    if len(fit_idx) < 20 or len(val_idx) < 5 or len(test_idx) < 5:
        raise RuntimeError(
            f"fold {fold.fold_id} split too small fit={len(fit_idx)} val={len(val_idx)} test={len(test_idx)}"
        )
    # Drop dates with too few labelled names.
    min_list = int(tcfg["min_list"])
    fit_ok = []
    for i in fit_idx:
        n = int((cache.valid[i] & np.isfinite(cache.y[i])).sum())
        if n >= min_list:
            fit_ok.append(int(i))
    fit_idx = np.asarray(fit_ok, dtype=np.int64)
    batch = int(tcfg["batch_dates"])
    tau = float(tcfg["soft_spearman_tau"])
    clip = float(tcfg["grad_clip"])
    patience = int(tcfg["patience"])
    best_state = None
    best_ic = -1e9
    best_ep = -1
    wait = 0
    max_epochs = int(tcfg["max_epochs"])

    def _eval(idx: np.ndarray) -> float:
        model.eval()
        ics = []
        with torch.no_grad():
            for s in range(0, len(idx), batch):
                sl = idx[s : s + batch]
                x, valid, y = _batch_tensors(cache, sl, device)
                pred = model(x, valid).detach().cpu().numpy()
                v = valid.detach().cpu().numpy()
                yy = y.detach().cpu().numpy()
                for b in range(pred.shape[0]):
                    ic = _spearman_np(pred[b], yy[b], v[b])
                    if np.isfinite(ic):
                        ics.append(ic)
        return float(np.mean(ics)) if ics else float("nan")

    for ep in range(max_epochs):
        model.train()
        rng = np.random.default_rng(int(seed) * 1000 + ep)
        order = rng.permutation(len(fit_idx))
        losses = []
        for s in range(0, len(order), batch):
            sl = fit_idx[order[s : s + batch]]
            x, valid, y = _batch_tensors(cache, sl, device)
            opt.zero_grad(set_to_none=True)
            pred = model(x, valid)
            loss = soft_spearman_loss(pred, y, valid, tau=tau, min_list=min_list)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_ic = _eval(val_idx)
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        print(
            f"[csrank] fold={fold.fold_id} seed={seed} ep={ep} loss={mean_loss:.4f} val_ic={val_ic:.4f}",
            flush=True,
        )
        if np.isfinite(val_ic) and val_ic > best_ic:
            best_ic = val_ic
            best_ep = ep
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_scores = np.zeros((len(test_idx), cache.X.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(test_idx), batch):
            sl = test_idx[s : s + batch]
            x, valid, _ = _batch_tensors(cache, sl, device)
            pred = model(x, valid).detach().cpu().numpy().astype(np.float32)
            test_scores[s : s + len(sl)] = pred
    return FoldTrainResult(
        scores=test_scores,
        n_params=int(n_params),
        d_model=int(d_used),
        best_epoch=int(best_ep),
        best_val_ic=float(best_ic),
        n_epochs=int(best_ep + 1 if best_ep >= 0 else 0),
    )


def predict_index(model, cache: SequenceCache, idx: np.ndarray, cfg: dict, device: str = "cpu") -> np.ndarray:
    batch = int(cfg["train"]["batch_dates"])
    model.eval()
    out = np.zeros((len(idx), cache.X.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            sl = idx[s : s + batch]
            x, valid, _ = _batch_tensors(cache, sl, device)
            out[s : s + len(sl)] = model(x, valid).detach().cpu().numpy().astype(np.float32)
    return out


def scores_to_long(
    cache: SequenceCache,
    idx: np.ndarray,
    scores: np.ndarray,
    fold_id: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for r, ti in enumerate(idx):
        dt = pd.Timestamp(cache.dates[ti])
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        else:
            dt = dt.tz_convert("UTC")
        dt = dt.normalize()
        for j in range(scores.shape[1]):
            if not cache.valid[ti, j]:
                continue
            rows.append(
                {
                    "date": dt,
                    "id": int(cache.ids[ti, j]),
                    "score": float(scores[r, j]),
                    "y": float(cache.y[ti, j]),
                    "ret1": float(cache.ret1[ti, j]),
                    "vol": float(cache.vol[ti, j]),
                    "fold_id": int(fold_id),
                    "seed": int(seed),
                }
            )
    return pd.DataFrame(rows)
