"""Poh (2021) context-aware listwise ranker + RankGLU head. Analysis only."""

from __future__ import annotations

PROTOCOL = (
    "Walk-forward 18-fold listwise ranker on a point-in-time top-50 crypto universe. "
    "Soft Spearman IC loss. No LambdaRank/NDCG. No hyperparameter search on test folds. "
    "Five seeds; report mean and std. Each step vs its own vol-matched null. "
    "A1 (CS z-score, zero extra params) runs first and alone."
)

MAX_PARAMS = 100_000
DEFAULT_D = 64
DEFAULT_LOOKBACK = 60
DEFAULT_HORIZON = 1
DEFAULT_K = 8
DEFAULT_N_FOLDS = 18
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
