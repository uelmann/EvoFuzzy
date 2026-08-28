"""Five-stage permutation-equivariant ranker. No ticker / asset positional encodings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from csrank import MAX_PARAMS


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class CausalConv1d(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int):
        super().__init__()
        self.left = int(kernel - 1) * int(dilation)
        self.conv = nn.Conv1d(channels, channels, int(kernel), dilation=int(dilation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left, 0)))


class CausalResBlock(nn.Module):
    def __init__(self, d: int, kernel: int, dilation: int):
        super().__init__()
        self.conv = CausalConv1d(d, kernel, dilation)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + x)


class DilatedTCN(nn.Module):
    def __init__(self, n_feat: int, d: int, kernel: int = 3, dilations: tuple[int, ...] = (1, 2, 4, 8, 16)):
        super().__init__()
        self.proj = nn.Conv1d(n_feat, d, kernel_size=1)
        self.blocks = nn.ModuleList([CausalResBlock(d, kernel, dil) for dil in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x.transpose(1, 2))
        for blk in self.blocks:
            z = blk(z)
        return z[:, :, -1]


class GRUEncoder(nn.Module):
    def __init__(self, n_feat: int, d: int):
        super().__init__()
        self.gru = nn.GRU(n_feat, d, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, h = self.gru(x)
        return h[-1]


class RankGLU(nn.Module):
    """Xiao et al. 2026: score = W_s LN(h) + γ W_o [(W_v LN(h)) ⊙ σ(W_g LN(h))]."""

    def __init__(self, d: int, bottleneck: int = 12, gamma_init: float = 1.0):
        super().__init__()
        b = int(bottleneck)
        self.ln = nn.LayerNorm(d)
        self.lin = nn.Linear(d, 1)
        self.wv = nn.Linear(d, b)
        self.wg = nn.Linear(d, b)
        self.wo = nn.Linear(b, 1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.ln(h)
        linear = self.lin(z).squeeze(-1)
        gated = self.wv(z) * torch.sigmoid(self.wg(z))
        return linear + self.gamma * self.wo(gated).squeeze(-1)


def masked_cs_zscore(e: torch.Tensor, valid: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-date z-score on the asset axis. Invalid names excluded from mean/std."""
    w = valid.unsqueeze(-1).float()
    n = w.sum(dim=1).clamp_min(1.0)
    mu = (e * w).sum(dim=1, keepdim=True) / n.unsqueeze(-1)
    var = ((e - mu).square() * w).sum(dim=1, keepdim=True) / n.unsqueeze(-1)
    z = (e - mu) / (var.sqrt() + eps)
    return z.masked_fill(~valid.unsqueeze(-1), 0.0)


def masked_cs_rank(e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-dim ranks in [0, 1] among valid assets. Zero extra parameters."""
    B, N, D = e.shape
    out = torch.zeros_like(e)
    fill = e.masked_fill(~valid.unsqueeze(-1), -1e30)
    order = torch.argsort(fill, dim=1, stable=True)
    ranks = torch.argsort(order, dim=1).float()
    n = valid.sum(dim=1).clamp_min(2).float().unsqueeze(-1)
    out = (ranks / (n - 1.0)).masked_fill(~valid.unsqueeze(-1), 0.0)
    return out


def _topk_bottomk_mask(scores: torch.Tensor, valid: torch.Tensor, k: int) -> torch.Tensor:
    """True on top-K and bottom-K valid names. Hard selection (Poh stage 3)."""
    B, N = scores.shape
    n_valid = valid.sum(dim=1)
    k_use = torch.minimum(
        torch.full_like(n_valid, int(k)),
        (n_valid // 2).clamp_min(1),
    )
    neg = scores.masked_fill(~valid, -1e9)
    pos = (-scores).masked_fill(~valid, -1e9)
    top_idx = torch.topk(neg, k=min(int(k), N), dim=1).indices
    bot_idx = torch.topk(pos, k=min(int(k), N), dim=1).indices
    ctx = torch.zeros(B, N, dtype=torch.bool, device=scores.device)
    ar = torch.arange(B, device=scores.device).unsqueeze(1)
    # keep only the first k_use columns per row
    for b in range(B):
        kk = int(k_use[b].item())
        ctx[b, top_idx[b, :kk]] = True
        ctx[b, bot_idx[b, :kk]] = True
    ctx = ctx & valid
    return ctx


class ContextAwareRanker(nn.Module):
    """Shared temporal encoder → CS attention or z-score → optional Poh context → head."""

    def __init__(
        self,
        n_feat: int,
        d_model: int = 64,
        n_heads: int = 4,
        encoder: str = "gru",
        stage2: str = "attention",
        stage4: bool = False,
        head: str = "linear",
        context_k: int = 8,
        rankglu_bottleneck: int = 12,
        rankglu_gamma_init: float = 1.0,
        tcn_kernel: int = 3,
        tcn_dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
    ):
        super().__init__()
        if d_model % int(n_heads) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.encoder_kind = str(encoder).lower()
        self.stage2 = str(stage2).lower()
        self.stage4 = bool(stage4)
        self.head_kind = str(head).lower()
        self.context_k = int(context_k)
        if self.encoder_kind == "tcn":
            self.temporal = DilatedTCN(n_feat, d_model, kernel=tcn_kernel, dilations=tuple(tcn_dilations))
        elif self.encoder_kind == "gru":
            self.temporal = GRUEncoder(n_feat, d_model)
        else:
            raise ValueError(f"unknown encoder {encoder}")
        if self.stage2 == "attention":
            self.cs_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        else:
            self.cs_attn = None
        if self.stage4:
            self.pre_score = nn.Linear(d_model, 1)
            self.ctx_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        else:
            self.pre_score = None
            self.ctx_attn = None
        if self.head_kind == "rankglu":
            self.head = RankGLU(d_model, bottleneck=rankglu_bottleneck, gamma_init=rankglu_gamma_init)
        elif self.head_kind == "linear":
            self.head = nn.Linear(d_model, 1)
        else:
            raise ValueError(f"unknown head {head}")

    def _encode(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        h = x.reshape(B * N, L, F)
        e = self.temporal(h)
        e = e.reshape(B, N, self.d_model)
        return e.masked_fill(~valid.unsqueeze(-1), 0.0)

    def _cs_stage(self, e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.stage2 == "zscore":
            return masked_cs_zscore(e, valid)
        if self.stage2 == "rank":
            return masked_cs_rank(e, valid)
        if self.stage2 != "attention":
            raise ValueError(f"unknown stage2 {self.stage2}")
        # Never let padded slots attend as keys. Queries of padded slots are discarded after.
        pad = ~valid
        n = valid.sum(dim=1)
        out = torch.zeros_like(e)
        ok = n >= 2
        if bool(ok.any()):
            e_ok = e[ok]
            pad_ok = pad[ok]
            attn_out, _ = self.cs_attn(
                e_ok, e_ok, e_ok, key_padding_mask=pad_ok, need_weights=False
            )
            attn_out = attn_out + e_ok
            out[ok] = attn_out
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)

    def _context(self, e: torch.Tensor, valid: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        if not self.stage4:
            return e
        ctx = _topk_bottomk_mask(raw, valid, self.context_k)
        ignore = (~valid) | (~ctx)
        n_ctx = ctx.sum(dim=1)
        out = e.clone()
        ok = (n_ctx >= 1) & (valid.sum(dim=1) >= 2)
        if bool(ok.any()):
            e_ok = e[ok]
            ign = ignore[ok]
            # If a row ignored every key, skip (would NaN).
            all_ign = ign.all(dim=1)
            keep = ~all_ign
            if bool(keep.any()):
                attn_out, _ = self.ctx_attn(
                    e_ok[keep],
                    e_ok[keep],
                    e_ok[keep],
                    key_padding_mask=ign[keep],
                    need_weights=False,
                )
                mixed = e_ok.clone()
                mixed[keep] = attn_out + e_ok[keep]
                out[ok] = mixed
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x: (B, N, L, F), valid: (B, N) True = listed that date. Returns (B, N) scores."""
        e = self._encode(x, valid)
        e2 = self._cs_stage(e, valid)
        if self.stage4:
            raw = self.pre_score(e2).squeeze(-1)
            e3 = self._context(e2, valid, raw)
        else:
            e3 = e2
        if self.head_kind == "rankglu":
            scores = self.head(e3)
        else:
            scores = self.head(e3).squeeze(-1)
        return scores.masked_fill(~valid, 0.0)

    def assert_no_asset_identity(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                raise AssertionError("ticker/positional Embedding is forbidden on the asset axis")
        for name, _ in self.named_parameters():
            low = name.lower()
            if "pos" in low or "ticker" in low or "token_embed" in low:
                raise AssertionError(f"forbidden identity parameter {name}")


def build_model(cfg: dict, n_feat: int) -> tuple[ContextAwareRanker, int, int]:
    """Build under the 100k budget. Shrink d_model (keep heads) before dropping stages."""
    mcfg = cfg["model"]
    d = int(mcfg["d_model"])
    heads = int(mcfg["n_heads"])
    max_p = int(mcfg.get("max_params", MAX_PARAMS))
    last_err = None
    while d >= heads:
        try:
            model = ContextAwareRanker(
                n_feat=n_feat,
                d_model=d,
                n_heads=heads,
                encoder=str(mcfg["encoder"]),
                stage2=str(mcfg["stage2"]),
                stage4=bool(mcfg["stage4"]),
                head=str(mcfg["head"]),
                context_k=int(mcfg["context_k"]),
                rankglu_bottleneck=int(mcfg["rankglu_bottleneck"]),
                rankglu_gamma_init=float(mcfg["rankglu_gamma_init"]),
                tcn_kernel=int(mcfg.get("tcn_kernel", 3)),
                tcn_dilations=tuple(int(x) for x in mcfg.get("tcn_dilations", (1, 2, 4, 8, 16))),
            )
        except Exception as exc:
            last_err = exc
            d -= heads
            continue
        n = count_params(model)
        print(f"[csrank] n_params={n} d_model={d} max={max_p}", flush=True)
        if n <= max_p:
            model.assert_no_asset_identity()
            return model, n, d
        d -= heads
    raise RuntimeError(f"could not fit under {max_p} params (last={last_err})")
