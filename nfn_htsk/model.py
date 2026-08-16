"""NFN-HTSK — Phase 7 architecture plus the four documented cures.

Identical to nfn.model.build_nfn except:
  cure 1  s_init = 1.0 · sqrt(d_eff)                      (HTSK)
  cure 2  r = ReLU(LayerNorm_rules(log-space firing))     (HTSK-LN-ReLU)
  cure 3  DropRule p=0.25 on the rule vector, train only  (MBGD-RDA)
  cure 4  membership centers c from per-fold train-only FCM

LayerNorm and Dropout initialise deterministically (ones/zeros, no RNG draws),
so the FiLM and twin-head Linear inits consume the same random stream as v0.
"""

from __future__ import annotations

import numpy as np

from btcb.constants import STAGE_S_COLS
from nfn.constants import (
    FILM_HIDDEN,
    FILM_M_DIM,
    LOG_EPS,
    MEMBERSHIP_C_INIT,
    MEMBERSHIP_S_MIN,
    N_FEATURES,
    N_INIT_PRIMITIVES,
    N_MEMBERSHIPS,
    N_PRIMITIVES,
    N_RULES,
)
from nfn_htsk.constants import (
    DROPRULE_P,
    HTSK_D_EFF,
    HTSK_S_INIT,
    LN_ELEMENTWISE_AFFINE,
    LN_EPS,
)


def _softplus_inv(y: float) -> float:
    y = float(y)
    return float(np.log(np.expm1(max(y, 1e-12))))


def build_nfn_htsk(seed: int, c_init: np.ndarray | None = None):
    """c_init: [J, K] FCM anchors (cure 4). None → frozen Phase-7 anchors."""
    import torch
    from torch import nn

    class NFNHTSK(nn.Module):
        def __init__(self, seed: int, c_init):
            super().__init__()
            g = torch.Generator()
            g.manual_seed(int(seed))
            n_j = int(N_FEATURES)
            n_k = int(N_MEMBERSHIPS)
            n_p = int(N_PRIMITIVES)
            n_r = int(N_RULES)
            if c_init is None:
                c0 = torch.tensor(MEMBERSHIP_C_INIT, dtype=torch.float32).view(1, n_k).repeat(n_j, 1)
                self.fcm_init = False
            else:
                arr = np.asarray(c_init, dtype=np.float32)
                if arr.shape != (n_j, n_k):
                    raise ValueError(f"c_init must be {(n_j, n_k)}, got {arr.shape}")
                c0 = torch.from_numpy(np.ascontiguousarray(arr))
                self.fcm_init = True
            self.c = nn.Parameter(c0.clone())
            # cure 1: s = s_min + softplus(s_raw); init s = 1.0 · sqrt(d_eff)
            s_raw0 = _softplus_inv(float(HTSK_S_INIT) - float(MEMBERSHIP_S_MIN))
            self.s_raw = nn.Parameter(torch.full((n_j, n_k), s_raw0))
            e_raw = torch.full((n_r, n_p), -12.0)
            for r in range(n_r):
                idx = torch.randperm(n_p, generator=g)[: int(N_INIT_PRIMITIVES)]
                e_raw[r, idx] = _softplus_inv(1.0)
            self.e_raw = nn.Parameter(e_raw)
            self.w = nn.Parameter(torch.zeros(n_r))
            # cure 2: LayerNorm across the rule dimension, then ReLU
            self.ln = nn.LayerNorm(n_r, eps=float(LN_EPS), elementwise_affine=bool(LN_ELEMENTWISE_AFFINE))
            # cure 3: DropRule (inverted dropout; nn.Dropout is a no-op in eval)
            self.droprule = nn.Dropout(p=float(DROPRULE_P))
            self.film = nn.Sequential(
                nn.Linear(int(FILM_M_DIM), int(FILM_HIDDEN)),
                nn.ReLU(),
                nn.Linear(int(FILM_HIDDEN), n_r * 2),
            )
            nn.init.zeros_(self.film[-1].weight)
            bias = torch.zeros(n_r * 2)
            bias[:n_r] = 1.0  # γ=1, β=0 at init
            self.film[-1].bias.data.copy_(bias)
            self.head_top = nn.Linear(n_r, 1)
            self.head_bot = nn.Linear(n_r, 1)
            nn.init.zeros_(self.head_top.bias)
            nn.init.zeros_(self.head_bot.bias)
            self.c_init = c0.detach().clone()
            self.s_init = torch.full((n_j, n_k), float(HTSK_S_INIT))
            self.feat_names = list(STAGE_S_COLS)

        def scales(self):
            import torch.nn.functional as F

            return float(MEMBERSHIP_S_MIN) + F.softplus(self.s_raw)

        def exponents(self):
            import torch.nn.functional as F

            return F.softplus(self.e_raw)

        def primitives(self, z):
            import torch

            s = self.scales().clamp(min=float(MEMBERSHIP_S_MIN))
            mu = torch.sigmoid((z.unsqueeze(-1) - self.c.unsqueeze(0)) / s.unsqueeze(0))
            mu = mu.reshape(z.shape[0], -1)
            return torch.cat([mu, 1.0 - mu], dim=-1)

        def firing(self, z):
            """Returns (r, u) — r = ReLU(LN(u)) post-cure, u = raw log-space firing."""
            import torch.nn.functional as F

            prim = self.primitives(z).clamp(min=0.0, max=1.0)
            e = self.exponents()
            logp = (prim + float(LOG_EPS)).log()
            u = logp @ e.t()  # log-space firing strength, [n, R]
            r = F.relu(self.ln(u))  # cure 2
            return r, u

        def forward(self, z, m):
            r, u = self.firing(z)
            r_used = self.droprule(r)  # cure 3 — identity in eval()
            if m.dim() == 1:
                m = m.unsqueeze(0).expand(z.shape[0], -1)
            gb = self.film(m)
            gamma, beta = gb.chunk(2, dim=-1)
            wt = gamma * self.w.unsqueeze(0) + beta
            h = r_used * wt
            logit_top = self.head_top(h).squeeze(-1)
            logit_bot = self.head_bot(h).squeeze(-1)
            return logit_top, logit_bot, {"r": r, "u": u, "gamma": gamma, "beta": beta, "h": h}

        def n_params(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

        def effective_d(self, thresh: float = 0.05) -> float:
            """Realized d_eff: mean number of primitives per rule with e > thresh."""
            e = self.exponents().detach().cpu().numpy()
            return float((e > float(thresh)).sum(axis=1).mean())

    return NFNHTSK(seed, c_init)


def htsk_init_record() -> dict:
    return {
        "d_eff_init": int(HTSK_D_EFF),
        "s_init": float(HTSK_S_INIT),
        "s_init_phase7": 1.0,
        "droprule_p": float(DROPRULE_P),
        "ln_eps": float(LN_EPS),
        "ln_affine": bool(LN_ELEMENTWISE_AFFINE),
    }
