"""SPEX: segment-level basis forecasting with cross-variable mixing and day x week interaction.

For each variable i, with the window cut into a P x N matrix X~ (rows = phase within the day, columns = days):

  1. Basis extraction (TimeBase):        E  = X~ W_B + b_B                      in R^{P x R}
  2. Cross-variable correction:          E' = E + Delta E, where Delta E comes from embed -> CrossV (mixing across
                                         variables, DropFusion regularised) -> IntraV (shared FFN) -> zero-init
                                         projection back to P x R
  3. Segment forecasting:                Y  = E' W_F + b_F                      in R^{P x N'}
  4. Day x week interaction (new):       the last W weeks form typical weeks M_s (P x K, one column per weekday);
                                         Delta Y = sum_s (E' Q_s) * (M_s S)     in R^{P x N'}
                                         S (K x N', fixed 0/1) aligns every future day with its weekday, Q_s is
                                         zero-initialised. Y <- Y + Delta Y.
  5. Add the phase mean back, concatenate the N' columns and keep the first S steps.

Training is two-stage: stage 1 trains the TimeBase backbone (W_B, W_F); stage 2 freezes it and trains only the
correction branch and the day x week block. Every new output path starts at zero, so at the start of stage 2 SPEX
reproduces its backbone exactly.
"""

import torch
from torch import nn

from spex.layers.cross_v_block import CrossVBlock
from spex.layers.intra_v_block import IntraVBlock

from .timebase import PerChannelLinear, Segmented, orthogonal_loss


class DayWeekInteraction(nn.Module):
    """Day x week interaction block (Eq. W1-W2).

    W1: the last W*K segments are W weeks of K days; each week is flattened into one column of
        X_w in R^{KP x W}, and E_w = X_w W_Bw + b_Bw in R^{KP x R_w} gives R_w typical weeks (column s reshaped to
        M_s in R^{P x K}).
    W2: Delta Y = sum_s (E' Q_s) (*) (M_s S), with Q_s in R^{R x N'} zero-initialised and S[k, j] = 1 iff future day
        j falls on weekday k (counted from the end of the window, so no calendar input is needed).

    The implementation computes M_s S directly with one matrix product (no gather), which is the fast path on a
    single CPU thread.
    """

    def __init__(self, period: int, n_in: int, n_out: int, days: int, basis_num: int, rank: int = 2):
        super().__init__()
        self.P, self.K, self.W = period, days, n_in // days
        if self.W < 2:
            raise ValueError(f"window has {n_in} segments < 2 long cycles of {days} segments")
        self.week_basis = nn.Linear(self.W, rank)                                  # W_Bw, b_Bw
        self.Q = nn.Parameter(torch.zeros(basis_num, rank, n_out))
        # S[k, j] = [k = j mod K]: picks weekday k_j of the typical week for future day j (fixed, not trained)
        self.register_buffer("S", (torch.arange(days)[:, None] == torch.arange(n_out) % days).float(),
                             persistent=False)

    def forward(self, seg: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """seg: normalised segments [B, C, P, N]; e: corrected basis E' [B, C, P, R] -> Delta Y [B, C, P, N']."""
        B, C, P, N = seg.shape
        R, Rw, No = self.Q.shape
        n = B * C * P
        # (W_Bw (x) S): maps the last W*K days of each row straight to M_s S for every s, without reshaping
        sel = (self.week_basis.weight.t()[:, None, :, None] * self.S[None, :, None, :]).reshape(self.W * self.K,
                                                                                               Rw * No)
        weeks = torch.addmm(self.week_basis.bias.repeat_interleave(No), seg.reshape(n, N)[:, N - self.W * self.K:],
                            sel)                                                   # [n, R_w * N'] = M_s S
        prod = (e.reshape(n, R) @ self.Q.reshape(R, Rw * No)) * weeks              # (E' Q_s) (*) (M_s S)
        out = prod[:, :No]
        for s in range(1, Rw):
            out = out + prod[:, s * No:(s + 1) * No]
        return out.reshape(B, C, P, No)


class SPEX(Segmented):
    def __init__(self, num_vars: int, seq_len: int, pred_len: int, period: int = 24, basis_num: int = 6,
                 d_model: int = 64, p1: float = 0.1, p2: float = 0.1, hidden_ratio: float = 0.75,
                 ffn_ratio: float = 2.0, dropout: float = 0.1, period_norm: bool = True, individual: bool = False,
                 week_days: int = 7, week_rank: int = 2, **_):
        super().__init__(seq_len, pred_len, period)
        # week_days = K (segments per long cycle); 0 disables the day x week block.
        # (Module creation order is kept fixed so that a given seed reproduces the reported runs.)
        self.day_week = DayWeekInteraction(period, self.n_in, self.n_out, week_days, basis_num, week_rank) \
            if week_days else None
        self.period_norm = period_norm
        if individual:
            self.basis = PerChannelLinear(num_vars, self.n_in, basis_num)
            self.forecast = PerChannelLinear(num_vars, basis_num, self.n_out)
        else:
            self.basis = nn.Linear(self.n_in, basis_num)
            self.forecast = nn.Linear(basis_num, self.n_out)
        self.aux_loss = None
        feat = period * basis_num
        self.embed = nn.Linear(feat, d_model)
        self.cross = CrossVBlock(num_vars, d_model, p1=p1, p2=p2, hidden_ratio=hidden_ratio)
        self.intra = IntraVBlock(d_model, ffn_ratio=ffn_ratio, dropout=dropout)
        self.out = nn.Linear(d_model, feat)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def mix_parameters(self):
        """Parameters trained in stage 2 (everything except the TimeBase backbone)."""
        return [p for name, p in self.named_parameters()
                if name.split(".")[0] in ("embed", "cross", "intra", "out", "day_week")]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, L] -> [B, C, S]."""
        B, C, _ = x.shape
        seg, mean = self._normalize(self._segments(x), self.period_norm)          # [B, C, P, N]
        e = self.basis(seg)                                                       # E   [B, C, P, R]
        self.aux_loss = orthogonal_loss(e) if self.training else None
        h = self.intra(self.cross(self.embed(e.reshape(B, C, -1))))               # [B, C, D]
        e = e + self.out(h).reshape(e.shape)                                      # E'  = E + Delta E
        y = self.forecast(e)                                                      # Y   [B, C, P, N']
        if self.day_week is not None:
            y = y + self.day_week(seg, e)                                         # + Delta Y
        return self._merge(y + mean)                                              # [B, C, S]
