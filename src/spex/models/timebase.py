"""TimeBase backbone (Huang et al., ICML 2025): segment-level basis extraction and forecasting.

A window of length L is cut into N segments of length P (one segment = one period, e.g. one day of hourly data),
giving a P x N matrix per variable. A shared linear map N -> R extracts R basis segments, and a second linear map
R -> N' produces the N' future segments. SPEX uses this as its frozen stage-1 backbone.
"""

import math

import torch
from torch import nn


class PerChannelLinear(nn.Module):
    """A separate linear map for every channel, applied to the last axis of x [B, C, P, in]."""

    def __init__(self, channels: int, in_features: int, out_features: int):
        super().__init__()
        bound = 1 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(channels, out_features, in_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(channels, out_features).uniform_(-bound, bound))

    def forward(self, x):
        return torch.einsum("bcpi,coi->bcpo", x, self.weight) + self.bias[None, :, None, :]


def orthogonal_loss(basis: torch.Tensor) -> torch.Tensor:
    """Frobenius norm of the off-diagonal part of the Gram matrix E^T E (E: [..., P, R]), averaged."""
    gram = basis.transpose(-2, -1) @ basis
    off = gram - torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
    return torch.linalg.matrix_norm(off).mean()


class Segmented(nn.Module):
    """Shared segmentation logic: left-pad to N*P, reshape to [B, C, P, N] (phase x segment) and back."""

    def __init__(self, seq_len: int, pred_len: int, period: int):
        super().__init__()
        self.seq_len, self.pred_len, self.period = seq_len, pred_len, period
        self.n_in, self.n_out = math.ceil(seq_len / period), math.ceil(pred_len / period)
        self.pad = self.n_in * period - seq_len

    def _segments(self, x):
        B, C, _ = x.shape
        if self.pad:   # pad with the values of the next segment, as in the TimeBase paper
            x = torch.cat([x[..., self.period - self.pad:self.period], x], -1)
        return x.reshape(B, C, self.n_in, self.period).transpose(2, 3)          # [B, C, P, N]

    def _merge(self, y):
        B, C = y.shape[:2]
        return y.transpose(2, 3).reshape(B, C, -1)[..., :self.pred_len]        # [B, C, S]

    @staticmethod
    def _normalize(seg, period_norm):
        """Subtract the per-phase mean over the N segments (period norm) or the window mean."""
        mean = seg.mean(-1, keepdim=True) if period_norm else seg.mean((-2, -1), keepdim=True)
        return seg - mean, mean

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TimeBase(Segmented):
    """TimeBase as in the official code (github.com/hqh0728/TimeBase): period norm, optional per-channel linear maps
    and an orthogonality loss on the basis (exposed as ``aux_loss`` during training)."""

    def __init__(self, num_vars: int, seq_len: int, pred_len: int, period: int = 24, basis_num: int = 6,
                 period_norm: bool = True, individual: bool = False, **_):
        super().__init__(seq_len, pred_len, period)
        self.period_norm = period_norm
        if individual:
            self.basis = PerChannelLinear(num_vars, self.n_in, basis_num)
            self.forecast = PerChannelLinear(num_vars, basis_num, self.n_out)
        else:
            self.basis = nn.Linear(self.n_in, basis_num)          # basis extraction: N segments -> R bases
            self.forecast = nn.Linear(basis_num, self.n_out)      # segment forecasting: R bases -> N' segments
        self.aux_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, L] -> [B, C, S]."""
        seg, mean = self._normalize(self._segments(x), self.period_norm)
        e = self.basis(seg)                                                       # [B, C, P, R]
        self.aux_loss = orthogonal_loss(e) if self.training else None
        return self._merge(self.forecast(e) + mean)
