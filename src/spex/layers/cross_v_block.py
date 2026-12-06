"""Cross-variable mixing with DropFusion (DropEdge on the weights + DropNeuron on the outputs)."""

import torch
from torch import nn
from torch.nn import functional as F


class DropFusionLinear(nn.Module):
    """Linear layer with DropEdge (probability p1, on the weight matrix) and DropNeuron (probability p2, on the
    output units). Both masks are rescaled during training and switched off at evaluation."""

    def __init__(self, in_features: int, out_features: int, p1: float = 0.5, p2: float = 0.5, bias: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.p1, self.p2 = p1, p2
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            m1 = torch.bernoulli(torch.full_like(self.weight, 1.0 - self.p1))
            out = F.linear(x, (self.weight * m1) / (1.0 - self.p1 + 1e-8), self.bias)
            m2 = torch.bernoulli(torch.full(out.shape, 1.0 - self.p2, device=out.device, dtype=out.dtype))
            return (out * m2) / (1.0 - self.p2 + 1e-8)
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, p1(edge)={self.p1}, p2(neuron)={self.p2}"


class CrossVBlock(nn.Module):
    """Mixes information across the C variables: LN -> C -> C' -> C with DropFusion, plus a residual from LN(x).

    C' = max(1, int(hidden_ratio * C)).
    """

    def __init__(self, num_vars: int, d_model: int, p1: float = 0.5, p2: float = 0.5, hidden_ratio: float = 0.75):
        super().__init__()
        c_hidden = max(1, int(num_vars * hidden_ratio))
        self.norm = nn.LayerNorm(d_model)
        self.df_linear1 = DropFusionLinear(num_vars, c_hidden, p1=p1, p2=p2)
        self.df_linear2 = DropFusionLinear(c_hidden, num_vars, p1=p1, p2=p2)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, D] -> [B, C, D]."""
        x = self.norm(x)
        y = self.df_linear2(self.activation(self.df_linear1(x.transpose(1, 2)))).transpose(1, 2)
        return y + x
