import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch as t
from torch import nn

from tensors.tensor_decompositions import TensorizedMatrix
from tensors.utils import build_matrix


@dataclass
class TensorLinearConfig:
    """
    Tensorized linear layer configuration.

    Parameters:
        name: name of the tensor decomposition ("kron" | "tt" | "ttm")
        in_modes: input modes of the tensorized weight matrix
        out_modes: output modes of the tensorized weight matrix
        R: int or sequence of ranks for the tensor decomposition
        std: std of the entries of W at init
    """

    name: str
    in_modes: Sequence[int]
    out_modes: Sequence[int]
    R: int | Sequence[int]
    bias: bool = True
    std: float | None = None


class TensorLinear(nn.Module):
    """
    Linear layer y = x @ W + b with W stored as a TensorizedMatrix.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        cfg: TensorLinearConfig,
        *,
        device: t.device | str | None = None,
        dtype: t.dtype | None = None,
    ) -> None:
        super().__init__()
        if (
            math.prod(cfg.in_modes) != in_features
            or math.prod(cfg.out_modes) != out_features
        ):
            raise ValueError(
                f"Modes {tuple(cfg.in_modes)}, {tuple(cfg.out_modes)} don't match ({in_features}, {out_features})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.cfg = cfg
        self.weight: TensorizedMatrix = build_matrix(
            cfg.name,
            cfg.in_modes,
            cfg.out_modes,
            cfg.R,
            std=cfg.std,
            device=device,
            dtype=dtype,
        )
        self.bias: nn.Parameter | None
        if cfg.bias:
            G = self.weight.cores[0]
            self.bias = nn.Parameter(
                t.zeros(out_features, device=G.device, dtype=G.dtype)
            )
        else:
            self.register_parameter("bias", None)

    def reset_parameters(self) -> None:
        self.weight.reset_parameters()
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: t.Tensor) -> t.Tensor:
        y = self.weight.matvec(x)
        return y if self.bias is None else y + self.bias

    def to_matrix(self) -> t.Tensor:
        return self.weight.to_matrix()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @t.no_grad()
    def to_linear(self) -> nn.Linear:
        """Conversion into an equivalent nn.Linear."""
        W = self.to_matrix()
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=W.device,
            dtype=W.dtype,
        )
        linear.weight.copy_(W.T)
        if linear.bias is not None and self.bias is not None:
            linear.bias.copy_(self.bias)
        return linear

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"decomposition={self.cfg.name!r}, bias={self.bias is not None}"
        )
