from collections.abc import Callable, Sequence

import torch as t

from tensors.tensor_decompositions import (
    KronMatrix,
    TensorizedMatrix,
    TTMatrix,
    TTMMatrix,
)

Device = t.device | str | None


MATRIX_CLS: dict[str, type[TensorizedMatrix]] = {
    "kron": KronMatrix,
    "tt": TTMatrix,
    "ttm": TTMMatrix,
}


def build_matrix(
    name: str,
    in_modes: Sequence[int],
    out_modes: Sequence[int],
    R: int | Sequence[int],
    *,
    std: float | None = None,
    device: Device = None,
    dtype: t.dtype | None = None,
) -> TensorizedMatrix:
    """
    Build a factorized matrix of the given decomposition name.
    """
    if name not in MATRIX_CLS:
        raise ValueError(
            f"Unknown decomposition {name!r}, expected one of {list(MATRIX_CLS)}"
        )
    cls: Callable[..., TensorizedMatrix] = MATRIX_CLS[name]
    return cls(in_modes, out_modes, R, std=std, device=device, dtype=dtype)
