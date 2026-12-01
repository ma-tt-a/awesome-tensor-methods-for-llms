"""General class for all Tensor Adapters."""

import math
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

import torch as t
from aenum import extend_enum  # type: ignore[import-untyped]
from peft import PeftConfig, PeftType
from peft.mapping import (
    PEFT_TYPE_TO_CONFIG_MAPPING,
    PEFT_TYPE_TO_PREFIX_MAPPING,
    PEFT_TYPE_TO_TUNER_MAPPING,
)
from peft.tuners.tuners_utils import (
    BaseTuner,
    BaseTunerLayer,
    check_adapters_to_merge,
)
from peft.utils import register_peft_method
from torch import nn
from transformers.pytorch_utils import Conv1D

from tensors.tensor_decompositions import _tt_ranks
from tensors.tensor_layers import TensorLinear, TensorLinearConfig

__all__ = [
    "TensorAdapterConfig",
    "TensorAdapterLayer",
    "TensorAdapterModel",
    "register_tensor_adapters",
]


@dataclass
class TensorAdapterConfig(PeftConfig):
    """Tensorized adapter configuration; standard PEFT settings are inherited.

    Parameters:
        name: decomposition ("kron", "tt", or "ttm").
        in_modes: factorization of the input dimension of each target layer.
        out_modes: factorization of the output dimension of each target layer.
        R: Kronecker rank, or TT/TTM rank(s), including boundary ranks for a list.
        std: positive initialization std before zeroing the final core.
        target_modules: module suffixes, a regex, or PEFT's "all-linear" selector.
        modules_to_save: additional modules to train and save in full, e.g. a head.
        layer_configs: overrides of in_modes, out_modes, R, or std keyed by
            exact module names or dotted suffixes. The longest match wins.

    Examples:
        Shared modes with rank/std overrides for selected layers:

            config = TensorAdapterConfig(
                name="kron",
                in_modes=[24, 32],
                out_modes=[24, 32],
                R=8,
                target_modules=["query", "value"],
                layer_configs={
                    "value": {"R": 4},
                    "encoder.layer.0.attention.self.value": {
                        "R": 16,
                        "std": 0.02,
                    },
                },
            )

        Here query layers use R=8, value layers use R=4, and the value layer
        in encoder.layer.0 uses R=16 and std=0.02. Matching entries are not
        merged: the longest match overrides the shared settings directly.

        Different layer shapes without shared in_modes/out_modes:

            config = TensorAdapterConfig(
                name="ttm",
                R=8,
                target_modules=["up_proj", "down_proj"],
                layer_configs={
                    "up_proj": {
                        "in_modes": [24, 32],   # 768 input features
                        "out_modes": [48, 64],  # 3072 output features
                    },
                    "down_proj": {
                        "in_modes": [48, 64],
                        "out_modes": [24, 32],
                    },
                },
            )

        Without shared modes, every selected layer needs a matching entry.
        layer_configs does not select layers; target_modules controls selection.
    """

    name: Literal["kron", "tt", "ttm"] = "kron"
    in_modes: list[int] = field(default_factory=list)
    out_modes: list[int] = field(default_factory=list)
    R: int | list[int] = 1
    std: float | None = None
    target_modules: list[str] | str | None = None
    modules_to_save: list[str] | None = None
    layer_configs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Set the registered PEFT type and validate tensorization parameters."""
        super().__post_init__()
        self.peft_type = PeftType("TENSOR")
        if self.layer_configs:
            allowed = {"in_modes", "out_modes", "R", "std"}
            for pattern, overrides in self.layer_configs.items():
                if (
                    not isinstance(pattern, str)
                    or not pattern
                    or any(not part for part in pattern.split("."))
                ):
                    raise ValueError(
                        "layer_configs keys must be nonempty dotted module names"
                    )
                if not isinstance(overrides, dict) or set(overrides) - allowed:
                    raise ValueError(
                        f"layer_configs overrides must use only {sorted(allowed)}"
                    )
                # Validate each entry with common defaults, without recursive overrides.
                replace(self, layer_configs={}, **overrides)
            if not self.in_modes and not self.out_modes:
                return
        if self.name not in ("kron", "tt", "ttm"):
            raise ValueError(f"Unknown decomposition: {self.name}")
        if not self.in_modes or len(self.in_modes) != len(self.out_modes):
            raise ValueError("in_modes and out_modes must have equal positive length")
        if any(
            type(mode) is not int or mode < 1
            for mode in (*self.in_modes, *self.out_modes)
        ):
            raise ValueError("Modes must be positive integers")
        if isinstance(self.R, bool) or (
            not isinstance(self.R, int)
            and (
                not isinstance(self.R, (list, tuple))
                or any(type(rank) is not int for rank in self.R)
            )
        ):
            raise ValueError("R must be an integer or a list of integer ranks")
        if self.name == "kron":
            if len(self.in_modes) != 2 or not isinstance(self.R, int) or self.R < 1:
                raise ValueError(
                    "Kronecker adapters require two modes per side and R >= 1"
                )
        else:
            order = len(self.in_modes) * (2 if self.name == "tt" else 1)
            _tt_ranks(self.R, order)
        if self.std is not None and (not math.isfinite(self.std) or self.std <= 0):
            raise ValueError("std must be finite and positive")
        if self.target_modules is not None and (
            not isinstance(self.target_modules, (list, str))
            or not self.target_modules
            or (
                isinstance(self.target_modules, list)
                and any(
                    not isinstance(name, str) or not name
                    for name in self.target_modules
                )
            )
        ):
            raise ValueError(
                "target_modules must be a nonempty list of names or a regex"
            )

    def for_module(self, module_name: str) -> "TensorAdapterConfig":
        """Resolve the most specific override, falling back to the common settings."""
        if not self.layer_configs:
            return self
        matches = [
            pattern
            for pattern in self.layer_configs
            if module_name == pattern or module_name.endswith(f".{pattern}")
        ]
        if not matches and not self.in_modes:
            raise ValueError(f"No tensor modes configured for module {module_name!r}")
        overrides = self.layer_configs[max(matches, key=len)] if matches else {}
        targets = self.target_modules
        if targets is not None and not isinstance(targets, str):
            targets = list(targets)
        return replace(self, target_modules=targets, layer_configs={}, **overrides)


class TensorAdapterLayer(nn.Module, BaseTunerLayer):
    """Wrap a Linear layer with named TensorLinear updates."""

    adapter_layer_names = ("tensor_adapter",)

    base_layer: nn.Module
    tensor_adapter: nn.ModuleDict
    in_features: int
    out_features: int

    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        config: TensorAdapterConfig,
    ) -> None:
        """Retain the base layer and initialize its first named adapter."""
        super().__init__()
        if not isinstance(base_layer, (nn.Linear, Conv1D)) or isinstance(
            base_layer, BaseTunerLayer
        ):
            raise TypeError(
                "Tensor adapters support unquantized nn.Linear and Conv1D layers"
            )
        if not base_layer.weight.is_floating_point():
            raise TypeError("Tensor adapters require floating-point base weights")
        self.base_layer = base_layer
        if isinstance(base_layer, nn.Linear):
            self.in_features = base_layer.in_features
            self.out_features = base_layer.out_features
        else:
            self.in_features, self.out_features = base_layer.weight.shape
        self.tensor_adapter = nn.ModuleDict()
        self.merged_adapters = []
        self._active_adapter = adapter_name
        self._disable_adapters = False
        self.update_layer(adapter_name, config)
        self.base_layer.requires_grad_(False)

    def update_layer(
        self,
        adapter_name: str,
        config: TensorAdapterConfig,
    ) -> None:
        """Add a zero-initialized adapter without changing existing adapters' state."""
        if adapter_name in self.tensor_adapter:
            raise ValueError(f"Adapter {adapter_name!r} already exists on this layer")
        weight = cast(t.Tensor, self.get_base_layer().weight)
        adapter = TensorLinear(
            self.in_features,
            self.out_features,
            TensorLinearConfig(
                config.name,
                config.in_modes,
                config.out_modes,
                config.R,
                bias=False,
                std=config.std,
            ),
            device=weight.device,
            dtype=weight.dtype,
        )
        # Zero exactly one last core
        nn.init.zeros_(adapter.weight.cores[-1])
        adapter.requires_grad_(
            adapter_name in self.active_adapters
            and not config.inference_mode
            and not self.disable_adapters
        )
        adapter.train(self.training)
        self.tensor_adapter[adapter_name] = adapter

    def forward(self, x: t.Tensor, *args: Any, **kwargs: Any) -> t.Tensor:
        """Return the base output plus active updates, preserving the output dtype."""
        if self.disable_adapters and self.merged:
            self.unmerge()
        result = self.base_layer(x, *args, **kwargs)
        if self.disable_adapters or self.merged:
            return result
        for name in self.active_adapters:
            if name in self.tensor_adapter:
                adapter = cast(TensorLinear, self.tensor_adapter[name])
                adapter_input = x.to(dtype=adapter.weight.cores[0].dtype)
                result = result + adapter(adapter_input).to(dtype=result.dtype)
        return result

    def get_delta_weight(self, adapter_name: str) -> t.Tensor:
        """Materialize an update in the base layer's weight orientation."""
        adapter = cast(TensorLinear, self.tensor_adapter[adapter_name])
        delta = adapter.to_matrix()
        return delta.T if isinstance(self.get_base_layer(), nn.Linear) else delta

    @t.no_grad()
    def merge(
        self,
        safe_merge: bool = False,
        adapter_names: list[str] | None = None,
    ) -> None:
        """Add selected updates to the frozen base weight for inference."""
        weight = cast(t.Tensor, self.get_base_layer().weight)
        for name in check_adapters_to_merge(self, adapter_names):
            if name not in self.tensor_adapter:
                continue
            merged_weight = weight + self.get_delta_weight(name).to(weight.dtype)
            if safe_merge and not t.isfinite(merged_weight).all():
                raise ValueError(f"Non-finite weights when merging adapter {name!r}")
            weight.copy_(merged_weight)
            self.merged_adapters.append(name)

    @t.no_grad()
    def unmerge(self) -> None:
        """Subtract merged updates in reverse order."""
        weight = cast(t.Tensor, self.get_base_layer().weight)
        while self.merged_adapters:
            name = self.merged_adapters.pop()
            weight.sub_(self.get_delta_weight(name).to(weight.dtype))


class TensorAdapterModel(BaseTuner):
    """Inject tensor adapter layers; reuse BaseTuner's features."""

    prefix = "tensor_"
    tuner_layer_cls = TensorAdapterLayer
    target_module_mapping: dict[str, list[str]] = {}  # noqa: RUF012

    @classmethod
    def _remove_adapter_name_from_key(cls, key: str, adapter_name: str) -> str:
        """Remove the adapter name before nested TensorLinear weight/core keys."""
        prefix, marker, suffix = f".{key}".rpartition(
            f".tensor_adapter.{adapter_name}."
        )
        if marker:
            return f"{prefix}.tensor_adapter.{suffix}".removeprefix(".")
        return super()._remove_adapter_name_from_key(key, adapter_name)

    def _create_and_replace(
        self,
        peft_config: PeftConfig,
        adapter_name: str,
        target: nn.Module,
        target_name: str,
        parent: nn.Module,
        current_key: str,
        parameter_name: str | None = None,
    ) -> None:
        """Update an existing adapter layer or replace a selected base layer."""
        if not isinstance(peft_config, TensorAdapterConfig):
            raise TypeError("Expected TensorAdapterConfig")
        if parameter_name is not None:
            raise NotImplementedError("Direct parameter targeting is not supported")
        layer_config = peft_config.for_module(current_key)
        if isinstance(target, TensorAdapterLayer):
            if target.merged:
                target.unmerge()
            target.update_layer(adapter_name, layer_config)
        else:
            new_layer = TensorAdapterLayer(target, adapter_name, layer_config)
            if adapter_name not in self.active_adapters:
                new_layer.tensor_adapter[adapter_name].requires_grad_(False)
            self._replace_module(parent, target_name, new_layer, target)


def register_tensor_adapters() -> None:
    """Register the TENSOR PEFT method once per process, including before loading."""
    if "TENSOR" not in PeftType.__members__:
        extend_enum(PeftType, "TENSOR", "TENSOR")
    peft_type = PeftType("TENSOR")
    if (
        PEFT_TYPE_TO_CONFIG_MAPPING.get(peft_type) is TensorAdapterConfig
        and PEFT_TYPE_TO_TUNER_MAPPING.get(peft_type) is TensorAdapterModel
        and PEFT_TYPE_TO_PREFIX_MAPPING.get(peft_type) == TensorAdapterModel.prefix
    ):
        return
    register_peft_method(
        name="tensor",
        config_cls=TensorAdapterConfig,
        model_cls=TensorAdapterModel,
        prefix=TensorAdapterModel.prefix,
    )


register_tensor_adapters()
