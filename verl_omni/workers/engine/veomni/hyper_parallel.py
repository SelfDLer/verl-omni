# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in bridge between verl's VeOmni engine and VeOmni's HyperParallel backend.

VeOmni 0.1.14 ships optional HyperParallel Ascend FSDP/HSDP and Hyper Muon support
through ``hyper_parallel.integration.veomni.apply_hyper_parallel_patch``. Because
``hyper_parallel`` only rebinds attributes inside ``veomni.*`` modules, this module
bridges the remaining ``verl`` call sites (pre-patch imports of ``build_optimizer``
and ``export_weights``, gradient clipping, ``FSDPCheckpointManager`` serialization,
and eval-mode resharding) without importing ``hyper_parallel`` when disabled.
"""

from collections.abc import Iterator, Mapping
from importlib import import_module
import sys
from types import SimpleNamespace
from typing import Any

import torch

__all__ = [
    "activate_hyper_parallel",
    "build_hyper_optimizer",
    "clip_hyper_grad_norm",
    "export_hyper_weights",
    "is_hyper_fsdp_enabled",
    "is_hyper_muon_enabled",
    "move_hyper_inputs_to_device",
    "move_hyper_main_grads",
    "offload_hyper_model_to_cpu",
    "reshard_hyper_module",
    "uses_hyper_model",
    "wrap_hyper_module_for_checkpoint",
    "wrap_hyper_module_for_shard_export",
]

_HYPER_FSDP_MODE = "hyper_fsdp2"
_HYPER_MUON_OPTIMIZER = "hyper_muon"
_DEFAULT_HYPER_OPTIONS = {
    "comm_fusion": False,
    "comm_fusion_vit": None,
    "forward_prefetch_depth": 1,
    "backward_prefetch_depth": 1,
    "reduce_comm_interval": 1,
}


def is_hyper_fsdp_enabled(engine_config: Any) -> bool:
    """Return whether *engine_config* selects VeOmni's HyperParallel FSDP backend."""
    return getattr(engine_config, "fsdp_mode", "fsdp2") == _HYPER_FSDP_MODE


def is_hyper_muon_enabled(optimizer_config: Any) -> bool:
    """Return whether *optimizer_config* selects VeOmni's HyperParallel Muon optimizer."""
    return getattr(optimizer_config, "optimizer", None) == _HYPER_MUON_OPTIMIZER


def uses_hyper_model(module: Any) -> bool:
    """Return whether *module* holds live HyperParallel FSDP modules or DTensors.

    Checks already-loaded ``hyper_parallel`` modules first so native FSDP2 runs
    never import ``hyper_parallel``.
    """
    if module is None:
        return False
    optimizer_mod = sys.modules.get("hyper_parallel.integration.veomni.optimizer")
    if optimizer_mod is not None and hasattr(optimizer_mod, "uses_hyper"):
        return bool(optimizer_mod.uses_hyper(module))

    api_mod = sys.modules.get("hyper_parallel.core.fully_shard.api")
    hsdp_cls = getattr(api_mod, "HSDPModule", None) if api_mod is not None else None
    if hsdp_cls is not None and any(isinstance(sub, hsdp_cls) for sub in module.modules()):
        return True

    dtensor_mod = sys.modules.get("hyper_parallel.core.dtensor.dtensor")
    dtensor_cls = getattr(dtensor_mod, "DTensor", None) if dtensor_mod is not None else None
    if dtensor_cls is not None and any(isinstance(param, dtensor_cls) for param in module.parameters()):
        return True

    return False


def _extract_hyper_options(engine_config: Any) -> dict[str, Any]:
    raw = getattr(engine_config, "hyper_parallel", None)
    options = dict(_DEFAULT_HYPER_OPTIONS)
    if raw is None:
        return options
    if isinstance(raw, Mapping):
        for key in options:
            if key in raw:
                options[key] = raw[key]
        return options
    for key in options:
        if hasattr(raw, key):
            options[key] = getattr(raw, key)
    return options


def _active_veomni_adapter() -> Any:
    adapter_mod = sys.modules.get("hyper_parallel.integration.veomni.adapter")
    return getattr(adapter_mod, "_ADAPTER", None) if adapter_mod is not None else None


def activate_hyper_parallel(engine_config: Any, optimizer_config: Any = None) -> bool:
    """Activate VeOmni's HyperParallel patch when requested by config.

    Must run before ``VeOmniEngine.__init__`` constructs VeOmni's parallel state
    and before model sharding. Returns ``False`` without importing
    ``hyper_parallel`` when neither ``hyper_fsdp2`` nor ``hyper_muon`` is enabled.
    """
    use_fsdp = is_hyper_fsdp_enabled(engine_config)
    use_muon = is_hyper_muon_enabled(optimizer_config)
    if not (use_fsdp or use_muon):
        adapter = _active_veomni_adapter()
        if adapter is not None and getattr(adapter, "is_patched", False) and getattr(adapter, "fsdp", False):
            fsdp_mode = getattr(engine_config, "fsdp_mode", "fsdp2")
            raise RuntimeError(
                "VeOmni HyperParallel FSDP patch is already active in this worker process, "
                f"but another engine requested fsdp_mode={fsdp_mode!r}. "
                "Keep actor.veomni.fsdp_mode and ref.veomni.fsdp_mode aligned for colocated workers."
            )
        return False

    try:
        hp_veomni = import_module("hyper_parallel.integration.veomni")
        apply_patch = hp_veomni.apply_hyper_parallel_patch
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "VeOmni HyperParallel requires the optional 'hyper-parallel' package "
            "(hyper_parallel.integration.veomni.apply_hyper_parallel_patch). "
            "Install the hyper-parallel revision pinned by veomni>=0.1.14."
        ) from exc

    veomni_args = import_module("veomni.arguments")
    fsdp_config_cls = veomni_args.FSDPConfig
    hp_config_cls = getattr(veomni_args, "HyperParallelFSDPConfig", None)
    if hp_config_cls is None:
        try:
            veomni_arg_types = import_module("veomni.arguments.arguments_types")
        except ImportError:
            veomni_arg_types = None
        hp_config_cls = getattr(veomni_arg_types, "HyperParallelFSDPConfig", None)
    if hp_config_cls is None:
        raise RuntimeError(
            "The installed VeOmni does not expose HyperParallelFSDPConfig "
            "(checked veomni.arguments and veomni.arguments.arguments_types); "
            "upgrade to veomni>=0.1.14 to use HyperParallel."
        )

    if use_fsdp and bool(getattr(engine_config, "low_precision_reduce_scatter_comm", False)):
        raise ValueError("low_precision_reduce_scatter_comm is not supported with fsdp_mode='hyper_fsdp2'.")

    hp_options = _extract_hyper_options(engine_config)
    veomni_fsdp_config = fsdp_config_cls(
        fsdp_mode=_HYPER_FSDP_MODE if use_fsdp else "fsdp2",
        reshard_after_forward=bool(getattr(engine_config, "enable_full_shard", True)),
        reshard_after_backward=bool(getattr(engine_config, "reshard_after_backward", True)),
        forward_prefetch=bool(getattr(engine_config, "forward_prefetch", False)),
        offload=bool(getattr(engine_config, "enable_fsdp_offload", False)),
        low_precision_reduce_scatter_comm=bool(getattr(engine_config, "low_precision_reduce_scatter_comm", False)),
        hyper_parallel=hp_config_cls(**hp_options),
    )
    optimizer_type = _HYPER_MUON_OPTIMIZER if use_muon else (getattr(optimizer_config, "optimizer", None) or "adamw")
    model_config = SimpleNamespace(
        accelerator=SimpleNamespace(fsdp_config=veomni_fsdp_config),
        optimizer=SimpleNamespace(type=optimizer_type),
    )
    try:
        apply_patch(model_config)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to activate VeOmni HyperParallel patch ({exc}). "
            "When actor and reference engines are colocated in one process, keep their "
            "veomni.fsdp_mode and veomni.hyper_parallel options aligned."
        ) from exc
    return True


def build_hyper_optimizer(
    module: torch.nn.Module,
    engine_config: Any,
    optimizer_config: Any,
    data_parallel_mode: str,
) -> Any:
    """Build the VeOmni optimizer through the post-patch ``veomni.optim.optimizer`` binding.

    ``verl.workers.engine.veomni.transformer_impl`` imports ``build_optimizer`` at
    module load time, before ``apply_hyper_parallel_patch`` rebinds VeOmni module
    attributes. Resolving ``veomni.optim.optimizer.build_optimizer`` dynamically
    ensures HyperParallel wraps AdamW/Muon with its ``SkipDTensorDispatch`` adapter.
    """
    veomni_optim = import_module("veomni.optim.optimizer")
    optimizer_kwargs: dict[str, Any] = {
        "lr": optimizer_config.lr,
        "betas": optimizer_config.betas,
        "weight_decay": optimizer_config.weight_decay,
        "optimizer_type": optimizer_config.optimizer,
        **(optimizer_config.override_optimizer_config or {}),
    }
    if getattr(engine_config, "enable_fsdp_offload", False):
        optimizer_kwargs.setdefault("fused", True)

    optimizer = veomni_optim.build_optimizer(module, **optimizer_kwargs)
    get_optimizer_pre_hook = getattr(module, "get_optimizer_pre_hook", None)
    if get_optimizer_pre_hook is not None:
        optimizer_pre_hook = get_optimizer_pre_hook(module, module.config, data_parallel_mode)
        if hasattr(optimizer, "register_step_pre_hook"):
            optimizer.register_step_pre_hook(optimizer_pre_hook)
        elif getattr(optimizer, "_is_multi_optimizer", False) and hasattr(optimizer, "optimizers_dict"):
            for leaf in optimizer.optimizers_dict.values():
                if hasattr(leaf, "register_step_pre_hook"):
                    leaf.register_step_pre_hook(optimizer_pre_hook)
    return optimizer


def clip_hyper_grad_norm(module: torch.nn.Module, max_norm: float) -> torch.Tensor:
    """Clip gradients through VeOmni's Hyper-patched ``clip_grad_norm`` routine."""
    clipping_mod = import_module("veomni.distributed.fsdp2.clip_grad_norm")
    grad_norm = clipping_mod.clip_grad_norm(module, max_norm)
    if hasattr(grad_norm, "full_tensor") and callable(grad_norm.full_tensor):
        grad_norm = grad_norm.full_tensor()
    if not isinstance(grad_norm, torch.Tensor):
        grad_norm = torch.tensor(grad_norm, dtype=torch.float32)
    return grad_norm


def _unwrap_module(module: torch.nn.Module) -> torch.nn.Module:
    current = module
    while isinstance(getattr(current, "module", None), torch.nn.Module):
        next_module = current.module
        if next_module is current:
            break
        current = next_module
    return current


class _HyperStateDictProxy:
    """Expose Torch DTensor checkpoint views while delegating model metadata."""

    # Prevent VeOmni's ``while isinstance(getattr(model, "module", None), nn.Module)``
    # unwrapper from bypassing this proxy and reading raw Hyper DTensors.
    module = None

    def __init__(self, base_module: torch.nn.Module, state: dict[str, Any]) -> None:
        self._base_module = _unwrap_module(base_module)
        self._state = state

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._state

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_module, name)


class _HyperCheckpointModelProxy:
    """Bridge ``FSDPCheckpointManager`` save/load to HyperParallel Torch views."""

    def __init__(self, module: torch.nn.Module) -> None:
        self._module = module

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        hp_torch = import_module("hyper_parallel.integration.torch")
        return hp_torch.get_model_state_dict(self._module)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        del assign
        hp_torch = import_module("hyper_parallel.integration.torch")
        return hp_torch.set_model_state_dict(
            self._module,
            dict(state_dict),
            options=SimpleNamespace(strict=strict),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


def export_hyper_weights(
    module: torch.nn.Module,
    *,
    skip_frozen_ple: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Export Hyper FSDP weights through VeOmni's native DTensor/EP weight exporter.

    Converts Hyper DTensors to detached, shared-storage Torch DTensor views via
    ``hyper_parallel.integration.torch.get_model_state_dict`` and forwards
    ``skip_frozen_ple`` plus ``named_parameters`` / converter hooks to VeOmni's
    unwrapped ``export_weights`` generator.
    """
    hp_torch = import_module("hyper_parallel.integration.torch")
    convert_mod = import_module("veomni.models.checkpoint.convert")
    state = hp_torch.get_model_state_dict(module)
    proxy = _HyperStateDictProxy(module, state)
    raw_export = getattr(convert_mod.export_weights, "__wrapped__", convert_mod.export_weights)
    return raw_export(proxy, skip_frozen_ple=skip_frozen_ple)


def wrap_hyper_module_for_shard_export(module: torch.nn.Module) -> Any:
    """Wrap a Hyper FSDP module so ``veomni_shard_export`` receives Torch DTensor views."""
    hp_torch = import_module("hyper_parallel.integration.torch")
    return _HyperStateDictProxy(module, hp_torch.get_model_state_dict(module))


def wrap_hyper_module_for_checkpoint(module: torch.nn.Module) -> Any:
    """Wrap a Hyper FSDP module for ``verl``'s ``FSDPCheckpointManager``."""
    return _HyperCheckpointModelProxy(module)


def reshard_hyper_module(module: torch.nn.Module) -> None:
    """Reshard every Hyper FSDP unit in *module*."""
    api_mod = sys.modules.get("hyper_parallel.core.fully_shard.api")
    hsdp_cls = getattr(api_mod, "HSDPModule", None) if api_mod is not None else None
    resharded = False
    if hsdp_cls is not None:
        for submodule in module.modules():
            if isinstance(submodule, hsdp_cls):
                submodule.reshard()
                resharded = True
    if not resharded and hasattr(module, "reshard") and callable(module.reshard):
        module.reshard()


@torch.no_grad()
def move_hyper_main_grads(module: torch.nn.Module, device: Any) -> None:
    """Move any Hyper FSDP ``param.main_grad`` buffers to *device*."""
    for param in module.parameters():
        main_grad = getattr(param, "main_grad", None)
        if isinstance(main_grad, torch.Tensor):
            param.main_grad = main_grad.to(device)


def _resolve_hyper_input_device(module: torch.nn.Module, model_inputs: Mapping[str, Any]) -> Any:
    """Resolve the accelerator device expected by a Hyper FSDP root module."""
    scheduler_device = getattr(getattr(module, "hsdp_scheduler", None), "device", None)
    if scheduler_device is not None:
        return scheduler_device
    input_ids = model_inputs.get("input_ids")
    if isinstance(input_ids, torch.Tensor) and input_ids.device.type != "cpu":
        return input_ids.device
    for value in model_inputs.values():
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            return value.device
    return None


def _move_value_to_device(value: Any, device: Any) -> Any:
    """Recursively move tensors to *device*, leaving ``*_cpu`` dict entries on CPU."""
    if isinstance(value, torch.Tensor):
        return value if value.device == device else value.to(device)
    if isinstance(value, dict):
        return {
            key: val if isinstance(key, str) and key.endswith("_cpu") else _move_value_to_device(val, device)
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [_move_value_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        moved = tuple(_move_value_to_device(item, device) for item in value)
        return type(value)(*moved) if hasattr(value, "_fields") else moved
    return value


def move_hyper_inputs_to_device(
    module: torch.nn.Module,
    model_inputs: dict[str, Any],
) -> dict[str, Any]:
    """Move CPU model input tensors to the Hyper FSDP compute device.

    PyTorch FSDP2's root forward pre-hook moves CPU kwargs to the module device
    via ``_to_kwargs``; HyperParallel's ``HSDPSchedulerV2`` only casts float
    dtypes without changing device. ``verl`` builds ``multi_modal_inputs`` on
    CPU, so transfer remaining tensor inputs here before ``module(**inputs)``.
    """
    device = _resolve_hyper_input_device(module, model_inputs)
    if device is None or getattr(device, "type", None) == "cpu" or device == "cpu":
        return model_inputs
    return _move_value_to_device(model_inputs, device)


@torch.no_grad()
def offload_hyper_model_to_cpu(
    module: torch.nn.Module,
    empty_cache: bool = True,
    offload_grad: bool = True,
) -> None:
    """Offload a Hyper FSDP module to CPU using ``module.to('cpu')``.

    ``verl``'s ``offload_veomni_model_to_cpu`` calls ``model.cpu()``, which
    dispatches ``Tensor.cpu`` through Hyper's DTensor op table where ``cpu`` has
    no registered sharding rule. ``module.to('cpu')`` instead invokes
    ``HyperDTensor.to('cpu')`` and lets ``HSDPModule._apply`` reshard and reset
    sharded parameter bookkeeping cleanly.
    """
    reshard_hyper_module(module)
    module.to("cpu")
    if offload_grad:
        move_hyper_main_grads(module, "cpu")
    if empty_cache:
        from verl.utils.device import get_torch_device

        get_torch_device().empty_cache()
