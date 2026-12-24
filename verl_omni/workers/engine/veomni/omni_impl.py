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

"""Shared VeOmni engine for registered omni training adapters."""

import logging
import sys
from contextlib import contextmanager

import torch
from tensordict import TensorDict
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.veomni.transformer_impl import VeOmniEngineWithLMHead

from verl_omni.pipelines.model_base import OmniModelBase

logger = logging.getLogger(__name__)


def _hyper_parallel_bridge():
    from verl_omni.workers.engine.veomni import hyper_parallel

    return hyper_parallel


@EngineRegistry.register(model_type="omni_model", backend="veomni", device=["cuda", "npu"])
class OmniVeOmniEngine(VeOmniEngineWithLMHead):
    """Delegate model differences to the same adapter registry used by FSDP.

    verl owns model loading, FSDP2/EP, optimization and checkpointing. The
    selected (architecture, stage) adapter opts into VeOmni and supplies its
    backend setup, packed inputs and trainable-parameter policy.
    """

    def __init__(self, *args, **kwargs):
        if args or kwargs:
            engine_config = kwargs.get("engine_config", args[1] if len(args) > 1 else None)
            optimizer_config = kwargs.get("optimizer_config", args[2] if len(args) > 2 else None)
            if (
                getattr(engine_config, "fsdp_mode", "fsdp2") == "hyper_fsdp2"
                or getattr(optimizer_config, "optimizer", None) == "hyper_muon"
                or "hyper_parallel.integration.veomni.adapter" in sys.modules
            ):
                self._hyper_parallel_active = _hyper_parallel_bridge().activate_hyper_parallel(
                    engine_config, optimizer_config
                )
            else:
                self._hyper_parallel_active = False
        else:
            self._hyper_parallel_active = False
        super().__init__(*args, **kwargs)

    def _uses_hyper_module(self, module=None) -> bool:
        target = self.module if module is None else module
        if not getattr(self, "_hyper_parallel_active", False) and "hyper_parallel" not in sys.modules:
            return False
        return _hyper_parallel_bridge().uses_hyper_model(target)

    def initialize(self) -> None:
        """Initialize model, optimizer and Hyper-aware checkpoint wrapper when active."""
        super().initialize()
        if self._uses_hyper_module() and getattr(self, "checkpoint_manager", None) is not None:
            self.checkpoint_manager.model = _hyper_parallel_bridge().wrap_hyper_module_for_checkpoint(self.module)

    def _get_model_config_path(self):
        self.model_adapter_cls = OmniModelBase.get_class(self.model_config)
        self.model_adapter_cls.setup_veomni(self.model_config, self.engine_config)
        return super()._get_model_config_path()

    def _apply_veomni_input_transforms(self, model_inputs: dict, micro_batch: TensorDict):
        super()._apply_veomni_input_transforms(model_inputs, micro_batch)
        # Keep the mapping object used by verl, while allowing adapters to
        # return a fresh dictionary or remove backend-incompatible fields.
        adapted = self.model_adapter_cls.prepare_veomni_inputs(model_inputs, micro_batch, self.model_config)
        if not isinstance(adapted, dict):
            raise TypeError(f"OmniModelBase.prepare_veomni_inputs must return a dict, got {type(adapted).__name__}.")
        if adapted is not model_inputs:
            model_inputs.clear()
            model_inputs.update(adapted)

    def prepare_model_inputs(self, micro_batch):
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)
        model_inputs = self.model_adapter_cls.prepare_model_inputs(model_inputs, micro_batch, self.model_config)
        if not isinstance(model_inputs, dict):
            raise TypeError(
                f"OmniModelBase.prepare_model_inputs must return a dict, got {type(model_inputs).__name__}."
            )
        if self._uses_hyper_module():
            model_inputs = _hyper_parallel_bridge().move_hyper_inputs_to_device(self.module, model_inputs)
        return model_inputs, output_args

    def _build_model_optimizer(self):
        super()._build_model_optimizer()
        if self.model_config.use_fused_kernels:
            loss_module = self.model_adapter_cls.get_veomni_loss_module(self.module)
            if loss_module is not self.module:
                from verl.models.transformers.monkey_patch import patch_veomni_forward_with_backends

                # verl installs the fused loss on the root. A composite model may call it on a child.
                patch_veomni_forward_with_backends(
                    model=loss_module,
                    use_fused_kernels=True,
                    fused_kernels_backend=self.model_config.fused_kernel_options["impl_backend"],
                )

    def _build_optimizer(self, module):
        self.model_adapter_cls.configure_veomni_trainable_params(module, self.model_config)
        if getattr(self, "_hyper_parallel_active", False) or self._uses_hyper_module(module):
            return _hyper_parallel_bridge().build_hyper_optimizer(
                module,
                self.engine_config,
                self.optimizer_config,
                self.data_parallel_mode,
            )
        return super()._build_optimizer(module)

    def optimizer_step(self) -> float:
        """Clip gradients via VeOmni's Hyper-patched clipper when Hyper FSDP is active."""
        if not self._uses_hyper_module():
            return super().optimizer_step()
        grad_norm = _hyper_parallel_bridge().clip_hyper_grad_norm(self.module, self.optimizer_config.clip_grad)
        if not torch.isfinite(grad_norm):
            logger.warning("grad_norm is not finite: %s", grad_norm)
            self.optimizer.zero_grad()
        else:
            self.optimizer.step()
        return grad_norm.item()

    def _export_per_tensor_param(self, *, skip_frozen_ple: bool):
        if not self._uses_hyper_module():
            return super()._export_per_tensor_param(skip_frozen_ple=skip_frozen_ple)

        from veomni.models.checkpoint import get_checkpoint_tensor_converter
        from verl.utils.model import convert_weight_keys
        from verl.workers.engine.veomni.utils import load_veomni_model_to_gpu

        manual_offload = not getattr(self, "_uses_fsdp2_cpu_offload_policy", False)
        if manual_offload:
            load_veomni_model_to_gpu(self.module)

        converter = get_checkpoint_tensor_converter(self.module)
        if converter is not None and hasattr(converter, "export_weights"):
            exported = converter.export_weights(self.module)
        else:
            wrapped_module = getattr(self.module, "_fsdp_wrapped_module", self.module)
            exported = (
                (next(iter(convert_weight_keys({name: tensor}, wrapped_module))), tensor)
                if hasattr(wrapped_module, "_checkpoint_conversion_mapping")
                else (name, tensor)
                for name, tensor in _hyper_parallel_bridge().export_hyper_weights(
                    self.module, skip_frozen_ple=skip_frozen_ple
                )
            )

        def _with_offload_back():
            try:
                yield from exported
            finally:
                if manual_offload and self._is_offload_param:
                    _hyper_parallel_bridge().offload_hyper_model_to_cpu(self.module)

        return _with_offload_back(), None

    def get_per_tensor_param_shard(self, **kwargs):
        """Yield per-rank shards using Torch DTensor checkpoint views under Hyper FSDP."""
        if not self._uses_hyper_module():
            return super().get_per_tensor_param_shard(**kwargs)

        from verl.workers.engine.veomni.utils import (
            load_veomni_model_to_gpu,
            veomni_shard_export,
        )

        manual_offload = not getattr(self, "_uses_fsdp2_cpu_offload_policy", False)
        if manual_offload:
            load_veomni_model_to_gpu(self.module)
        proxy = _hyper_parallel_bridge().wrap_hyper_module_for_shard_export(self.module)
        gen, meta = veomni_shard_export(proxy)

        def _with_offload_back():
            try:
                yield from gen
            finally:
                if manual_offload and self._is_offload_param:
                    _hyper_parallel_bridge().offload_hyper_model_to_cpu(self.module)

        return _with_offload_back(), meta

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True) -> None:
        """Offload Hyper FSDP modules via ``module.to('cpu')`` instead of ``module.cpu()``."""
        if self._uses_hyper_module():
            if device == "cpu" and model:
                _hyper_parallel_bridge().offload_hyper_model_to_cpu(self.module, offload_grad=grad)
                # BaseEngine.to asserts ``model`` when ``grad=True``; grad buffers moved above.
                super().to(device=device, model=False, optimizer=optimizer, grad=False)
                return
            super().to(device=device, model=model, optimizer=optimizer, grad=grad)
            if device != "cpu" and model and grad:
                from verl.utils.device import get_device_id

                _hyper_parallel_bridge().move_hyper_main_grads(self.module, get_device_id())
            return
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: str | None = None,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
        **kwargs,
    ) -> None:
        """Save VeOmni checkpoint while offloading Hyper FSDP modules via ``to('cpu')``."""
        if not self._uses_hyper_module():
            return super().save_checkpoint(
                local_path=local_path,
                hdfs_path=hdfs_path,
                global_step=global_step,
                max_ckpt_to_keep=max_ckpt_to_keep,
                **kwargs,
            )

        from verl.workers.engine.veomni.utils import load_veomni_model_to_gpu

        origin_module_device = next(self.module.parameters()).device.type
        if (self._is_offload_param or origin_module_device == "cpu") and not getattr(
            self, "_uses_fsdp2_cpu_offload_policy", False
        ):
            load_veomni_model_to_gpu(self.module)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            _hyper_parallel_bridge().offload_hyper_model_to_cpu(self.module)

    def load_checkpoint(
        self,
        local_path: str,
        hdfs_path: str | None = None,
        del_local_after_load: int = True,
        **kwargs,
    ) -> None:
        """Load VeOmni checkpoint while offloading Hyper FSDP modules via ``to('cpu')``."""
        if not self._uses_hyper_module():
            return super().load_checkpoint(
                local_path=local_path,
                hdfs_path=hdfs_path,
                del_local_after_load=del_local_after_load,
                **kwargs,
            )

        from verl.workers.engine.veomni.utils import load_veomni_model_to_gpu, offload_veomni_optimizer

        if self._is_offload_param and not getattr(self, "_uses_fsdp2_cpu_offload_policy", False):
            load_veomni_model_to_gpu(self.module)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            _hyper_parallel_bridge().offload_hyper_model_to_cpu(self.module)

        if self._is_offload_optimizer:
            offload_veomni_optimizer(self.optimizer)

    @contextmanager
    def eval_mode(self, **kwargs):
        """Enter eval mode and reshard Hyper FSDP units on exit when sharded."""
        with super().eval_mode(**kwargs) as ctx_value:
            try:
                yield ctx_value
            finally:
                if self._uses_hyper_module():
                    from veomni.distributed import parallel_state

                    if parallel_state.get_parallel_state().dp_shard_size > 1:
                        _hyper_parallel_bridge().reshard_hyper_module(self.module)
