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

"""CPU tests for VeOmni HyperParallel config validation and engine bridge seams."""

import importlib.util
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]


def _load_source(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _patch_modules(modules: dict[str, object]):
    with pytest.MonkeyPatch.context() as monkeypatch:
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        yield


hp_bridge = _load_source(
    "verl_omni_test_veomni_hyper_parallel",
    "verl_omni/workers/engine/veomni/hyper_parallel.py",
)


def _load_actor_config_module():
    @dataclass
    class _StubBaseConfig:
        pass

    @dataclass
    class _StubVeOmniEngineConfig(_StubBaseConfig):
        strategy: str = "veomni"
        low_precision_reduce_scatter_comm: bool = False
        enable_full_shard: bool = True
        forward_prefetch: bool = True
        enable_fsdp_offload: bool = False

        def __post_init__(self):
            pass

    @dataclass
    class _StubActorConfig(_StubBaseConfig):
        def __post_init__(self):
            pass

    stubs = {
        "verl": ModuleType("verl"),
        "verl.base_config": SimpleNamespace(BaseConfig=_StubBaseConfig),
        "verl.workers": ModuleType("verl.workers"),
        "verl.workers.config": SimpleNamespace(
            FSDPActorConfig=_StubActorConfig,
            VeOmniActorConfig=_StubActorConfig,
            VeOmniEngineConfig=_StubVeOmniEngineConfig,
        ),
    }
    with _patch_modules(stubs):
        return _load_source("verl_omni_test_omni_actor_cfg", "verl_omni/workers/config/omni/actor.py")


def test_hyper_parallel_config_defaults_and_dict_coercion():
    cfg_mod = _load_actor_config_module()
    engine = cfg_mod.OmniVeOmniEngineConfig(
        fsdp_mode="hyper_fsdp2",
        reshard_after_backward=False,
        hyper_parallel={
            "_target_": "ignored",
            "comm_fusion": True,
            "comm_fusion_vit": False,
            "forward_prefetch_depth": 2,
            "backward_prefetch_depth": 3,
            "reduce_comm_interval": 2,
        },
    )
    assert engine.fsdp_mode == "hyper_fsdp2"
    assert engine.reshard_after_backward is False
    assert isinstance(engine.hyper_parallel, cfg_mod.HyperParallelFSDPConfig)
    assert engine.hyper_parallel.comm_fusion is True
    assert engine.hyper_parallel.comm_fusion_vit is False
    assert engine.hyper_parallel.forward_prefetch_depth == 2
    assert engine.hyper_parallel.backward_prefetch_depth == 3
    assert engine.hyper_parallel.reduce_comm_interval == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"fsdp_mode": "unknown"}, "fsdp_mode"),
        ({"fsdp_mode": "hyper_fsdp2", "low_precision_reduce_scatter_comm": True}, "low_precision_reduce_scatter_comm"),
        ({"reshard_after_backward": 1}, "reshard_after_backward"),
        ({"hyper_parallel": "invalid"}, "hyper_parallel"),
        ({"hyper_parallel": {"comm_fusion": 1}}, "comm_fusion"),
        ({"hyper_parallel": {"comm_fusion_vit": "yes"}}, "comm_fusion_vit"),
        ({"hyper_parallel": {"forward_prefetch_depth": 0}}, "forward_prefetch_depth"),
        ({"hyper_parallel": {"backward_prefetch_depth": True}}, "backward_prefetch_depth"),
        ({"hyper_parallel": {"reduce_comm_interval": -1}}, "reduce_comm_interval"),
    ],
)
def test_hyper_parallel_config_validation_rejects_invalid_values(kwargs, match):
    cfg_mod = _load_actor_config_module()
    with pytest.raises(ValueError, match=match):
        cfg_mod.OmniVeOmniEngineConfig(**kwargs)


def test_activate_is_noop_and_never_imports_hyper_parallel_when_disabled():
    engine_cfg = SimpleNamespace(fsdp_mode="fsdp2")
    optim_cfg = SimpleNamespace(optimizer="adamw")
    with _patch_modules(
        {
            "hyper_parallel": None,
            "hyper_parallel.integration": None,
            "hyper_parallel.integration.veomni": None,
            "hyper_parallel.integration.veomni.adapter": None,
        }
    ):
        assert hp_bridge.activate_hyper_parallel(engine_cfg, optim_cfg) is False


def test_activate_raises_actionable_import_error_when_package_missing():
    engine_cfg = SimpleNamespace(fsdp_mode="hyper_fsdp2")
    with _patch_modules({"hyper_parallel": None, "hyper_parallel.integration.veomni": None}):
        with pytest.raises(ImportError, match="hyper-parallel"):
            hp_bridge.activate_hyper_parallel(engine_cfg, None)


def test_activate_rejects_colocated_fsdp_mode_mismatch():
    adapter_stub = SimpleNamespace(_ADAPTER=SimpleNamespace(is_patched=True, fsdp=True, muon=False))
    with _patch_modules({"hyper_parallel.integration.veomni.adapter": adapter_stub}):
        with pytest.raises(RuntimeError, match="colocated"):
            hp_bridge.activate_hyper_parallel(SimpleNamespace(fsdp_mode="fsdp2"), None)


def test_activate_builds_veomni_fsdp_config_and_invokes_patch():
    @dataclass
    class _HyperCfg:
        comm_fusion: bool = False
        comm_fusion_vit: bool | None = None
        forward_prefetch_depth: int = 1
        backward_prefetch_depth: int = 1
        reduce_comm_interval: int = 1

    @dataclass
    class _FsdpCfg:
        fsdp_mode: str = "fsdp2"
        reshard_after_forward: bool = True
        reshard_after_backward: bool = True
        forward_prefetch: bool = True
        offload: bool = False
        low_precision_reduce_scatter_comm: bool = False
        hyper_parallel: _HyperCfg = field(default_factory=_HyperCfg)

    captured = []
    hp_veomni_mod = SimpleNamespace(apply_hyper_parallel_patch=lambda cfg: captured.append(cfg))
    # Mirror VeOmni 0.1.14 where veomni.arguments exports FSDPConfig while
    # HyperParallelFSDPConfig lives in veomni.arguments.arguments_types.
    veomni_args_mod = SimpleNamespace(FSDPConfig=_FsdpCfg)
    veomni_arg_types_mod = SimpleNamespace(HyperParallelFSDPConfig=_HyperCfg)
    engine_cfg = SimpleNamespace(
        fsdp_mode="hyper_fsdp2",
        enable_full_shard=True,
        reshard_after_backward=False,
        forward_prefetch=True,
        enable_fsdp_offload=False,
        low_precision_reduce_scatter_comm=False,
        hyper_parallel=SimpleNamespace(
            comm_fusion=True,
            comm_fusion_vit=False,
            forward_prefetch_depth=2,
            backward_prefetch_depth=3,
            reduce_comm_interval=2,
        ),
    )
    optim_cfg = SimpleNamespace(optimizer="hyper_muon")
    with _patch_modules(
        {
            "hyper_parallel": ModuleType("hyper_parallel"),
            "hyper_parallel.integration": ModuleType("hyper_parallel.integration"),
            "hyper_parallel.integration.veomni": hp_veomni_mod,
            "veomni": ModuleType("veomni"),
            "veomni.arguments": veomni_args_mod,
            "veomni.arguments.arguments_types": veomni_arg_types_mod,
        }
    ):
        assert hp_bridge.activate_hyper_parallel(engine_cfg, optim_cfg) is True

    assert len(captured) == 1
    model_cfg = captured[0]
    assert model_cfg.optimizer.type == "hyper_muon"
    fsdp_cfg = model_cfg.accelerator.fsdp_config
    assert fsdp_cfg.fsdp_mode == "hyper_fsdp2"
    assert fsdp_cfg.reshard_after_forward is True
    assert fsdp_cfg.reshard_after_backward is False
    assert fsdp_cfg.forward_prefetch is True
    assert fsdp_cfg.hyper_parallel == _HyperCfg(
        comm_fusion=True,
        comm_fusion_vit=False,
        forward_prefetch_depth=2,
        backward_prefetch_depth=3,
        reduce_comm_interval=2,
    )


def _load_omni_engine_with_base(base_cls):
    registry = MagicMock()
    registry.register.return_value = lambda cls: cls
    with _patch_modules(
        {
            "verl_omni.pipelines.model_base": SimpleNamespace(OmniModelBase=MagicMock()),
            "verl.workers.engine.base": SimpleNamespace(EngineRegistry=registry),
            "verl.workers.engine.veomni.transformer_impl": SimpleNamespace(VeOmniEngineWithLMHead=base_cls),
        }
    ):
        return _load_source("omni_veomni_hp_test_engine", "verl_omni/workers/engine/veomni/omni_impl.py")


def test_omni_engine_hyper_seams_end_to_end():
    events = []

    class _FakeHSDPModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 2))
            self.config = SimpleNamespace(model_type="dummy")
            self.reshard_calls = 0
            self.to_calls = []

        def reshard(self):
            self.reshard_calls += 1

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

        def cpu(self):
            raise AssertionError("Hyper FSDP offload must call module.to('cpu'), not module.cpu()")

        def get_optimizer_pre_hook(self, module, config, dp_mode):
            return f"hook:{dp_mode}"

    class _FakeLeafOptimizer:
        def __init__(self):
            self.hooks = []

        def register_step_pre_hook(self, hook):
            self.hooks.append(hook)

    class _FakeHyperOptimizer:
        _is_multi_optimizer = True

        def __init__(self):
            self.leaf = _FakeLeafOptimizer()
            self.optimizers_dict = {"adamw": self.leaf}
            self.step_calls = 0
            self.zero_grad_calls = 0

        def step(self):
            self.step_calls += 1

        def zero_grad(self):
            self.zero_grad_calls += 1

    class _BaseEngine:
        def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config, **kwargs):
            events.append("base_init")
            self.model_config = model_config
            self.engine_config = engine_config
            self.optimizer_config = optimizer_config
            self.checkpoint_config = checkpoint_config
            self.data_parallel_mode = "fsdp2"
            self._is_offload_param = True
            self._uses_fsdp2_cpu_offload_policy = False

        def initialize(self):
            self.module = _FakeHSDPModule()
            self.optimizer = _FakeHyperOptimizer()
            self.checkpoint_manager = SimpleNamespace(model=self.module)

        def _build_optimizer(self, module):
            raise AssertionError("stale super()._build_optimizer must not run under HyperParallel")

        def optimizer_step(self):
            raise AssertionError("super().optimizer_step must not run under HyperParallel")

        def _export_per_tensor_param(self, *, skip_frozen_ple: bool):
            raise AssertionError("super()._export_per_tensor_param must not run under HyperParallel")

        def get_per_tensor_param_shard(self, **kwargs):
            raise AssertionError("super().get_per_tensor_param_shard must not run under HyperParallel")

        @contextmanager
        def eval_mode(self, **kwargs):
            events.append("eval_enter")
            yield "ctx_val"
            events.append("eval_exit")

        def prepare_model_inputs(self, micro_batch):
            return dict(micro_batch), {"pad_size": 0}

        def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
            if grad:
                assert model, "Gradient buffers must be moved to device along with model parameters"
            events.append(("base_to", device, model, optimizer, grad))

    engine_mod = _load_omni_engine_with_base(_BaseEngine)
    fake_opt = _FakeHyperOptimizer()
    build_opt_calls = []

    def _patched_build_optimizer(module, **kwargs):
        build_opt_calls.append((module, kwargs))
        return fake_opt

    clip_values = iter([torch.tensor(0.5), torch.tensor(float("nan"))])
    clip_calls = []

    def _patched_clip(module, max_norm):
        clip_calls.append((module, max_norm))
        return next(clip_values)

    exported_state = {"weight": torch.full((2, 2), 3.0)}
    set_state_calls = []

    def _raw_export_weights(model, *, skip_frozen_ple=False):
        assert model.module is None
        assert list(model.named_parameters())
        events.append(("export", skip_frozen_ple))
        for name, tensor in model.state_dict().items():
            yield name, tensor

    def _hp_wrapped_export(model):
        raise TypeError("hyper_parallel wrapper does not accept skip_frozen_ple")

    _hp_wrapped_export.__wrapped__ = _raw_export_weights

    offload_events = []

    def _fake_shard_export(model):
        sd = model.state_dict()
        return iter([(k, v) for k, v in sd.items()]), {"meta": True}

    @dataclass
    class _HyperCfg:
        comm_fusion: bool = False
        comm_fusion_vit: bool | None = None
        forward_prefetch_depth: int = 1
        backward_prefetch_depth: int = 1
        reduce_comm_interval: int = 1

    @dataclass
    class _FsdpCfg:
        fsdp_mode: str = "fsdp2"
        reshard_after_forward: bool = True
        reshard_after_backward: bool = True
        forward_prefetch: bool = True
        offload: bool = False
        low_precision_reduce_scatter_comm: bool = False
        hyper_parallel: _HyperCfg = field(default_factory=_HyperCfg)

    stubs = {
        "verl_omni.workers.engine.veomni": SimpleNamespace(hyper_parallel=hp_bridge),
        "verl_omni.workers.engine.veomni.hyper_parallel": hp_bridge,
        "hyper_parallel": ModuleType("hyper_parallel"),
        "hyper_parallel.core": ModuleType("hyper_parallel.core"),
        "hyper_parallel.core.fully_shard": ModuleType("hyper_parallel.core.fully_shard"),
        "hyper_parallel.core.fully_shard.api": SimpleNamespace(HSDPModule=_FakeHSDPModule),
        "hyper_parallel.integration": ModuleType("hyper_parallel.integration"),
        "hyper_parallel.integration.veomni": SimpleNamespace(
            apply_hyper_parallel_patch=lambda cfg: events.append(("patch", cfg.accelerator.fsdp_config.fsdp_mode))
        ),
        "hyper_parallel.integration.veomni.optimizer": SimpleNamespace(
            uses_hyper=lambda m: isinstance(m, _FakeHSDPModule)
        ),
        "hyper_parallel.integration.torch": SimpleNamespace(
            get_model_state_dict=lambda m: exported_state,
            set_model_state_dict=lambda m, sd, options=None: set_state_calls.append((m, sd, options.strict)),
        ),
        "veomni": ModuleType("veomni"),
        "veomni.arguments": SimpleNamespace(FSDPConfig=_FsdpCfg, HyperParallelFSDPConfig=_HyperCfg),
        "veomni.optim": ModuleType("veomni.optim"),
        "veomni.optim.optimizer": SimpleNamespace(build_optimizer=_patched_build_optimizer),
        "veomni.distributed": ModuleType("veomni.distributed"),
        "veomni.distributed.parallel_state": SimpleNamespace(
            get_parallel_state=lambda: SimpleNamespace(dp_shard_size=4)
        ),
        "veomni.distributed.fsdp2": ModuleType("veomni.distributed.fsdp2"),
        "veomni.distributed.fsdp2.clip_grad_norm": SimpleNamespace(clip_grad_norm=_patched_clip),
        "veomni.models": ModuleType("veomni.models"),
        "veomni.models.checkpoint": SimpleNamespace(get_checkpoint_tensor_converter=lambda m: None),
        "veomni.models.checkpoint.convert": SimpleNamespace(export_weights=_hp_wrapped_export),
        "verl.utils": ModuleType("verl.utils"),
        "verl.utils.device": SimpleNamespace(
            get_device_id=lambda: 0,
            get_torch_device=lambda: SimpleNamespace(empty_cache=lambda: offload_events.append("empty_cache")),
        ),
        "verl.utils.model": SimpleNamespace(convert_weight_keys=lambda d, m: d),
        "verl.workers.engine.veomni.utils": SimpleNamespace(
            load_veomni_model_to_gpu=lambda m: offload_events.append("load"),
            offload_veomni_model_to_cpu=lambda m: (_ for _ in ()).throw(
                AssertionError("verl offload_veomni_model_to_cpu (model.cpu()) must not run for Hyper FSDP")
            ),
            veomni_shard_export=_fake_shard_export,
        ),
    }

    engine_cfg = SimpleNamespace(
        fsdp_mode="hyper_fsdp2",
        enable_full_shard=True,
        reshard_after_backward=True,
        forward_prefetch=True,
        enable_fsdp_offload=False,
        low_precision_reduce_scatter_comm=False,
        hyper_parallel=SimpleNamespace(
            comm_fusion=True,
            comm_fusion_vit=None,
            forward_prefetch_depth=1,
            backward_prefetch_depth=1,
            reduce_comm_interval=1,
        ),
    )
    optim_cfg = SimpleNamespace(
        optimizer="adamw",
        lr=1e-6,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        clip_grad=1.0,
        override_optimizer_config=None,
    )

    with _patch_modules(stubs):
        engine = engine_mod.OmniVeOmniEngine(SimpleNamespace(), engine_cfg, optim_cfg, SimpleNamespace())
        assert events[:2] == [("patch", "hyper_fsdp2"), "base_init"]
        engine.model_adapter_cls = SimpleNamespace(
            configure_veomni_trainable_params=lambda m, cfg: None,
            prepare_model_inputs=lambda model_inputs, micro_batch, cfg: model_inputs,
        )
        engine.initialize()

        # prepare_model_inputs moves CPU multimodal inputs to the Hyper FSDP compute device.
        engine.module.hsdp_scheduler = SimpleNamespace(device=torch.device("meta"))
        prepared_inputs, prepared_args = engine.prepare_model_inputs(
            {
                "input_ids": torch.zeros((1, 4), dtype=torch.long, device="meta"),
                "input_features": torch.zeros((8, 128)),
                "pixel_values_videos": torch.zeros((4, 3)),
                "cu_seqlens_cpu": torch.tensor([0, 4], dtype=torch.int32),
                "multimodal_metadata": {"vit_video_cu_seqlens": torch.tensor([0, 4], dtype=torch.int32)},
                "use_cache": False,
            }
        )
        assert prepared_args == {"pad_size": 0}
        assert prepared_inputs["input_features"].device.type == "meta"
        assert prepared_inputs["pixel_values_videos"].device.type == "meta"
        assert prepared_inputs["multimodal_metadata"]["vit_video_cu_seqlens"].device.type == "meta"
        assert prepared_inputs["cu_seqlens_cpu"].device.type == "cpu"
        assert prepared_inputs["use_cache"] is False

        # Checkpoint manager model proxy routes state_dict/load_state_dict to Hyper Torch views.
        assert engine.checkpoint_manager.model.config.model_type == "dummy"
        assert engine.checkpoint_manager.model.state_dict() is exported_state
        engine.checkpoint_manager.model.load_state_dict({"weight": torch.zeros(2, 2)}, strict=False)
        assert len(set_state_calls) == 1
        assert set_state_calls[0][0] is engine.module
        assert set_state_calls[0][2] is False

        # Dynamic post-patch build_optimizer and multi-optimizer pre-hook registration.
        built_opt = engine._build_optimizer(engine.module)
        assert built_opt is fake_opt
        assert build_opt_calls[0][1]["optimizer_type"] == "adamw"
        assert fake_opt.leaf.hooks == ["hook:fsdp2"]

        # Gradient clipping via Hyper-patched clip_grad_norm (finite -> step, non-finite -> zero_grad).
        engine.optimizer = fake_opt
        assert engine.optimizer_step() == pytest.approx(0.5)
        assert fake_opt.step_calls == 1
        assert fake_opt.zero_grad_calls == 0
        nan_norm = engine.optimizer_step()
        assert torch.isnan(torch.tensor(nan_norm))
        assert fake_opt.step_calls == 1
        assert fake_opt.zero_grad_calls == 1
        assert len(clip_calls) == 2

        # Weight export passes skip_frozen_ple and offloads back via module.to('cpu').
        gen, peft = engine._export_per_tensor_param(skip_frozen_ple=True)
        assert peft is None
        exported = list(gen)
        assert len(exported) == 1
        assert exported[0][0] == "weight"
        assert ("export", True) in events
        assert offload_events == ["load", "empty_cache"]
        assert engine.module.to_calls[-1] == (("cpu",), {})

        # Shard export wraps module with Torch DTensor views and offloads back via module.to('cpu').
        offload_events.clear()
        shard_gen, meta = engine.get_per_tensor_param_shard()
        assert meta == {"meta": True}
        assert len(list(shard_gen)) == 1
        assert offload_events == ["load", "empty_cache"]
        assert engine.module.to_calls[-1] == (("cpu",), {})

        # Engine to('cpu') offloads Hyper model via module.to('cpu') without tripping BaseEngine's grad assert.
        offload_events.clear()
        to_count_before = len(engine.module.to_calls)
        engine.to("cpu", model=True, optimizer=True, grad=True)
        assert len(engine.module.to_calls) == to_count_before + 1
        assert engine.module.to_calls[-1] == (("cpu",), {})
        assert offload_events == ["empty_cache"]
        assert ("base_to", "cpu", False, True, False) in events

        # Passing model=False, grad=True still surfaces BaseEngine's assertion.
        with pytest.raises(AssertionError, match="Gradient buffers"):
            engine.to("cpu", model=False, optimizer=False, grad=True)

        # Eval mode reshards HSDPModule before exiting base context.
        reshards_before = engine.module.reshard_calls
        with engine.eval_mode() as ctx_val:
            assert ctx_val == "ctx_val"
            assert engine.module.reshard_calls == reshards_before
        assert engine.module.reshard_calls == reshards_before + 1
