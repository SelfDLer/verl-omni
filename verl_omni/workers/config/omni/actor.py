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

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.workers.config import FSDPActorConfig, VeOmniActorConfig, VeOmniEngineConfig

__all__ = [
    "HyperParallelFSDPConfig",
    "OmniLossConfig",
    "OmniActorConfig",
    "OmniVeOmniEngineConfig",
    "OmniVeOmniActorConfig",
]


@dataclass
class HyperParallelFSDPConfig(BaseConfig):
    """HyperParallel FSDP/HSDP runtime options forwarded to VeOmni's adapter.

    Mirrors VeOmni's ``HyperParallelFSDPConfig`` fields so users can enable
    HyperParallel communication fusion, multi-block prefetching and reduction
    intervals from Hydra overrides without modifying ``verl``.
    """

    comm_fusion: bool = False
    comm_fusion_vit: Optional[bool] = None
    forward_prefetch_depth: int = 1
    backward_prefetch_depth: int = 1
    reduce_comm_interval: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.comm_fusion, bool):
            raise ValueError(f"hyper_parallel.comm_fusion must be a bool, got {self.comm_fusion!r}.")
        if self.comm_fusion_vit is not None and not isinstance(self.comm_fusion_vit, bool):
            raise ValueError(
                f"hyper_parallel.comm_fusion_vit must be a bool or None, got {self.comm_fusion_vit!r}."
            )
        for name in ("forward_prefetch_depth", "backward_prefetch_depth", "reduce_comm_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"hyper_parallel.{name} must be a positive integer, got {value!r}.")


@dataclass
class OmniVeOmniEngineConfig(VeOmniEngineConfig):
    """VeOmni engine config extended with VeOmni's optional HyperParallel backend.

    Keeps native ``fsdp_mode='fsdp2'`` as the default so existing runs are
    unchanged. Selecting ``fsdp_mode='hyper_fsdp2'`` activates VeOmni's
    HyperParallel FSDP/HSDP adapter on Ascend NPU.
    """

    fsdp_mode: str = "fsdp2"
    reshard_after_backward: bool = True
    hyper_parallel: HyperParallelFSDPConfig = field(default_factory=HyperParallelFSDPConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        valid_fsdp_modes = ("fsdp2", "hyper_fsdp2")
        if self.fsdp_mode not in valid_fsdp_modes:
            raise ValueError(
                f"Invalid veomni fsdp_mode={self.fsdp_mode!r}; expected one of {list(valid_fsdp_modes)}."
            )
        if not isinstance(self.reshard_after_backward, bool):
            raise ValueError(
                f"veomni.reshard_after_backward must be a bool, got {self.reshard_after_backward!r}."
            )
        if isinstance(self.hyper_parallel, Mapping):
            kwargs = {k: v for k, v in self.hyper_parallel.items() if k != "_target_"}
            object.__setattr__(self, "hyper_parallel", HyperParallelFSDPConfig(**kwargs))
        elif not isinstance(self.hyper_parallel, HyperParallelFSDPConfig):
            raise ValueError(
                "veomni.hyper_parallel must be a HyperParallelFSDPConfig or mapping, "
                f"got {type(self.hyper_parallel).__name__}."
            )
        if self.fsdp_mode == "hyper_fsdp2" and self.low_precision_reduce_scatter_comm:
            raise ValueError("low_precision_reduce_scatter_comm is not supported with fsdp_mode='hyper_fsdp2'.")


@dataclass
class OmniLossConfig(BaseConfig):
    """Loss hyperparameters for omni AR direct-preference training.

    Which config block to use depends on algorithm.trainer_type (OmniAlgoConfig):

    * policy_gradient (online RL: GSPO, GRPO, PPO, ...): use verl's inherited
      actor_rollout_ref.actor.policy_loss (PolicyLossConfig) and sibling
      actor fields such as clip_ratio_low, clip_ratio_high,
      loss_agg_mode, use_kl_loss, and kl_loss_coef. Those are consumed
      by verl.trainer.ppo.core_algos via get_policy_loss_fn(). This
      dataclass is not read on that path.
    * direct_preference (offline/online DPO): use this block at YAML path
      actor_rollout_ref.actor.omni_loss. Consumed by
      verl_omni.trainer.omni.omni_algos (OmniDPOLoss) and
      OmniDirectPreferenceRayTrainer.

    Field reference (direct_preference only)
    ----------------------------------------

    loss_mode:
        Preference loss registry key. Currently only "dpo" is supported.
    beta:
        DPO inverse temperature β. Scales the log-probability margin between
        policy and reference on chosen vs. rejected pairs before the sigmoid/IPO
        loss. Typical values for token-level AR DPO are ~0.01–0.5 (default 0.1).
    label_smoothing:
        Label smoothing for the Bradley-Terry sigmoid DPO loss (cDPO). 0.0
        disables smoothing; values in (0, 1) soften chosen/rejected targets.
        Ignored when loss_type="ipo".
    loss_type:
        "sigmoid" — standard DPO -log σ(β·Δlogπ); "ipo" — identity
        preference optimization (squared error on the implicit reward).
    average_log_prob:
        If True, sequence log-probs are averaged over response tokens before
        the pairwise DPO margin; if False, token log-probs are summed (TRL
        default). Passed through the engine micro-batch for log-prob aggregation.
    refer_model_precision:
        Parameter dtype for the reference (frozen) policy during ref log-prob
        computation, e.g. "bfloat16" or "float32". Policy (trainable)
        precision is controlled separately by actor.fsdp_config.model_dtype.
    """

    loss_mode: str = "dpo"
    beta: float = 0.1
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"
    average_log_prob: bool = False
    refer_model_precision: str = "bfloat16"

    def __post_init__(self):
        if self.loss_mode not in {"dpo"}:
            raise ValueError(f"Unsupported omni loss_mode={self.loss_mode!r}; currently supported: ['dpo'].")
        if self.loss_type not in {"sigmoid", "ipo"}:
            raise ValueError(f"Invalid omni DPO loss_type={self.loss_type!r}; expected 'sigmoid' or 'ipo'.")
        if self.beta <= 0:
            raise ValueError(f"Omni DPO beta must be positive, got {self.beta}.")


def _validate_omni_actor(config: "OmniActorConfig | OmniVeOmniActorConfig") -> None:
    """Shared validation for the omni actor configs, which differ only by training engine."""
    if config.trainer_type not in ["direct_preference", "policy_gradient"]:
        raise ValueError(
            f"Invalid omni trainer_type={config.trainer_type}; expected ['direct_preference', 'policy_gradient']."
        )
    if config.trainer_type == "direct_preference" and config.omni_loss is None:
        raise ValueError(f"{type(config).__name__}.omni_loss is required for direct_preference training.")


@dataclass
class OmniActorConfig(FSDPActorConfig):
    """FSDP actor config for omni model training."""

    trainer_type: str = "direct_preference"  # "direct_preference" or "policy_gradient"
    omni_loss: OmniLossConfig = field(default_factory=OmniLossConfig)

    def __post_init__(self):
        super().__post_init__()
        _validate_omni_actor(self)


@dataclass
class OmniVeOmniActorConfig(VeOmniActorConfig):
    """VeOmni actor config for omni model training.

    ``OmniActorConfig`` extends verl's FSDP actor config, so it cannot carry the
    ``veomni`` engine block. This is the same pair of omni-only fields grafted
    onto ``VeOmniActorConfig`` instead, which is what ``model_engine=veomni``
    composes for ``actor_rollout_ref.actor``.
    """

    trainer_type: str = "direct_preference"  # "direct_preference" or "policy_gradient"
    omni_loss: OmniLossConfig = field(default_factory=OmniLossConfig)

    def __post_init__(self):
        super().__post_init__()
        _validate_omni_actor(self)
