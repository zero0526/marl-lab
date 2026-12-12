"""Common array containers; NamedTuples are JAX PyTrees by default."""

from typing import NamedTuple

import jax
from flax import struct
from marl_lab.core.spaces import Discrete
from dataclasses import dataclass
from marl_lab.core.spaces import Box

@struct.dataclass
class TimeStep:
    """Đầu ra chuẩn hóa cho mọi môi trường trong hệ thống."""
    obs: jax.Array                  # (num_agents, *obs_shape)
    global_state: jax.Array         # (*state_shape,) cho CTDE (MAPPO, QMIX)
    avail_actions: jax.Array        # (num_agents, num_actions) bool mask
    reward: jax.Array               # (num_agents,)
    done: jax.Array                 # (num_agents,)
    info: dict[str, jax.Array]      # Metric vô hướng (vd: episode_done, alive_count)


class ActionOutput(NamedTuple):
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    state: jax.Array | None = None


class EvalFrame(NamedTuple):
    observation: jax.Array
    action: jax.Array
    reward: jax.Array
    state: jax.Array


class TrainMetrics(NamedTuple):
    loss: jax.Array
    policy_loss: jax.Array
    value_loss: jax.Array
    entropy: jax.Array
    update_step: jax.Array

@dataclass(frozen=True)
class EnvSpec:
    num_agents: int
    obs_space: Box
    action_space: Discrete
    global_state_shape: Box
    max_episode_steps: int
    name: str