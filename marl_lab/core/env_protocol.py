"""Environment interface and static metadata contracts."""

from dataclasses import dataclass
from typing import Protocol

import jax

from marl_lab.core.spaces import Discrete
from marl_lab.core.types import TimeStep


@dataclass(frozen=True)
class EnvSpec:
    num_agents: int
    observation_shape: tuple[int, ...]
    action_space: Discrete
    global_state_shape: tuple[int, ...]
    max_episode_steps: int
    name: str


class MultiAgentEnv(Protocol):
    spec: EnvSpec

    def reset(self, key: jax.Array) -> tuple[object, TimeStep]: ...

    def step(self, key: jax.Array, state: object, action: jax.Array) -> tuple[object, TimeStep]: ...
