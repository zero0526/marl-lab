"""Algorithm and policy adapter contracts."""

from typing import Protocol

import jax

from marl_lab.core.types import ActionOutput, TrainMetrics


class PolicyAdapter(Protocol):
    def act(self, params: object, observation: jax.Array, key: jax.Array) -> ActionOutput: ...


class MARLAlgorithm(Protocol):
    def init(self, key: jax.Array, observation: jax.Array) -> object: ...

    def update(self, params: object, batch: object, key: jax.Array) -> tuple[object, TrainMetrics]: ...

    def policy(self, params: object) -> PolicyAdapter: ...
