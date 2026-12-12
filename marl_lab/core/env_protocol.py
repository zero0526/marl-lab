from typing import Any, Protocol
import jax
from marl_lab.core.types import EnvSpec, TimeStep

class MultiAgentEnv(Protocol):
    @property
    def spec(self) -> EnvSpec: ...

    def default_params(self) -> Any: ...

    def reset(
        self, key: jax.Array, params: Any
    ) -> tuple[Any, TimeStep]: ...

    def step(
        self, key: jax.Array, state: Any, actions: jax.Array, params: Any
    ) -> tuple[Any, TimeStep]: ...