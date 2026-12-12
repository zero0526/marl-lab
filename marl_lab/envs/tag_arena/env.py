"""A compact, deterministic grid tag game used as a plugin example."""

import jax
import jax.numpy as jnp

from marl_lab.core.env_protocol import EnvSpec
from marl_lab.core.registry import register_env
from marl_lab.core.spaces import Discrete
from marl_lab.core.types import TimeStep
from marl_lab.envs.common.grid import move_on_grid
from marl_lab.envs.tag_arena.state import TagArenaState


@register_env("tag_arena")
class TagArena:
    """Two agents move on a square board; agent zero tags agent one on contact."""

    def __init__(self, size: int = 7, max_episode_steps: int = 100) -> None:
        self.size = size
        self.spec = EnvSpec(2, (2, 2), Discrete(5), (4,), max_episode_steps, "tag_arena")

    def _observe(self, state: TagArenaState) -> jax.Array:
        return state.positions.astype(jnp.float32) / (self.size - 1)

    def reset(self, key: jax.Array) -> tuple[TagArenaState, TimeStep]:
        positions = jnp.asarray(((0, 0), (self.size - 1, self.size - 1)), dtype=jnp.int32)
        state = TagArenaState(positions, jnp.asarray(0, jnp.int32), jnp.asarray(False))
        zeros = jnp.zeros((2,), dtype=jnp.float32)
        ts = TimeStep(self._observe(state), positions.reshape(-1).astype(jnp.float32), zeros,
                      jnp.asarray(False), jnp.asarray(False), {"caught": jnp.asarray(False)})
        return state, ts

    def step(self, key: jax.Array, state: TagArenaState, action: jax.Array) -> tuple[TagArenaState, TimeStep]:
        positions = jax.vmap(lambda p, a: move_on_grid(p, a, self.size, self.size))(
            state.positions, action
        )
        caught = state.caught | jnp.all(positions[0] == positions[1])
        next_state = TagArenaState(positions, state.step_count + 1, caught)
        truncated = (next_state.step_count >= self.spec.max_episode_steps) & ~caught
        reward = jnp.asarray((caught.astype(jnp.float32), -caught.astype(jnp.float32)))
        ts = TimeStep(self._observe(next_state), positions.reshape(-1).astype(jnp.float32), reward,
                      caught, truncated, {"caught": caught})
        return next_state, ts
