"""Small immutable space descriptors that are safe to keep in PyTrees."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Discrete:
    n: int
    dtype: Any = jnp.int32

    @property
    def shape(self) -> tuple[()]:
        return ()

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.randint(key, (), 0, self.n, dtype=self.dtype)


@dataclass(frozen=True)
class Box:
    low: float
    high: float
    shape: tuple[int, ...]
    dtype: Any = jnp.float32

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.uniform(key, self.shape, self.dtype, minval=self.low, maxval=self.high)


@dataclass(frozen=True)
class MultiDiscrete:
    nvec: tuple[int, ...]
    dtype: Any = jnp.int32

    @property
    def shape(self) -> tuple[int]:
        return (len(self.nvec),)

    def sample(self, key: jax.Array) -> jax.Array:
        keys = jax.random.split(key, len(self.nvec))
        limits = jnp.asarray(self.nvec, dtype=self.dtype)
        return jax.vmap(lambda k, n: jax.random.randint(k, (), 0, n, dtype=self.dtype))(keys, limits)
