"""JAX PyTree state for the tag arena."""

from typing import NamedTuple

import jax


class TagArenaState(NamedTuple):
    positions: jax.Array
    step_count: jax.Array
    caught: jax.Array
