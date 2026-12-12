"""Grid coordinate helpers shared by simple 2D environments."""

import jax
import jax.numpy as jnp


def move_on_grid(position: jax.Array, action: jax.Array, width: int, height: int) -> jax.Array:
    """Apply stay/up/right/down/left actions and clamp to grid bounds."""
    offsets = jnp.asarray(((0, 0), (0, -1), (1, 0), (0, 1), (-1, 0)), dtype=position.dtype)
    return jnp.clip(position + offsets[action], (0, 0), (width - 1, height - 1))
