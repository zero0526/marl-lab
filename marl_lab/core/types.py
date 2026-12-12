"""Common array containers; NamedTuples are JAX PyTrees by default."""

from typing import NamedTuple

import jax


class TimeStep(NamedTuple):
    observation: jax.Array
    state: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    info: dict[str, jax.Array]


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
