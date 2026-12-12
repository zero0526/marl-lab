import jax
from flax import struct

@struct.dataclass
class SnakeParams:
    max_step: int =200 
    food_reward: float=1.0
    death_penalty: float=-1.0
    step_reward: float=0.001

@struct.dataclass
class SnakeState:
    body: jax.Array #(num_agents, max_len, 2) coordinate of element 0 is head
    lengths: jax.Array # num_agent,) int32
    directions: jax.Array # (num_agent, 4) int 0:down-1:up-2:left-3: right
    alive: jax.Array #(num_agent,) bool
    food: jax.Array #(num_food, 2) corrdinate of food
    step_count: jax.Array # int32
