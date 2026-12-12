import jax
import jax.numpy as jnp
import numpy as np

# 1. Import env để kích hoạt @register_env (KHÔNG dính Pygame)
import marl_lab.envs.snake_arena.env  # noqa: F401
from marl_lab.core.registry import make_env

env = make_env("snake_arena", grid_size=12, num_agents=2, num_food=3)
params = env.default_params()

# --- A. Kiểm tra vectorization (giả lập training) ---
batch_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
batch_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

keys = jax.random.split(jax.random.PRNGKey(0), 1024)
states, ts = batch_reset(keys, params)
assert ts.obs.shape == (1024, 2, 12, 12, 5)
assert ts.global_state.shape == (1024, 12, 12, 5)

# --- B. Rollout 1 episode bằng lax.scan & lưu ra SSD ---
@jax.jit
def rollout_episode(rng):
    rng, k_reset = jax.random.split(rng)
    init_state, init_ts = env.reset(k_reset, params)

    def _step(carry, _):
        state, ts, key = carry
        key, k_act, k_env = jax.random.split(key, 3)
        # Lấy mẫu action hợp lệ theo avail_actions
        logits = jnp.where(ts.avail_actions, 0.0, -1e9)
        actions = jax.random.categorical(k_act, logits)
        next_state, next_ts = env.step(k_env, state, actions, params)
        return (next_state, next_ts, key), (state, actions, next_ts.reward)

    _, (traj_states, traj_actions, traj_rewards) = jax.lax.scan(
        _step, (init_state, init_ts, rng), None, length=params.max_steps
    )
    return traj_states, traj_actions, traj_rewards

traj_states, traj_actions, traj_rewards = jax.device_get(
    rollout_episode(jax.random.PRNGKey(42))
)

np.savez_compressed(
    "replay_snake_step_0.npz",
    body=traj_states.body,
    lengths=traj_states.lengths,
    directions=traj_states.directions,
    alive=traj_states.alive,
    food=traj_states.food,
    actions=traj_actions,
    rewards=traj_rewards,
)

# --- C. Mở lại từ SSD bằng Pygame (tương ứng scripts/watch.py) ---
import pygame
from marl_lab.envs.snake_arena.renderer import SnakeArenaRenderer

data = np.load("replay_snake_step_0.npz")
num_frames = data["body"].shape[0]
renderer = SnakeArenaRenderer(grid_size=12, cell_size=44)

pygame.init()
screen = pygame.display.set_mode((renderer.board_px, renderer.board_px))
clock = pygame.time.Clock()
t, paused, running = 0, False, True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_RIGHT:
                t = min(t + 1, num_frames - 1)
            elif event.key == pygame.K_LEFT:
                t = max(t - 1, 0)

    frame = {k: data[k][t] for k in ("body", "lengths", "directions", "alive", "food")}
    renderer.render(screen, frame)
    pygame.display.set_caption(f"Snake Replay | Frame {t}/{num_frames - 1} | Reward: {data['rewards'][t]}")
    pygame.display.flip()

    if not paused:
        t = (t + 1) % num_frames
    clock.tick(10)

pygame.quit()