import jax
import jax.numpy as jnp

from marl_lab.core.registry import register_env
from marl_lab.core.spaces import Box, Discrete
from marl_lab.core.types import EnvSpec, TimeStep
from marl_lab.envs.snake_arena.state import SnakeParams, SnakeState

# 0: Up, 1: Down, 2: Left, 3: Right
DELTAS = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=jnp.int32)
OPPOSITE = jnp.array([1, 0, 3, 2], dtype=jnp.int32)


@register_env("snake_arena")
class SnakeArenaEnv:
    def __init__(
        self,
        grid_size: int = 12,
        num_agents: int = 2,
        num_food: int = 3,
        init_length: int = 3,
        max_len: int = 32,
    ):
        assert num_agents <= grid_size // 2, "grid_size quá nhỏ so với num_agents"
        assert init_length <= max_len
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.num_food = num_food
        self.init_length = init_length
        self.max_len = max_len

    @property
    def spec(self) -> EnvSpec:
        g, n = self.grid_size, self.num_agents
        return EnvSpec(
            num_agents=n,
            # 5 kênh: own_head, own_body, other_heads, other_bodies, food
            obs_space=Box(low=0.0, high=1.0, shape=(g, g, 5)),
            # Global state cho CTDE: đầu/thân từng agent + food
            global_state_space=Box(low=0.0, high=1.0, shape=(g, g, 2 * n + 1)),
            action_space=Discrete(n=4),
        )

    def default_params(self) -> SnakeParams:
        return SnakeParams()

    def reset(
        self, key: jax.Array, params: SnakeParams
    ) -> tuple[SnakeState, TimeStep]:
        g, n, l = self.grid_size, self.num_agents, self.max_len
        k_perm, k_food = jax.random.split(key)

        # Tạo vị trí xuất phát đối xứng và tráo ngẫu nhiên slot để tránh agent overfit vị trí
        slot_ids = jax.random.permutation(k_perm, n)
        rows = (slot_ids + 1) * g // (n + 1)
        is_even = (slot_ids % 2) == 0

        head_cols = jnp.where(is_even, self.init_length, g - 1 - self.init_length)
        directions = jnp.where(is_even, 3, 2).astype(jnp.int32)  # Right vs Left

        # Dựng thân ban đầu dọc theo hàng
        offsets = jnp.arange(l, dtype=jnp.int32)[None, :]  # (1, L)
        body_cols = jnp.where(
            is_even[:, None],
            head_cols[:, None] - offsets,
            head_cols[:, None] + offsets,
        )
        body_cols = jnp.clip(body_cols, 0, g - 1)
        body_rows = jnp.broadcast_to(rows[:, None], (n, l))
        body = jnp.stack([body_rows, body_cols], axis=-1).astype(jnp.int32)

        lengths = jnp.full((n,), self.init_length, dtype=jnp.int32)
        alive = jnp.ones((n,), dtype=jnp.bool_)

        # Sinh mồi không trùng thân rắn
        snake_occ = self._snake_occupancy(body, lengths, alive)
        dummy_food = jnp.zeros((self.num_food, 2), dtype=jnp.int32)
        food = self._respawn_food(
            k_food, dummy_food, jnp.ones((self.num_food,), dtype=jnp.bool_), snake_occ
        )

        state = SnakeState(
            body=body,
            lengths=lengths,
            directions=directions,
            alive=alive,
            food=food,
            step_count=jnp.array(0, dtype=jnp.int32),
        )
        timestep = self._build_timestep(
            state=state,
            reward=jnp.zeros((n,), dtype=jnp.float32),
            episode_done=jnp.array(False),
            ate_food=jnp.zeros((n,), dtype=jnp.bool_),
        )
        return state, timestep

    def step(
        self,
        key: jax.Array,
        state: SnakeState,
        actions: jax.Array,
        params: SnakeParams,
    ) -> tuple[SnakeState, TimeStep]:
        g, n, l = self.grid_size, self.num_agents, self.max_len

        # 1. Chặn quay đầu 180 độ (phòng trường hợp thuật toán bỏ qua action_mask)
        is_reverse = actions == OPPOSITE[state.directions]
        eff_actions = jnp.where(is_reverse, state.directions, actions)

        # 2. Di chuyển đầu rắn
        old_heads = state.body[:, 0, :]
        moved_heads = old_heads + DELTAS[eff_actions]
        new_heads = jnp.where(state.alive[:, None], moved_heads, old_heads)

        # 3. Kiểm tra đâm tường
        hit_wall = (
            (new_heads[:, 0] < 0)
            | (new_heads[:, 0] >= g)
            | (new_heads[:, 1] < 0)
            | (new_heads[:, 1] >= g)
        )

        # 4. Kiểm tra ăn mồi (chỉ rắn sống & không đâm tường)
        valid_mover = state.alive & (~hit_wall)
        match_food = jnp.all(
            new_heads[:, None, :] == state.food[None, :, :], axis=-1
        ) & valid_mover[:, None]  # (N, F)
        ate_food = jnp.any(match_food, axis=-1)   # (N,)
        food_eaten = jnp.any(match_food, axis=0)  # (F,)

        # 5. Dịch thân & tăng chiều dài nếu ăn mồi
        shifted_body = jnp.concatenate(
            [new_heads[:, None, :], state.body[:, :-1, :]], axis=1
        )
        new_body = jnp.where(state.alive[:, None, None], shifted_body, state.body)
        new_lengths = jnp.where(
            ate_food, jnp.minimum(state.lengths + 1, l), state.lengths
        )

        # 6. Kiểm tra va chạm thân (tự cắn, cắn đối thủ, đấu đầu, hoán đổi đầu)
        seg_active = (jnp.arange(l)[None, :] < new_lengths[:, None]) & state.alive[:, None]
        same_pos = jnp.all(
            new_heads[:, None, None, :] == new_body[None, :, :, :], axis=-1
        )  # (N_agent, N_target, L)
        self_head = (
            jnp.arange(n)[:, None, None] == jnp.arange(n)[None, :, None]
        ) & (jnp.arange(l)[None, None, :] == 0)
        hit_body = jnp.any(same_pos & seg_active[None, :, :] & (~self_head), axis=(1, 2))

        # 7. Cập nhật trạng thái sống/chết đồng thời
        died_now = state.alive & (hit_wall | hit_body)
        new_alive = state.alive & (~died_now)
        new_dirs = jnp.where(new_alive, eff_actions, state.directions)

        # 8. Sinh lại các quả mồi vừa bị ăn trên ô trống
        snake_occ = self._snake_occupancy(new_body, new_lengths, new_alive)
        new_food = self._respawn_food(key, state.food, food_eaten, snake_occ)

        # 9. Tính thưởng & điều kiện kết thúc
        new_step = state.step_count + 1
        min_alive = 1 if n > 1 else 0
        episode_done = (new_step >= params.max_steps) | (jnp.sum(new_alive) <= min_alive)

        reward = (
            ate_food.astype(jnp.float32) * params.food_reward
            + died_now.astype(jnp.float32) * params.death_penalty
            + new_alive.astype(jnp.float32) * params.step_reward
        )

        next_state = SnakeState(
            body=new_body,
            lengths=new_lengths,
            directions=new_dirs,
            alive=new_alive,
            food=new_food,
            step_count=new_step,
        )
        timestep = self._build_timestep(next_state, reward, episode_done, ate_food)
        return next_state, timestep

    # --- Các hàm nội bộ thuần JAX ---

    def _snake_occupancy(
        self, body: jax.Array, lengths: jax.Array, alive: jax.Array
    ) -> jax.Array:
        """Trả về lưới bool (G, G) đánh dấu mọi ô đang bị rắn sống chiếm giữ."""
        g, l = self.grid_size, self.max_len
        safe_body = jnp.clip(body, 0, g - 1)
        active = (jnp.arange(l)[None, :] < lengths[:, None]) & alive[:, None]
        grid = jnp.zeros((g, g), dtype=jnp.int32).at[
            safe_body[..., 0], safe_body[..., 1]
        ].add(active.astype(jnp.int32))
        return grid > 0

    def _respawn_food(
        self,
        key: jax.Array,
        food: jax.Array,
        food_eaten: jax.Array,
        snake_occ: jax.Array,
    ) -> jax.Array:
        g = self.grid_size
        # Giữ nguyên các quả mồi chưa bị ăn là ô đã chiếm chỗ
        uneaten = ~food_eaten
        food_occ = jnp.zeros((g, g), dtype=jnp.int32).at[
            food[:, 0], food[:, 1]
        ].add(uneaten.astype(jnp.int32)) > 0
        occ = snake_occ | food_occ

        def _spawn_one(carry, item):
            occ_grid, rng = carry
            old_pos, eaten = item
            rng, subkey = jax.random.split(rng)
            logits = jnp.where(occ_grid.reshape(-1), -1e9, 0.0)
            flat_idx = jax.random.categorical(subkey, logits)
            cand_pos = jnp.array([flat_idx // g, flat_idx % g], dtype=jnp.int32)
            new_pos = jnp.where(eaten, cand_pos, old_pos)
            occ_grid = occ_grid.at[new_pos[0], new_pos[1]].set(True)
            return (occ_grid, rng), new_pos

        _, new_food = jax.lax.scan(_spawn_one, (occ, key), (food, food_eaten))
        return new_food

    def _build_timestep(
        self,
        state: SnakeState,
        reward: jax.Array,
        episode_done: jax.Array,
        ate_food: jax.Array,
    ) -> TimeStep:
        g, n, l = self.grid_size, self.num_agents, self.max_len
        safe_body = jnp.clip(state.body, 0, g - 1)
        agent_ids = jnp.arange(n)[:, None]

        # Kênh đầu rắn (N, G, G)
        head_grid = (
            jnp.zeros((n, g, g), dtype=jnp.int32)
            .at[jnp.arange(n), safe_body[:, 0, 0], safe_body[:, 0, 1]]
            .add(state.alive.astype(jnp.int32))
            > 0
        ).astype(jnp.float32)

        # Kênh thân rắn (từ đốt 1..L-1) (N, G, G)
        body_active = (
            (jnp.arange(1, l)[None, :] < state.lengths[:, None])
            & state.alive[:, None]
        )
        body_grid = (
            jnp.zeros((n, g, g), dtype=jnp.int32)
            .at[agent_ids, safe_body[:, 1:, 0], safe_body[:, 1:, 1]]
            .add(body_active.astype(jnp.int32))
            > 0
        ).astype(jnp.float32)

        # Kênh mồi (G, G)
        food_grid = (
            jnp.zeros((g, g), dtype=jnp.int32)
            .at[state.food[:, 0], state.food[:, 1]]
            .add(1)
            > 0
        ).astype(jnp.float32)

        # Local obs cho từng agent: (N, G, G, 5)
        other_heads = jnp.clip(jnp.sum(head_grid, axis=0, keepdims=True) - head_grid, 0.0, 1.0)
        other_bodies = jnp.clip(jnp.sum(body_grid, axis=0, keepdims=True) - body_grid, 0.0, 1.0)
        food_ch = jnp.broadcast_to(food_grid[None, :, :], (n, g, g))
        obs = jnp.stack([head_grid, body_grid, other_heads, other_bodies, food_ch], axis=-1)

        # Global state cho CTDE: (G, G, 2N + 1)
        global_state = jnp.concatenate(
            [
                jnp.moveaxis(head_grid, 0, -1),
                jnp.moveaxis(body_grid, 0, -1),
                food_grid[..., None],
            ],
            axis=-1,
        )

        # Action mask: chặn hướng ngược lại (agent chết luôn trả về all-True để tránh NaN ở softmax)
        opp = OPPOSITE[state.directions]
        avail_actions = jnp.arange(4)[None, :] != opp[:, None]
        avail_actions = jnp.where(state.alive[:, None], avail_actions, True)

        dones = (~state.alive) | episode_done
        return TimeStep(
            obs=obs,
            global_state=global_state,
            avail_actions=avail_actions,
            reward=reward,
            done=dones,
            info={
                "episode_done": episode_done,
                "alive_count": jnp.sum(state.alive).astype(jnp.float32),
                "food_eaten": jnp.sum(ate_food).astype(jnp.float32),
            },
        )