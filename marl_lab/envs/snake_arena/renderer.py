import numpy as np
import pygame

from marl_lab.core.registry import register_renderer

PALETTE = [
    (66, 184, 131),   # Agent 0: Xanh ngọc
    (77, 150, 255),   # Agent 1: Xanh dương
    (255, 195, 0),    # Agent 2: Vàng
    (199, 125, 255),  # Agent 3: Tím
]
DEAD_COLOR = (95, 95, 105)
BG_COLOR = (22, 24, 30)
GRID_COLOR = (36, 40, 50)
FOOD_COLOR = (235, 77, 75)


@register_renderer("snake_arena")
class SnakeArenaRenderer:
    def __init__(self, grid_size: int = 12, cell_size: int = 44):
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.board_px = grid_size * cell_size
        self._font = None

    def _get_font(self) -> pygame.font.Font:
        if self._font is None:
            self._font = pygame.font.SysFont("consolas", 14, bold=True)
        return self._font

    def render(
        self,
        surface: pygame.Surface,
        frame_state: dict[str, np.ndarray],
        offset: tuple[int, int] = (0, 0),
    ) -> None:
        """
        Vẽ 1 frame duy nhất từ dict NumPy:
        frame_state gồm: body (N,L,2), lengths (N,), directions (N,), alive (N,), food (F,2)
        """
        ox, oy = offset
        cs = self.cell_size

        # 1. Nền & lưới
        board_rect = pygame.Rect(ox, oy, self.board_px, self.board_px)
        pygame.draw.rect(surface, BG_COLOR, board_rect)
        for i in range(self.grid_size + 1):
            pygame.draw.line(surface, GRID_COLOR, (ox + i * cs, oy), (ox + i * cs, oy + self.board_px))
            pygame.draw.line(surface, GRID_COLOR, (ox, oy + i * cs), (ox + self.board_px, oy + i * cs))

        # 2. Vẽ mồi
        for r, c in frame_state["food"]:
            cx = ox + int(c) * cs + cs // 2
            cy = oy + int(r) * cs + cs // 2
            pygame.draw.circle(surface, FOOD_COLOR, (cx, cy), cs // 3)

        # 3. Vẽ từng con rắn
        body = frame_state["body"]
        lengths = frame_state["lengths"]
        alive = frame_state["alive"]
        directions = frame_state["directions"]
        font = self._get_font()

        for agent_id in range(len(lengths)):
            is_alive = bool(alive[agent_id])
            base_color = PALETTE[agent_id % len(PALETTE)] if is_alive else DEAD_COLOR
            length = int(lengths[agent_id])

            # Vẽ từ đuôi lên đầu để đầu luôn nổi lên trên
            for seg_idx in range(length - 1, -1, -1):
                r, c = int(body[agent_id, seg_idx, 0]), int(body[agent_id, seg_idx, 1])
                if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                    continue

                pad = 3 if seg_idx == 0 else 5
                rect = pygame.Rect(ox + c * cs + pad, oy + r * cs + pad, cs - 2 * pad, cs - 2 * pad)
                color = base_color if seg_idx == 0 else tuple(int(v * 0.78) for v in base_color)
                pygame.draw.rect(surface, color, rect, border_radius=6)

                # Vẽ hướng nhìn & ID ở đầu rắn để dễ soi bug
                if seg_idx == 0:
                    self._draw_direction_marker(surface, rect, int(directions[agent_id]))
                    label = font.render(f"A{agent_id}", True, (15, 15, 20))
                    surface.blit(label, label.get_rect(center=rect.center))

    def _draw_direction_marker(
        self, surface: pygame.Surface, head_rect: pygame.Rect, direction: int
    ) -> None:
        cx, cy = head_rect.center
        offset = head_rect.width // 3
        dx, dy = {0: (0, -offset), 1: (0, offset), 2: (-offset, 0), 3: (offset, 0)}[direction]
        pygame.draw.circle(surface, (250, 250, 250), (cx + dx, cy + dy), 3)