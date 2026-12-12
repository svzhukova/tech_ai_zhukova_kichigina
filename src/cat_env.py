"""Среда CatCoinEnv: котик собирает монетки на сетке и обходит ловушки.

Пространство действий: 0 - вверх, 1 - вниз, 2 - влево, 3 - вправо.
Наблюдение: obs_mode="features" (по умолчанию) - 17 чисел (соседние клетки, направление к ближайшей
монетке и ловушке); obs_mode="grid" - вектор 3*size*size (каналы: котик, монетки, ловушки).
Награды:
    +1.0   за монетку
    +5.0   бонус, если собраны все монетки (эпизод завершается)
    -1.0   за ловушку (эпизод завершается)
    -0.01  штраф за каждый шаг (чтобы котик не бродил без дела)
    + shaping: небольшая подсказка за приближение к ближайшей монетке (potential-based, shaping=0 отключает)
Эпизод также обрывается (truncated) по лимиту шагов max_steps.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}


class CatCoinEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, size=6, n_coins=5, n_traps=3, max_steps=50, render_mode=None, shaping=0.0, gamma=0.99, obs_mode="features"):
        super().__init__()
        if n_coins + n_traps + 1 > size * size:
            raise ValueError("Слишком много объектов для такого поля")
        self.size, self.n_coins, self.n_traps = size, n_coins, n_traps
        self.max_steps = max_steps
        self.shaping, self.gamma = shaping, gamma  # shaping=0 отключает подсказку
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)
        if obs_mode not in ("features", "grid"):
            raise ValueError("obs_mode: 'features' или 'grid'")
        self.obs_mode = obs_mode
        if obs_mode == "grid":
            self.observation_space = spaces.Box(0.0, 1.0, shape=(3 * size * size,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(17,), dtype=np.float32)
        self.cat = (0, 0)
        self.coins: set = set()
        self.traps: set = set()
        self.steps = 0

    # ---------- служебное ----------
    def _obs(self):
        if self.obs_mode == "features":
            return self._features()
        grid = np.zeros((3, self.size, self.size), dtype=np.float32)
        grid[0][self.cat] = 1.0
        for c in self.coins:
            grid[1][c] = 1.0
        for t in self.traps:
            grid[2][t] = 1.0
        return grid.reshape(-1)

    def _features(self):
        """Компактное наблюдение (17 чисел): что в 4 соседних клетках (стена/ловушка/монетка),
        смещение до ближайшей монетки и ловушки (в долях размера поля), доля оставшихся монеток."""
        r0, c0 = self.cat
        f = []
        for dr, dc in MOVES.values():
            r, c = r0 + dr, c0 + dc
            wall = not (0 <= r < self.size and 0 <= c < self.size)
            f += [float(wall), float((r, c) in self.traps), float((r, c) in self.coins)]
        for group in (self.coins, self.traps):
            if group:
                r, c = min(group, key=lambda p: abs(p[0] - r0) + abs(p[1] - c0))
                f += [(r - r0) / self.size, (c - c0) / self.size]
            else:
                f += [0.0, 0.0]
        f.append(len(self.coins) / self.n_coins)
        return np.array(f, dtype=np.float32)

    def _potential(self):
        """Потенциал для shaping: минус расстояние (в клетках) до ближайшей монетки."""
        if not self.coins:
            return 0.0
        return -min(abs(self.cat[0] - r) + abs(self.cat[1] - c) for r, c in self.coins)

    # ---------- API Gymnasium ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        idx = self.np_random.choice(len(cells), size=1 + self.n_coins + self.n_traps, replace=False)
        chosen = [cells[i] for i in idx]
        self.cat = chosen[0]
        self.coins = set(chosen[1 : 1 + self.n_coins])
        self.traps = set(chosen[1 + self.n_coins :])
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        phi_before = self._potential()
        dr, dc = MOVES[int(action)]
        r = min(max(self.cat[0] + dr, 0), self.size - 1)  # у стены котик остаётся на месте
        c = min(max(self.cat[1] + dc, 0), self.size - 1)
        self.cat = (r, c)
        self.steps += 1

        reward = -0.01
        terminated = False
        if self.cat in self.coins:
            self.coins.remove(self.cat)
            reward += 1.0
            if not self.coins:
                reward += 5.0
                terminated = True
        if self.cat in self.traps:
            reward -= 1.0
            terminated = True
        if self.shaping and not terminated:
            # potential-based shaping: не меняет оптимальную политику, но подсказывает направление
            reward += self.shaping * (self.gamma * self._potential() - phi_before)
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"coins_left": len(self.coins)}
        return self._obs(), reward, terminated, truncated, info

    # ---------- визуализация ----------
    def render(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Polygon, Rectangle

        n = self.size
        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        ax.set_aspect("equal")
        ax.set_xticks(range(n + 1))
        ax.set_yticks(range(n + 1))
        ax.grid(True, color="#cccccc")
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        for r, c in self.traps:
            ax.add_patch(Rectangle((c + 0.1, r + 0.1), 0.8, 0.8, color="#d9534f"))
            ax.text(c + 0.5, r + 0.55, "x", ha="center", va="center", color="white", fontsize=16, weight="bold")
        for r, c in self.coins:
            ax.add_patch(Circle((c + 0.5, r + 0.5), 0.3, color="#f5c518", ec="#b8860b", lw=2))
        r, c = self.cat
        ax.add_patch(Circle((c + 0.5, r + 0.55), 0.32, color="#ff9f43"))
        ax.add_patch(Polygon([(c + 0.22, r + 0.4), (c + 0.28, r + 0.1), (c + 0.45, r + 0.28)], color="#ff9f43"))
        ax.add_patch(Polygon([(c + 0.78, r + 0.4), (c + 0.72, r + 0.1), (c + 0.55, r + 0.28)], color="#ff9f43"))
        ax.plot([c + 0.4, c + 0.6], [r + 0.5, r + 0.5], "k.", ms=5)
        ax.set_title(f"шаг {self.steps}, монет осталось: {len(self.coins)}", fontsize=10)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img
