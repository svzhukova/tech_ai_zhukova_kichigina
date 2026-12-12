import numpy as np
from gymnasium.utils.env_checker import check_env

from src.cat_env import CatCoinEnv


def test_gymnasium_api():
    check_env(CatCoinEnv(), skip_render_check=True)


def test_reset_places_distinct_objects():
    env = CatCoinEnv(size=6, n_coins=5, n_traps=3)
    env.reset(seed=0)
    cells = {env.cat} | env.coins | env.traps
    assert len(cells) == 1 + 5 + 3


def test_wall_keeps_cat_in_place():
    env = CatCoinEnv()
    env.reset(seed=0)
    env.cat = (0, 0)
    env.coins, env.traps = {(5, 5)}, {(5, 4)}
    env.step(0)  # вверх в стену
    assert env.cat == (0, 0)


def test_collect_all_coins_gives_bonus():
    env = CatCoinEnv()
    env.reset(seed=0)
    env.cat, env.coins, env.traps = (0, 0), {(0, 1)}, {(5, 5)}
    _, r, term, _, _ = env.step(3)
    assert term and np.isclose(r, 1.0 + 5.0 - 0.01)


def test_trap_ends_episode_with_penalty():
    env = CatCoinEnv()
    env.reset(seed=0)
    env.cat, env.coins, env.traps = (0, 0), {(5, 5)}, {(0, 1)}
    _, r, term, _, _ = env.step(3)
    assert term and np.isclose(r, -1.0 - 0.01)


def test_time_limit_truncates():
    env = CatCoinEnv(max_steps=3)
    env.reset(seed=0)
    env.cat, env.coins, env.traps = (0, 0), {(5, 5)}, {(5, 4)}
    for _ in range(3):
        _, _, term, trunc, _ = env.step(0)
    assert trunc and not term
