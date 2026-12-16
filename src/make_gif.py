"""Гифка с игрой котика: случайная политика или обученная модель.

    python -m src.make_gif --random --out docs/random.gif
    python -m src.make_gif --model models/base_ppo_seed0.zip --algo ppo --out docs/ppo.gif
"""
from __future__ import annotations

import argparse

import imageio.v2 as imageio

from src.cat_env import CatCoinEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--algo", choices=["dqn", "ppo"], default="ppo")
    p.add_argument("--random", action="store_true")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--only-win", action="store_true", help="искать эпизод с победой (перебор seed'ов)")
    p.add_argument("--max-tries", type=int, default=500)
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--n-coins", type=int, default=5)
    p.add_argument("--n-traps", type=int, default=3)
    p.add_argument("--out", default="docs/cat.gif")
    p.add_argument(
    "--only-win",
    action="store_true",
    help="искать эпизод с победой (перебор seed'ов)"
)
    p.add_argument("--max-tries", type=int, default=500)
    args = p.parse_args()

    model = None
    if not args.random:
        from stable_baselines3 import DQN, PPO

        model = (DQN if args.algo == "dqn" else PPO).load(args.model, device="cpu")

    env = CatCoinEnv(args.size, args.n_coins, args.n_traps)

    def play(seed):
        obs, _ = env.reset(seed=seed)
        frames = [env.render()]
        done, term = False, False
        while not done:
            action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
            obs, _, term, trunc, _ = env.step(action)
            frames.append(env.render())
            done = term or trunc
        return frames, term and not env.coins

    tries = args.max_tries if args.only_win else 1
    for i in range(tries):
        frames, won = play(args.seed + i)
        if won or not args.only_win:
            break
    else:
        print(f"Победного эпизода за {tries} попыток не нашлось (беру последний).")
    print("seed эпизода:", args.seed + i, "| победа:", won)
    frames += [frames[-1]] * 3  # пауза на последнем кадре
    imageio.mimsave(args.out, frames, duration=0.35, loop=0)
    print("Сохранено:", args.out, f"({len(frames)} кадров)")


if __name__ == "__main__":
    main()
