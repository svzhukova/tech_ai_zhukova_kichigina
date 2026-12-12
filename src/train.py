"""Обучение DQN или PPO на CatCoinEnv с несколькими seed'ами.

Пример:
    python -m src.train --algo dqn --seeds 0 1 2 3 4 --timesteps 100000
    python -m src.train --algo ppo --seeds 0 1 2 3 4 --timesteps 100000
Для эксперимента с усложнённой средой:
    python -m src.train --algo dqn --size 8 --n-traps 6 --out results/hard
Результаты: <out>/<algo>/seed_<n>.csv (timesteps, reward, length) и models/<tag>_<algo>_seed<n>.zip
"""
from __future__ import annotations

import argparse
import os

import pandas as pd
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.cat_env import CatCoinEnv


class EpisodeLogger(BaseCallback):
    """Записывает (номер шага среды, награда эпизода, длина эпизода) по окончании каждого эпизода."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.rows.append((self.num_timesteps, float(ep["r"]), int(ep["l"])))
        return True


def make_model(algo, env, seed, lr=None):
    if algo == "dqn":
        return DQN(
            "MlpPolicy", env, seed=seed, device="cpu", verbose=0,
            learning_rate=lr or 1e-3, buffer_size=50_000, learning_starts=1_000,
            batch_size=64, gamma=0.99, train_freq=4, target_update_interval=500,
            exploration_fraction=0.3, exploration_final_eps=0.05,
            policy_kwargs=dict(net_arch=[128, 128]),
        )
    if algo == "ppo":
        return PPO(
            "MlpPolicy", env, seed=seed, device="cpu", verbose=0,
            learning_rate=lr or 3e-4, n_steps=512, batch_size=64, n_epochs=10,
            gamma=0.99, ent_coef=0.01, policy_kwargs=dict(net_arch=[128, 128]),
        )
    raise ValueError(algo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--n-coins", type=int, default=5)
    p.add_argument("--n-traps", type=int, default=3)
    p.add_argument("--lr", type=float, default=None, help="переопределить learning rate")
    p.add_argument("--out", default="results/base")
    args = p.parse_args()

    tag = os.path.basename(args.out.rstrip("/"))
    os.makedirs(os.path.join(args.out, args.algo), exist_ok=True)
    os.makedirs("models", exist_ok=True)

    for seed in args.seeds:
        env = Monitor(CatCoinEnv(args.size, args.n_coins, args.n_traps))
        model = make_model(args.algo, env, seed, args.lr)
        logger = EpisodeLogger()
        model.learn(total_timesteps=args.timesteps, callback=logger)
        df = pd.DataFrame(logger.rows, columns=["timesteps", "reward", "length"])
        path = os.path.join(args.out, args.algo, f"seed_{seed}.csv")
        df.to_csv(path, index=False)
        model.save(f"models/{tag}_{args.algo}_seed{seed}")
        print(f"[{args.algo}] seed={seed}: эпизодов={len(df)}, "
              f"средняя награда (последние 100)={df['reward'].tail(100).mean():.2f} -> {path}")


if __name__ == "__main__":
    main()
