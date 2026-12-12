"""Графики и таблица метрик для DQN vs PPO (и случайной политики как ориентира).

    python -m src.analyze --results results/base --threshold 8
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cat_env import CatCoinEnv
from src.metrics import compute_metrics, curves, load_runs


def random_baseline(episodes=300, **env_kwargs) -> float:
    env = CatCoinEnv(**env_kwargs)
    rewards = []
    for ep in range(episodes):
        env.reset(seed=ep)
        total, done = 0.0, False
        while not done:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            total += r
            done = term or trunc
        rewards.append(total)
    return float(np.mean(rewards))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/base")
    p.add_argument("--threshold", type=float, default=8.0, help="порог награды для sample efficiency")
    p.add_argument("--window", type=int, default=50, help="окно сглаживания (эпизоды)")
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--n-coins", type=int, default=5)
    p.add_argument("--n-traps", type=int, default=3)
    args = p.parse_args()

    colors = {"dqn": "#1f77b4", "ppo": "#d62728"}
    rows, fig_data = [], {}
    for algo in ("dqn", "ppo"):
        try:
            runs = load_runs(args.results, algo)
        except FileNotFoundError as e:
            print("Пропускаю:", e)
            continue
        fig_data[algo] = curves(runs, window=args.window)
        rows.append({"algo": algo.upper(), **compute_metrics(runs, args.threshold, window=args.window)})

    rnd = random_baseline(size=args.size, n_coins=args.n_coins, n_traps=args.n_traps)

    # --- график кривых обучения ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, (grid, c) in fig_data.items():
        m, s = c.mean(axis=0), c.std(axis=0)
        ax.plot(grid, m, label=f"{algo.upper()} (n={len(c)} seed)", color=colors[algo])
        ax.fill_between(grid, m - s, m + s, alpha=0.2, color=colors[algo])
    ax.axhline(args.threshold, ls="--", color="gray", label=f"порог = {args.threshold}")
    ax.axhline(rnd, ls=":", color="black", label=f"случайная политика ({rnd:.2f})")
    ax.set_xlabel("шаги среды")
    ax.set_ylabel("награда за эпизод (сглаженная)")
    ax.set_title("Кривые обучения: среднее ± std по seed'ам")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "learning_curves.png"), dpi=150)

    # --- график отдельных seed'ов (наглядно показывает stability) ---
    fig, axes = plt.subplots(1, len(fig_data), figsize=(5 * len(fig_data), 4), sharey=True, squeeze=False)
    for ax, (algo, (grid, c)) in zip(axes[0], fig_data.items()):
        for i, row in enumerate(c):
            ax.plot(grid, row, alpha=0.7, label=f"seed {i}")
        ax.set_title(f"{algo.upper()}: отдельные seed'ы")
        ax.set_xlabel("шаги среды")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("награда")
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "per_seed_curves.png"), dpi=150)

    # --- таблица метрик ---
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.results, "metrics.csv"), index=False)
    with open(os.path.join(args.results, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(f"Случайная политика: средняя награда {rnd:.2f}\n\n")
        try:
            f.write(df.round(2).to_markdown(index=False))
        except ImportError:  # нет tabulate
            f.write(df.round(2).to_string(index=False))
    print(df.round(2).to_string(index=False))
    print(f"Случайная политика: {rnd:.2f}")
    print("Сохранено в", args.results)


if __name__ == "__main__":
    main()
