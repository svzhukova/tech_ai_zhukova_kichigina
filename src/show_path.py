"""Полный путь котика за один эпизод: картинка с маршрутом + пошаговый текст.

    python -m src.show_path --model models/base_ppo_seed0.zip --algo ppo --only-win
    python -m src.show_path --random            # для сравнения: путь случайной политики
Результат: docs/path.png и разбор шагов в терминале.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from src.cat_env import CatCoinEnv

ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}


def run_episode(env, seed, model=None):
    obs, _ = env.reset(seed=seed)
    start = env.cat
    coins0, traps0 = set(env.coins), set(env.traps)
    path, actions, rewards, collected = [start], [], [], []
    done, term = False, False
    while not done:
        if model is None:
            a = env.action_space.sample()
        else:
            a = int(model.predict(obs, deterministic=True)[0])
        coins_before = set(env.coins)
        obs, r, term, trunc, _ = env.step(a)
        path.append(env.cat)
        actions.append(a)
        rewards.append(r)
        if env.cat in coins_before:
            collected.append((len(actions), env.cat))
        done = term or trunc
    won = term and not env.coins
    return dict(start=start, coins=coins0, traps=traps0, path=path, actions=actions,
                rewards=rewards, collected=collected, won=won, size=env.size)


def draw(ep, out):
    n = ep["size"]
    fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks(range(n + 1))
    ax.set_yticks(range(n + 1))
    ax.grid(True, color="#cccccc")
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    for r, c in ep["traps"]:
        ax.add_patch(Rectangle((c + 0.1, r + 0.1), 0.8, 0.8, color="#d9534f"))
        ax.text(c + 0.5, r + 0.55, "x", ha="center", va="center", color="white", fontsize=18, weight="bold")
    for r, c in ep["coins"]:
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.3, color="#f5c518", ec="#b8860b", lw=2))
    for step, (r, c) in ep["collected"]:
        ax.text(c + 0.5, r + 0.5, str(ep["collected"].index((step, (r, c))) + 1),
                ha="center", va="center", fontsize=13, weight="bold", color="#5a4300")
    xs = [c + 0.5 for r, c in ep["path"]]
    ys = [r + 0.5 for r, c in ep["path"]]
    # маленький сдвиг, чтобы повторные проходы по клетке были различимы
    for i in range(len(xs) - 1):
        ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.8, alpha=0.8,
                                    shrinkA=6, shrinkB=6))
    sr, sc = ep["start"]
    ax.add_patch(Circle((sc + 0.5, sr + 0.5), 0.14, color="#2ca02c", zorder=5))
    ax.text(sc + 0.5, sr + 0.2, "старт", ha="center", fontsize=9, color="#2ca02c", weight="bold")
    er, ec = ep["path"][-1]
    ax.add_patch(Circle((ec + 0.5, er + 0.5), 0.14, color="#ff9f43", zorder=5))
    ax.text(ec + 0.5, er + 0.85, "финиш", ha="center", fontsize=9, color="#c26a00", weight="bold")
    result = "победа" if ep["won"] else "не победил"
    ax.set_title(f"Путь котика: {len(ep['actions'])} шагов, награда {sum(ep['rewards']):.2f} ({result})")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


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
    p.add_argument("--out", default="docs/path.png")
    args = p.parse_args()

    model = None
    if not args.random:
        from stable_baselines3 import DQN, PPO

        model = (DQN if args.algo == "dqn" else PPO).load(args.model, device="cpu")

    env = CatCoinEnv(args.size, args.n_coins, args.n_traps)
    tries = args.max_tries if args.only_win else 1
    for i in range(tries):
        ep = run_episode(env, args.seed + i, model)
        if ep["won"] or not args.only_win:
            break
    else:
        print(f"Победного эпизода за {tries} попыток не нашлось (показываю последний).")

    draw(ep, args.out)
    print(f"seed эпизода: {args.seed + i}")
    print("Старт:", ep["start"])
    print("Пошагово (стрелка, позиция (строка, столбец), награда):")
    for k, (a, pos, r) in enumerate(zip(ep["actions"], ep["path"][1:], ep["rewards"]), 1):
        mark = "  <- монетка!" if any(s == k for s, _ in ep["collected"]) else ""
        print(f"  {k:2d}. {ARROWS[a]} -> {pos}  {r:+.2f}{mark}")
    print("Маршрут:", " ".join(ARROWS[a] for a in ep["actions"]))
    print(f"Итого: {len(ep['actions'])} шагов, награда {sum(ep['rewards']):.2f}, "
          f"{'ПОБЕДА' if ep['won'] else 'без победы'}")
    print("Картинка:", args.out)


if __name__ == "__main__":
    main()
