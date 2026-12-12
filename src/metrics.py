"""Метрики stability и sample efficiency по CSV-логам обучения."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd


def load_runs(results_dir: str, algo: str) -> list[pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(results_dir, algo, "seed_*.csv")))
    if not files:
        raise FileNotFoundError(f"Нет файлов в {results_dir}/{algo}")
    return [pd.read_csv(f) for f in files]


def smooth_on_grid(df: pd.DataFrame, grid: np.ndarray, window: int = 50) -> np.ndarray:
    """Скользящее среднее награды по эпизодам, интерполированное на общую сетку шагов среды."""
    sm = df["reward"].rolling(window, min_periods=1).mean().to_numpy()
    return np.interp(grid, df["timesteps"].to_numpy(), sm)


def curves(runs: list[pd.DataFrame], n_points: int = 200, window: int = 50):
    max_t = min(r["timesteps"].max() for r in runs)
    grid = np.linspace(0, max_t, n_points)
    return grid, np.stack([smooth_on_grid(r, grid, window) for r in runs])  # (seeds, points)


def compute_metrics(runs, threshold: float, tail_frac: float = 0.2, window: int = 50) -> dict:
    """
    Финальная награда  - средняя сглаженная награда в последних tail_frac обучения (mean ± std по seed'ам).
    Stability (между seed'ами) - std финальной награды между seed'ами (меньше = стабильнее).
    Stability (внутри обучения) - std сглаженной награды в хвосте обучения, усреднённая по seed'ам
                                  (меньше = меньше колебаний после выхода на плато).
    Sample efficiency - первый шаг среды, на котором сглаженная награда >= threshold (меньше = лучше);
                        seed'ы, не достигшие порога, не входят в среднее и считаются отдельно.
    """
    grid, c = curves(runs, window=window)
    tail = grid >= (1 - tail_frac) * grid[-1]
    final_per_seed = c[:, tail].mean(axis=1)
    within_std = c[:, tail].std(axis=1)

    steps_to_thr = []
    for row in c:
        hit = np.where(row >= threshold)[0]
        steps_to_thr.append(grid[hit[0]] if len(hit) else np.nan)
    steps_to_thr = np.array(steps_to_thr)
    reached = ~np.isnan(steps_to_thr)

    return {
        "n_seeds": len(runs),
        "final_reward_mean": final_per_seed.mean(),
        "final_reward_std_between_seeds": final_per_seed.std(ddof=1) if len(runs) > 1 else 0.0,
        "tail_std_within_run": within_std.mean(),
        "threshold": threshold,
        "seeds_reached_threshold": int(reached.sum()),
        "steps_to_threshold_mean": float(np.nanmean(steps_to_thr)) if reached.any() else np.nan,
        "steps_to_threshold_std": float(np.nanstd(steps_to_thr, ddof=1)) if reached.sum() > 1 else np.nan,
    }
