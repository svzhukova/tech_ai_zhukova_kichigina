# Issues для GitHub (создайте по одному, назначьте исполнителя)

1. **Каркас репозитория**: README, requirements.txt, .gitignore, структура папок. `feature/skeleton`
2. **Среда CatCoinEnv + тесты**: reset/step/награды, pytest. `feature/env`
3. **Обучение DQN на 5 seed'ах**: запуск, CSV с логами. `feature/dqn-training`
4. **Обучение PPO на 5 seed'ах**: запуск, CSV с логами. `feature/ppo-training`
5. **Метрики stability и sample efficiency**: проверить определения, выбрать порог. `feature/metrics`
6. **Графики и таблица результатов**: learning curves, per-seed curves, metrics.md. `feature/analysis`
7. **Эксперимент: усложнённая среда (8x8, 6 ловушек)**. `feature/exp-hard-env`
8. **Эксперимент: влияние learning rate**. `feature/exp-lr`
9. **Гифки до/после обучения**. `feature/gifs`
10. **Отчёт и выводы в README**. `feature/report`

## Пример commit messages
- `Add CatCoinEnv with random object placement`
- `Add training script with per-seed CSV logging`
- `Fix reward logging in PPO callback`
- `Add stability and sample efficiency metrics`

## Пример описания PR
```
Что сделано: добавлено обучение PPO на 5 seed'ах, логи в results/base/ppo
Как проверить: python -m src.train --algo ppo --timesteps 20000 --seeds 0
Closes #4
```
