# Котик собирает монетки: DQN vs PPO

Учебный проект по курсу «Технологии искусственного интеллекта» (тема 6: Reinforcement Learning).
Мы написали собственную игровую среду на Gymnasium и сравнили **DQN** и **PPO** по двум метрикам:
**stability** (устойчивость обучения) и **sample efficiency** (сколько шагов среды нужно для достижения порога награды).

## Игра
Котик на поле 6×6 собирает монетки и обходит ловушки. Расположение объектов случайно в каждом эпизоде,
поэтому агент учит правило, а не запоминает карту.

| Событие | Награда |
|---|---|
| монетка | +1 |
| собраны все монетки | +5 (эпизод завершён) |
| ловушка | −1 (эпизод завершён) |
| каждый шаг | −0.01 |

Действия: вверх, вниз, влево, вправо. Лимит эпизода: 50 шагов.
Наблюдение: 17 чисел: что в 4 соседних клетках (стена, ловушка, монетка), направление к ближайшей монетке и ближайшей ловушке, доля оставшихся монеток.
(Простое «сеточное» наблюдение 3×6×6 тоже есть, `obs_mode="grid"`, но на нём DQN и PPO за 100 000 шагов почти не обучались.)

## Установка
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q            # проверка среды
```

## Воспроизведение экспериментов
```bash
# 1. Обучение (5 seed'ов каждый алгоритм, ~несколько минут на CPU)
python -m src.train --algo dqn --seeds 0 1 2 3 4 --timesteps 100000
python -m src.train --algo ppo --seeds 0 1 2 3 4 --timesteps 100000

# 2. Графики и метрики -> results/base/
python -m src.analyze --results results/base --threshold 8

# 3. Гифки: до и после обучения
python -m src.make_gif --random --out docs/random.gif
python -m src.make_gif --model models/base_ppo_seed0.zip --algo ppo --out docs/ppo.gif
python -m src.make_gif --model models/base_dqn_seed0.zip --algo dqn --out docs/dqn.gif
```

### Дополнительные эксперименты
```bash
# усложнённая среда: поле 8x8 и 6 ловушек
python -m src.train --algo dqn --size 8 --n-traps 6 --out results/hard
python -m src.train --algo ppo --size 8 --n-traps 6 --out results/hard
python -m src.analyze --results results/hard --size 8 --n-traps 6 --threshold 8

# влияние learning rate
python -m src.train --algo dqn --lr 1e-4 --out results/dqn_lr1e-4
python -m src.train --algo dqn --lr 1e-2 --out results/dqn_lr1e-2
```

## Метрики
- **Финальная награда**: средняя сглаженная награда в последних 20% обучения.
- **Stability (между seed'ами)**: std финальной награды между seed'ами. Меньше значит стабильнее.
- **Stability (внутри обучения)**: std сглаженной награды в конце обучения. Меньше значит меньше колебаний.
- **Sample efficiency**: первый шаг среды, на котором сглаженная награда (окно 50 эпизодов) достигает порога (по умолчанию 8). Меньше значит лучше. Seed'ы, не достигшие порога, считаются отдельно.

Максимум награды при 5 монетках около 9.7, поэтому порог 8 означает «почти идеальную игру». Случайная политика даёт около 0.

## Результаты
> Заполнить после запуска: вставить `results/base/learning_curves.png`, таблицу из `results/base/metrics.md`, гифки.

## Структура
```
src/cat_env.py   среда CatCoinEnv
src/train.py     обучение DQN/PPO по нескольким seed'ам
src/metrics.py   метрики stability и sample efficiency
src/analyze.py   графики и таблица метрик
src/make_gif.py  гифки с игрой котика
tests/           тесты среды
docs/            гифки, ISSUES.md, REPORT_TEMPLATE.md
```

## Команда и распределение работы
| Участник | Что делал |
|---|---|
| Жукова| DQN: обучение, эксперименты |
| Кичигина | PPO: обучение, эксперименты |
| обе | среда, метрики, README, выводы |

## Работа с git
Ветки по задачам (`feature/...`), PR с ревью другого участника, `Closes #N` в описании PR, осмысленные commit messages.
