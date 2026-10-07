# Отчёт прогона `eval-xquad-pbase`

- Каталог: `outputs/nir4/eval/runs/eval-xquad-pbase`; создан 2026-10-07T14:20:07+00:00.
- Модель: `xlmr_base_squad2`, revision `a5fab9908c8d856e8c583fd41ba6d92444e46477`, `deepset/xlm-roberta-base-squad2`.
- Корпус: `xquad_ru` (`data/xquad_ru.jsonl`, SHA-256 `b9e6b4f8de134dee…`): 1190 вопросов, 240 контекстов.
- Выборка: доля 1,0000, семя `nir4-sample`, предел —; вопросов в выборке — 1190.
- Код: коммит `bbc37bfd87473c22eb8be687c74f531c408ccb3f`, есть незакоммиченные изменения кода.

## Настройки

| Поле | Значение |
|---|---|
| `schema` | `nir4_settings` |
| `name` | `eval-xquad-pbase` |
| `model` | `xlmr_base_squad2` |
| `corpus` | `xquad_ru` |
| `kind` | `chains` |
| `chain_mode` | `R1` |
| `profile` | `P-base` |
| `strategies` | `["S1"]` |
| `budgets` | `[16]` |
| `depth` | `4` |
| `depth_cap` | `1000` |
| `seed` | `0` |
| `strategy_params` | `{"S1": {"tries": 32}, "S4": {"beam": 4}}` |
| `k_int` | `4` |
| `generator` | `{"attachment_guards": "none", "candidates": "all", "casing": "strict", "families": ["time_group_move", "argument_group_move", "source_group_move", "place_group_move", "adverbial_clause_swap"], "guards": [], "locality": "none", "parser_check": "none", "positions": "clause"}` |
| `reader` | `nir3` |
| `sample` | `{"fraction": 1.0, "limit": null, "seed": "nir4-sample"}` |
| `device` | `cuda` |
| `prediction_cache` | `outputs/nir4/cache/nir3` |
| `review` | `{"cap_per_group": 100, "new_labels_limit": 75, "order_seed": "nir4-review"}` |
| `bootstrap` | `{"resamples": 10000, "seed": 20260924}` |
| `min_free_disk_gb` | `20` |
| `output` | `outputs/nir4/eval/runs/eval-xquad-pbase` |

Отклонения от значений по умолчанию: `output`, `profile`, `review`.
Хеш настроек: `3039410175d2f9224796af68dc4c71c13addf0ea752f4b5c4db436987e5f7374`.

## Этапы

| Этап | Состояние | Сделано / всего | Секунды |
|---|---|---|---|
| `generate` | завершён | 1190 / 1190 | 36,8 |
| `test` | завершён | 5278 / 5278 | 13,2 |
| `search` | завершён | 1190 / 1190 | 212,8 |
| `minimize` | завершён | 15 / 15 | 4,7 |
| `packet` | завершён | 22 / 22 | 4,5 |
| `read` | завершён | 0 / — | 0,7 |

## Одношаговые тесты

| Слой | Тесты | Исходник верен | Нарушения | Доля нарушений [95 %] | Доля согласованных [95 %] |
|---|---|---|---|---|---|
| ALLOW | 424 | 229 | 11 | 0,0480 [0,0166; 0,0830] | 0,9269 [0,8919; 0,9569] |
| DEFER | 459 | 252 | 5 | 0,0198 [0,0042; 0,0395] | 0,9150 [0,8829; 0,9433] |
| B | 3196 | 1764 | 189 | 0,1071 [0,0906; 0,1254] | 0,8498 [0,8308; 0,8673] |

Исходные вопросы: 1190, доля верных — 0,5496 [0,5175; 0,5820], EM — 0,4992 [0,4669; 0,5309], F1 — 0,6442 [0,6161; 0,6722].

## Цепочки (`R1` / `P-base`, D = 4)

### Стратегия S1

Вопросов 1190, в поиске 403, цепочечных 204, с ограничением глубины 0; пропущено: no_moves — 251, source_incorrect — 536.

| Бюджет | Доля успеха [95 %] | На цепочечных вопросах | Нарушающих на 100 запросов | Бюджет исчерпан без нарушения | Исходы | Q_min |
|---|---|---|---|---|---|---|
| 16 | 0,0372 [0,0204; 0,0565] | 0,0392 [0,0160; 0,0657] | 2,6767 [1,1938; 4,3637] | 0,0521 [0,0218; 0,0893] | нарушение — 15; бюджет исчерпан — 21; пространство пройдено — 367; стратегия остановилась — 0 | 1 |

Запросов до первого нарушения: в среднем 2,0000; вопросов с нарушением — 15.

## Минимальные цепочки

- Различных: 22 (минимизаций 50); по длине: 1 — 18, 2 — 4.
- Классы: interaction — 4, single_step — 18.
- Взаимодействующих с полной проверкой подцепочек — 4, без неё — 0; неприменимых удалений — 0; сертифицированы заново — 22.

## Критические цепочки

Всего 22. Тексты — на странице «Результаты».

| № | Состояние | Вопрос | Длина | Класс | Полная проверка | Семейства | Найдена | Бюджет |
|---|---|---|---|---|---|---|---|---|
| 1 | `344b60c0fc22` | 73 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 2 | `edd11f277dbc` | 73 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 3 | `364ed94dd957` | 98 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 4 | `c0cc6661b959` | 141 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 5 | `278087c9d2fd` | 167 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 6 | `68ff9c4e6bb3` | 275 | 1 | single_step | — | time_group_move | S1 | 16 |
| 7 | `c8572975aaec` | 525 | 1 | single_step | — | time_group_move | S1 | 16 |
| 8 | `0fadbc00e532` | 555 | 1 | single_step | — | time_group_move | S1 | 16 |
| 9 | `4c604f9a7d02` | 555 | 1 | single_step | — | time_group_move | S1 | 16 |
| 10 | `81c3125d7b2a` | 555 | 1 | single_step | — | place_group_move | S1 | 16 |
| 11 | `d4e8ab146c96` | 691 | 1 | single_step | — | place_group_move | S1 | 16 |
| 12 | `96a2032a551d` | 742 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 13 | `9c8a70b86e07` | 798 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 14 | `9153e35bcb36` | 838 | 1 | single_step | — | time_group_move | S1 | 16 |
| 15 | `378d44077802` | 1101 | 1 | single_step | — | place_group_move | S1 | 16 |
| 16 | `a2e002cc2126` | 1101 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 17 | `4295ae5701bc` | 1112 | 1 | single_step | — | place_group_move | S1 | 16 |
| 18 | `dfa73b54d5e4` | 1112 | 1 | single_step | — | place_group_move | S1 | 16 |
| 19 | `892675aecba0` | 838 | 2 | interaction | да | time_group_move, time_group_move | S1 | 16 |
| 20 | `12e276fb15c5` | 929 | 2 | interaction | да | time_group_move, argument_group_move | S1 | 16 |
| 21 | `d6e3122ccb6e` | 1161 | 2 | interaction | да | argument_group_move, argument_group_move | S1 | 16 |
| 22 | `f9fe61446912` | 1161 | 2 | interaction | да | argument_group_move, time_group_move | S1 | 16 |

## Пакет разбора

Элементов 22, в пакете 22, предел на группу 100; меток записано 22, не хватает 0; ключ открыт (`outputs/nir4/eval/runs/eval-xquad-pbase/packet/labels.jsonl`).

| Группа | Элементов | В пакете | Вероятность включения |
|---|---|---|---|
| `xquad_ru|1|no_defer` | 18 | 18 | 1,0000 |
| `xquad_ru|2|no_defer` | 4 | 4 | 1,0000 |

## Разбор

Меток 22; оценщики: assistant — 22; independent: нет.

| Группа | Наблюдений | Ложные тревоги, нижняя граница | Верхняя граница |
|---|---|---|---|
| все | 22 | 0,2273 [0,0000; 0,4783] | 0,2273 [0,0000; 0,4783] |
| длина 1 | 18 | 0,1667 [0,0000; 0,4167] (мало данных) | 0,1667 [0,0000; 0,4167] (мало данных) |
| длина ≥ 2 | 4 | 0,5000 [0,0000; 1,0000] (мало данных) | 0,5000 [0,0000; 1,0000] (мало данных) |

Журнал раскрытий текстов на странице «Результаты»: раскрытий 0, элементов пакета среди раскрытых — 0; раскрыты до записи своей метки — 0.

## Время и устройство

Начало 2026-10-07T12:29:30+00:00, конец 2026-10-07T14:20:07+00:00, всего 272,8 с.

- `test`: cuda, NVIDIA GeForce RTX 4070.
- `search`: cuda, NVIDIA GeForce RTX 4070; перед этапом занято 8751 из 12282 МиБ, загрузка 57 %.
- `minimize`: cuda, NVIDIA GeForce RTX 4070.

## Оговорки

- ALLOW означает прохождение правил генератора и сертификата переноса разметки, а не гарантию смысла.
- Смысловые метки ассистента — independent: false; независимой проверки нет, если она не указана в разборе.
- Вердиктов по вопросам НИР-2 и НИР-3 отчёт не выносит: они принадлежат протоколам НИР.
- Тексты корпусов в отчёт не входят: только идентификаторы и счётчики.
