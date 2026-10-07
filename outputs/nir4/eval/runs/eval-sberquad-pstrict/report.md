# Отчёт прогона `eval-sberquad-pstrict`

- Каталог: `outputs/nir4/eval/runs/eval-sberquad-pstrict`; создан 2026-10-07T12:11:18+00:00.
- Модель: `xlmr_base_squad2`, revision `a5fab9908c8d856e8c583fd41ba6d92444e46477`, `deepset/xlm-roberta-base-squad2`.
- Корпус: `sberquad_val_eval` (`data/sberquad_val_eval.jsonl`, SHA-256 `951a3dc956c5c2cf…`): 3139 вопросов, 2468 контекстов.
- Выборка: доля 1,0000, семя `nir4-sample`, предел —; вопросов в выборке — 3139.
- Код: коммит `53d0a17372b39f92f5b6e227e77216a6886bf2a3`, есть незакоммиченные изменения кода.

## Настройки

| Поле | Значение |
|---|---|
| `schema` | `nir4_settings` |
| `name` | `eval-sberquad-pstrict` |
| `model` | `xlmr_base_squad2` |
| `corpus` | `sberquad_val_eval` |
| `kind` | `chains` |
| `chain_mode` | `R1` |
| `profile` | `P-strict` |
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
| `output` | `outputs/nir4/eval/runs/eval-sberquad-pstrict` |

Отклонения от значений по умолчанию: `output`, `review`.
Хеш настроек: `c40a56c814795490815bf73311d06832e2eca59e95a418194bffd4a1b53949ec`.

## Этапы

| Этап | Состояние | Сделано / всего | Секунды |
|---|---|---|---|
| `generate` | завершён | 3139 / 3139 | 82,2 |
| `test` | завершён | 9935 / 9935 | 184,0 |
| `search` | завершён | 3139 / 3139 | 890,4 |
| `minimize` | завершён | 14 / 14 | 6,8 |
| `packet` | завершён | 16 / 16 | 6,1 |
| `read` | завершён | 0 / — | 1,6 |

## Одношаговые тесты

| Слой | Тесты | Исходник верен | Нарушения | Доля нарушений [95 %] | Доля согласованных [95 %] |
|---|---|---|---|---|---|
| ALLOW | 676 | 378 | 13 | 0,0344 [0,0148; 0,0580] | 0,9320 [0,9082; 0,9529] |
| DEFER | 666 | 415 | 25 | 0,0602 [0,0385; 0,0843] | 0,9069 [0,8822; 0,9302] |
| B | 5035 | 3129 | 289 | 0,0924 [0,0794; 0,1060] | 0,8594 [0,8451; 0,8735] |

Исходные вопросы: 3139, доля верных — 0,6005 [0,5827; 0,6182], EM — 0,4126 [0,3947; 0,4308], F1 — 0,7283 [0,7163; 0,7401].

## Цепочки (`R1` / `P-strict`, D = 4)

### Стратегия S1

Вопросов 3139, в поиске 685, цепочечных 260, с ограничением глубины 0; пропущено: no_moves — 1200, source_incorrect — 1254.

| Бюджет | Доля успеха [95 %] | На цепочечных вопросах | Нарушающих на 100 запросов | Бюджет исчерпан без нарушения | Исходы | Q_min |
|---|---|---|---|---|---|---|
| 16 | 0,0204 [0,0103; 0,0316] | 0,0192 [0,0040; 0,0373] | 1,1737 [0,4167; 2,1653] | 0,0569 [0,0395; 0,0753] | нарушение — 14; бюджет исчерпан — 39; пространство пройдено — 632; стратегия остановилась — 0 | 0 |

Запросов до первого нарушения: в среднем 1,7143; вопросов с нарушением — 14.

## Минимальные цепочки

- Различных: 16 (минимизаций 30); по длине: 1 — 16.
- Классы: single_step — 16.
- Взаимодействующих с полной проверкой подцепочек — 0, без неё — 0; неприменимых удалений — 0; сертифицированы заново — 16.

## Критические цепочки

Всего 16. Тексты — на странице «Результаты».

| № | Состояние | Вопрос | Длина | Класс | Полная проверка | Семейства | Найдена | Бюджет |
|---|---|---|---|---|---|---|---|---|
| 1 | `fa9b0b4a370e` | 144 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 2 | `3192b10b97bf` | 267 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 3 | `ee4408502be6` | 487 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 4 | `bda9b4a648da` | 600 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 5 | `889209714f77` | 744 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 6 | `1596882f9572` | 756 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 7 | `ccd56d9c9fc1` | 1159 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 8 | `dd011aded318` | 1258 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 9 | `af6849feaca0` | 1339 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 10 | `25b276e715ae` | 1509 | 1 | single_step | — | time_group_move | S1 | 16 |
| 11 | `a96d89e3130c` | 1509 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 12 | `c25b1adad4e9` | 1509 | 1 | single_step | — | time_group_move | S1 | 16 |
| 13 | `2defe8b5a9ce` | 1768 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 14 | `9146380c2fcf` | 1926 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 15 | `095247085d53` | 2417 | 1 | single_step | — | time_group_move | S1 | 16 |
| 16 | `fceeecbd029d` | 2440 | 1 | single_step | — | argument_group_move | S1 | 16 |

## Пакет разбора

Элементов 16, в пакете 16, предел на группу 100; меток записано 0, не хватает 16; ключ не открыт (`outputs/nir4/eval/runs/eval-sberquad-pstrict/packet/labels.jsonl`).

| Группа | Элементов | В пакете | Вероятность включения |
|---|---|---|---|
| `sberquad_val_eval|1|no_defer` | 16 | 16 | 1,0000 |

## Разбор

Метки не записаны: есть 0, не хватает 16.

Журнал раскрытий текстов на странице «Результаты»: раскрытий 0, элементов пакета среди раскрытых — 0; раскрыты до записи своей метки — 0.

## Время и устройство

Начало 2026-10-07T11:49:16+00:00, конец 2026-10-07T12:11:18+00:00, всего 1171,0 с.

- `test`: cuda, NVIDIA GeForce RTX 4070; перед этапом занято 8790 из 12282 МиБ, загрузка 53 %.
- `search`: cuda, NVIDIA GeForce RTX 4070; перед этапом занято 8791 из 12282 МиБ, загрузка 48 %.
- `minimize`: cuda, NVIDIA GeForce RTX 4070.

## Оговорки

- ALLOW означает прохождение правил генератора и сертификата переноса разметки, а не гарантию смысла.
- Смысловые метки ассистента — independent: false; независимой проверки нет, если она не указана в разборе.
- Вердиктов по вопросам НИР-2 и НИР-3 отчёт не выносит: они принадлежат протоколам НИР.
- Тексты корпусов в отчёт не входят: только идентификаторы и счётчики.
