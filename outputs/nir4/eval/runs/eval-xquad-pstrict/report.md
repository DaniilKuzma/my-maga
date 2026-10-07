# Отчёт прогона `eval-xquad-pstrict`

- Каталог: `outputs/nir4/eval/runs/eval-xquad-pstrict`; создан 2026-10-07T12:28:30+00:00.
- Модель: `xlmr_base_squad2`, revision `a5fab9908c8d856e8c583fd41ba6d92444e46477`, `deepset/xlm-roberta-base-squad2`.
- Корпус: `xquad_ru` (`data/xquad_ru.jsonl`, SHA-256 `b9e6b4f8de134dee…`): 1190 вопросов, 240 контекстов.
- Выборка: доля 1,0000, семя `nir4-sample`, предел —; вопросов в выборке — 1190.
- Код: коммит `53d0a17372b39f92f5b6e227e77216a6886bf2a3`, есть незакоммиченные изменения кода.

## Настройки

| Поле | Значение |
|---|---|
| `schema` | `nir4_settings` |
| `name` | `eval-xquad-pstrict` |
| `model` | `xlmr_base_squad2` |
| `corpus` | `xquad_ru` |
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
| `output` | `outputs/nir4/eval/runs/eval-xquad-pstrict` |

Отклонения от значений по умолчанию: `output`, `review`.
Хеш настроек: `4a8ea88fed86cea77332518905622768d1ad366bcb45e5e5f460bd6d4b8d75e1`.

## Этапы

| Этап | Состояние | Сделано / всего | Секунды |
|---|---|---|---|
| `generate` | завершён | 1190 / 1190 | 63,3 |
| `test` | завершён | 5278 / 5278 | 88,4 |
| `search` | завершён | 1190 / 1190 | 299,7 |
| `minimize` | завершён | 13 / 13 | 9,7 |
| `packet` | завершён | 17 / 17 | 6,6 |
| `read` | завершён | 0 / — | 0,4 |

## Одношаговые тесты

| Слой | Тесты | Исходник верен | Нарушения | Доля нарушений [95 %] | Доля согласованных [95 %] |
|---|---|---|---|---|---|
| ALLOW | 424 | 229 | 11 | 0,0480 [0,0166; 0,0830] | 0,9269 [0,8919; 0,9569] |
| DEFER | 459 | 252 | 5 | 0,0198 [0,0042; 0,0395] | 0,9150 [0,8829; 0,9433] |
| B | 3196 | 1764 | 189 | 0,1071 [0,0906; 0,1254] | 0,8498 [0,8308; 0,8673] |

Исходные вопросы: 1190, доля верных — 0,5496 [0,5175; 0,5820], EM — 0,4992 [0,4669; 0,5309], F1 — 0,6442 [0,6161; 0,6722].

## Цепочки (`R1` / `P-strict`, D = 4)

### Стратегия S1

Вопросов 1190, в поиске 384, цепочечных 178, с ограничением глубины 0; пропущено: no_moves — 270, source_incorrect — 536.

| Бюджет | Доля успеха [95 %] | На цепочечных вопросах | Нарушающих на 100 запросов | Бюджет исчерпан без нарушения | Исходы | Q_min |
|---|---|---|---|---|---|---|
| 16 | 0,0339 [0,0177; 0,0532] | 0,0337 [0,0112; 0,0595] | 2,1478 [0,9180; 3,5294] | 0,0521 [0,0200; 0,0921] | нарушение — 13; бюджет исчерпан — 20; пространство пройдено — 351; стратегия остановилась — 0 | 0 |

Запросов до первого нарушения: в среднем 1,5385; вопросов с нарушением — 13.

## Минимальные цепочки

- Различных: 17 (минимизаций 34); по длине: 1 — 15, 2 — 2.
- Классы: interaction — 2, single_step — 15.
- Взаимодействующих с полной проверкой подцепочек — 2, без неё — 0; неприменимых удалений — 0; сертифицированы заново — 17.

## Критические цепочки

Всего 17. Тексты — на странице «Результаты».

| № | Состояние | Вопрос | Длина | Класс | Полная проверка | Семейства | Найдена | Бюджет |
|---|---|---|---|---|---|---|---|---|
| 1 | `344b60c0fc22` | 73 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 2 | `edd11f277dbc` | 73 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 3 | `364ed94dd957` | 98 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 4 | `c0cc6661b959` | 141 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 5 | `278087c9d2fd` | 167 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 6 | `68ff9c4e6bb3` | 275 | 1 | single_step | — | time_group_move | S1 | 16 |
| 7 | `c8572975aaec` | 525 | 1 | single_step | — | time_group_move | S1 | 16 |
| 8 | `81c3125d7b2a` | 555 | 1 | single_step | — | place_group_move | S1 | 16 |
| 9 | `d4e8ab146c96` | 691 | 1 | single_step | — | place_group_move | S1 | 16 |
| 10 | `9c8a70b86e07` | 798 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 11 | `9153e35bcb36` | 838 | 1 | single_step | — | time_group_move | S1 | 16 |
| 12 | `378d44077802` | 1101 | 1 | single_step | — | place_group_move | S1 | 16 |
| 13 | `a2e002cc2126` | 1101 | 1 | single_step | — | argument_group_move | S1 | 16 |
| 14 | `4295ae5701bc` | 1112 | 1 | single_step | — | place_group_move | S1 | 16 |
| 15 | `dfa73b54d5e4` | 1112 | 1 | single_step | — | place_group_move | S1 | 16 |
| 16 | `892675aecba0` | 838 | 2 | interaction | да | time_group_move, time_group_move | S1 | 16 |
| 17 | `12e276fb15c5` | 929 | 2 | interaction | да | time_group_move, argument_group_move | S1 | 16 |

## Пакет разбора

Элементов 17, в пакете 17, предел на группу 100; меток записано 0, не хватает 17; ключ не открыт (`outputs/nir4/eval/runs/eval-xquad-pstrict/packet/labels.jsonl`).

| Группа | Элементов | В пакете | Вероятность включения |
|---|---|---|---|
| `xquad_ru|1|no_defer` | 15 | 15 | 1,0000 |
| `xquad_ru|2|no_defer` | 2 | 2 | 1,0000 |

## Разбор

Метки не записаны: есть 0, не хватает 17.

Журнал раскрытий текстов на странице «Результаты»: раскрытий 0, элементов пакета среди раскрытых — 0; раскрыты до записи своей метки — 0.

## Время и устройство

Начало 2026-10-07T12:19:38+00:00, конец 2026-10-07T12:28:30+00:00, всего 468,1 с.

- `test`: cuda, NVIDIA GeForce RTX 4070; перед этапом занято 8776 из 12282 МиБ, загрузка 45 %.
- `search`: cuda, NVIDIA GeForce RTX 4070; перед этапом занято 8771 из 12282 МиБ, загрузка 38 %.
- `minimize`: cuda, NVIDIA GeForce RTX 4070.

## Оговорки

- ALLOW означает прохождение правил генератора и сертификата переноса разметки, а не гарантию смысла.
- Смысловые метки ассистента — independent: false; независимой проверки нет, если она не указана в разборе.
- Вердиктов по вопросам НИР-2 и НИР-3 отчёт не выносит: они принадлежат протоколам НИР.
- Тексты корпусов в отчёт не входят: только идентификаторы и счётчики.
