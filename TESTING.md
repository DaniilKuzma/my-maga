# Система тестирования QA-моделей (НИР-2)

Программа проверяет, как готовые extractive-QA-модели отвечают на структурные перестановки русских текстов. Тесты строит генератор НИР-1 (`GENERATOR.md`). Модели прогоняются на GPU с кэшем и продолжением, нарушения считаются по заранее заданным определениям. Определения, данные, модели и решения описаны в `research/NIR2.md`, метод генератора — в `research/method.md`. Этот файл — инструкция: установка, команды, форматы, продолжение.

## Установка

Windows, Python 3.12.1, GPU NVIDIA с драйвером для CUDA 13.0 и новее (проверено на RTX 4070 12 ГБ, драйвер 610.62).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -X utf8 -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -X utf8 -m pip install -c requirements-lock.txt -r requirements-qa.txt
.venv\Scripts\python.exe -X utf8 -m pip install -r requirements-web.txt -c requirements-lock.txt -c requirements-qa.txt
.venv\Scripts\python.exe scripts/nir2_models.py cuda        # "available": true
.venv\Scripts\python.exe scripts/nir2_models.py download    # веса моделей в .cache/nir2_models, хеши сверяются с outputs/nir2/models/*/model.json
```

Linux и macOS (второе ревью, Задача 18) — те же команды с `.venv/bin/python` (окружение — `python3 -m venv .venv`); колесо `torch==2.14.0+cu130` есть для Linux, для macOS нет.

```bash
.venv/bin/python -X utf8 -m pip install -r requirements-lock.txt
.venv/bin/python -X utf8 -m pip install -c requirements-lock.txt -r requirements-qa.txt
.venv/bin/python -X utf8 -m pip install -r requirements-web.txt -c requirements-lock.txt -c requirements-qa.txt
```

**Ограничение: Python 3.12.1.** Замороженная проверка окружения главного эксперимента (`scripts/main_experiment.py`, ядро НИР-1) записала версию Python 3.12.1, и `scripts/nir4_protocol.py verify` её сравнивает. Поэтому пять `verify` и восемь проверок `scripts/nir4.py checks` дают `intact` только на Python 3.12.1. На другой версии 3.12 комплекс работает, а эти проверки сообщают расхождение окружения. Требование не меняется: ядро НИР-1 заморожено (`PLAN_SECOND_REVIEW.md` §3; второе ревью, находка 12).

**CI (GitHub Actions).** `.github/workflows/tests.yml` (второе ревью, Задача 21): по push в `main` и вручную (`workflow_dispatch`), ubuntu-latest, Python 3.12, не дольше 30 минут, незавершённый прогон отменяется новым. Ставятся `requirements-lock.txt`, torch 2.14.0 в сборке для CPU с индекса PyTorch, `requirements-qa.txt` без строки torch и `requirements-web.txt`; команда — `python -m unittest discover -s tests -v`, как для всего набора ниже: с `-v` журнал называет причину каждого пропуска. Тесты, которым нужен внешний файл (`.cache/`, игнорируемые git результаты), пропускаются через `tests/needs.py`; падений быть не должно. **Пять `verify` и восемь проверок `scripts/nir4.py checks` в CI не запускаются:** им нужны `.cache/` (веса моделей, кэши разборов, выгрузки корпусов) и Python 3.12.1 замороженной проверки окружения — их запускают локально. Результат первого прогона — `research/NIR4.md` §32.21.

`-X utf8` обязателен: в файлах зависимостей комментарии по-русски в UTF-8, а pip 23.2.1 без режима UTF-8 читает их в кодировке локали Windows (cp1251) и останавливается с `UnicodeDecodeError` (найдено проверкой чистой установки, `scripts/nir4_install_check.py`, Задача 20 семестра 4). Проверка установки — новое окружение Python при сохранённых кэшах: `python scripts/nir4_install_check.py check` (веса моделей, выгрузка SberQuAD, кэш разборов и модель UDPipe остаются в `.cache/`, итог записывает, какие были, — поле `caches`; результат — `outputs/nir4/clean_install.json`; проверка Задачи 25 — `--result outputs/nir4/handover/clean_install.json`, потому что файл Задачи 20 заморожен протоколом семестра 4).

`requirements-qa.txt` ставит `torch==2.14.0+cu130` с индекса PyTorch, а также `transformers`, `sentencepiece` и `protobuf` с закреплёнными версиями. Модели генератора (Natasha) ставятся из `requirements-lock.txt`.

## Данные

```powershell
.venv\Scripts\python.exe scripts/nir2_data.py build     # один раз: data/sberquad_val*.jsonl, outputs/nir2/data/manifest.json
.venv\Scripts\python.exe scripts/nir2_data.py verify    # intact
```

Корпуса: `sberquad_val_eval` (`data/sberquad_val_eval.jsonl`), `xquad_ru` (`data/xquad_ru.jsonl`); `sberquad_val_dev` — для разработки. Проверочные корпуса `smoke_train_1_100`, `nir1_m2_sberquad`, `nir1_m2_xquad` в выводы не входят. Тексты eval-части не просматриваются до разбора нарушений (Задача 15).

## Конвейер

Команды для одного корпуса. `<C>` — имя корпуса, `<IN>` — его входной файл, `<M>` — модель из `nir2/models.py::MODELS`.

```powershell
# 1. Генератор: набор S2 (конфигурация НИР-2) и S3 (+ детекторы привязки)
$F = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
.venv\Scripts\python.exe scripts/generate_qa.py <IN> --output outputs/nir2/gen/<C>/S2/run.jsonl --candidates all --positions clause --families $F --parse-cache .cache/parses
.venv\Scripts\python.exe scripts/generate_ext.py <IN> --output outputs/nir2/gen/<C>/S3/run.jsonl --candidates all --positions clause --families $F --parse-cache .cache/parses --attachment-guards tree

# 2. Наборы тестов (слои ALLOW, DEFER, B)
.venv\Scripts\python.exe scripts/nir2_suite.py --run outputs/nir2/gen/<C>/S2/run.jsonl --corpus <C> --output outputs/nir2/suites/<C>/S2

# 3. Модели: на исходниках и на наборах (GPU по умолчанию)
.venv\Scripts\python.exe scripts/nir2_run.py --model <M> --corpus <C> --kind sources --input <IN> --output outputs/nir2/runs/<C>/<M>/sources
.venv\Scripts\python.exe scripts/nir2_run.py --model <M> --corpus <C> --kind suite --input outputs/nir2/suites/<C>/S2/suite.jsonl --output outputs/nir2/runs/<C>/<M>/S2

# 4. Сводка: доли, интервалы, разности, трудные тесты
.venv\Scripts\python.exe scripts/nir2_summary.py --run outputs/nir2/runs/<C>/<M>/S2 --run ... --output outputs/nir2/summary.json

# 5. Разбор нарушений: пакет, оценки, подсчёт
.venv\Scripts\python.exe scripts/nir2_review.py packet --run ... --output outputs/nir2/review/<имя> --cap 150
#    заполнить reviews.json по reviews.template.json, читая только packet.jsonl
.venv\Scripts\python.exe scripts/nir2_review.py ingest --review outputs/nir2/review/<имя>
```

Главный эксперимент на eval-корпусах выполняется по протоколу `research/nir2_protocol.md`. Перед каждым шагом скрипт сверяет заморозку (`scripts/nir2_protocol.py verify`):

```powershell
.venv\Scripts\python.exe scripts/nir2_eval.py suites   # Задача 11: генератор S2/S3 и наборы на обоих корпусах -> outputs/nir2/eval/
.venv\Scripts\python.exe scripts/nir2_eval.py sources  # Задача 12: допущенные модели на исходных вопросах (GPU) -> outputs/nir2/eval/sources.json
.venv\Scripts\python.exe scripts/nir2_eval.py runs     # Задача 13: допущенные модели на наборах S2 и S3 (GPU) -> outputs/nir2/eval/runs/, runs.json
.venv\Scripts\python.exe scripts/nir2_eval.py analysis # Задача 14: сводка, чтение В1, В2, В4, В6 (nir2/reading.py) -> outputs/nir2/eval/summary.json, reading.json, outputs/nir2/hard_tests.json
.venv\Scripts\python.exe scripts/nir2_eval.py packet   # Задача 15: пакет разбора (предел по правилу протокола §7) -> outputs/nir2/eval/review/
#   заполнить outputs/nir2/eval/review/reviews.json по reviews.template.json, читая только packet.jsonl
.venv\Scripts\python.exe scripts/nir2_eval.py review   # Задача 15: подсчёт и чтение В3, В5 -> outputs/nir2/eval/review/summary.json, false_alarms.json
.venv\Scripts\python.exe scripts/nir2_eval.py conclusions  # Задача 16: вердикты В1–В6 по правилам протокола -> outputs/nir2/eval/conclusions.json
```

Дополнение (блок 6 PLAN_NIR2.md): протокол `research/nir2_extension_protocol.md`, заморозка `research/nir2_extension_manifest.json`.

```powershell
.venv\Scripts\python.exe scripts/nir2_extension.py data          # один раз: корпус E, E_A/E_B, данные контрольной модели -> outputs/nir2/extension/data_manifest.json
.venv\Scripts\python.exe scripts/nir2_extension.py verify-data   # хеши, правило разбиения, нулевые пересечения: intact
.venv\Scripts\python.exe scripts/nir2_protocol.py verify --extension [--weights]   # заморозка дополнения: intact
.venv\Scripts\python.exe scripts/nir2_protocol.py revise --path <файл> --task "Задача N" --reason "..."   # ревизия кода в оба манифеста
.venv\Scripts\python.exe scripts/nir2_train.py features     # Задача 21: выравнивание ответов и окна обучения (счётчики, без GPU)
.venv\Scripts\python.exe scripts/nir2_train.py train        # один раз (GPU, ≈35 мин): mdeberta_ctrl -> .cache/qa_model/ctrl/, outputs/nir2/models/mdeberta_ctrl/model.json, outputs/nir2/extension/training/
.venv\Scripts\python.exe scripts/nir2_train.py sanity       # порог F1 ≥ 0,70 на data/ctrl_sanity.jsonl (GPU)
.venv\Scripts\python.exe scripts/nir2_train.py membership   # проверка §9.1 как отрицательный контроль (GPU) -> outputs/nir2/extension/membership_mdeberta_ctrl.json
.venv\Scripts\python.exe scripts/nir2_train.py register     # запись trained_model в addenda манифеста дополнения
.venv\Scripts\python.exe scripts/nir2_train.py coverage     # покрытие контекстов окнами адаптера (счётчики) -> outputs/nir2/extension/window_coverage.json
#   запасной вариант протокола §4 — те же команды с --fallback (xlm-roberta-base)
.venv\Scripts\python.exe scripts/nir2_extension.py suites   # Задача 22: генератор S2 на E, проверщик, набор, подмножество E_A -> outputs/nir2/extension/suites/
.venv\Scripts\python.exe scripts/nir2_extension.py runs     # Задача 22 (GPU): четыре модели на E, контрольная на eval / E_A / XQuAD, rubert_sberquad описательно -> outputs/nir2/extension/runs/, runs.json
.venv\Scripts\python.exe scripts/nir2_extension.py analysis # Задача 23: В1, В4, В6 на E (правило малого числа событий), В2′, описательные числа -> outputs/nir2/extension/reading.json, outputs/nir2/hard_tests_extension.json
.venv\Scripts\python.exe scripts/nir2_extension.py packet   # Задача 23: пакет разбора (предел протокола §9, прежние метки) -> outputs/nir2/extension/review/
#   заполнить outputs/nir2/extension/review/reviews.json по reviews.template.json, читая только packet.jsonl
.venv\Scripts\python.exe scripts/nir2_extension.py review   # Задача 23: доли ложных тревог, В3 и В5 на E -> review/summary.json, outputs/nir2/extension/false_alarms.json
.venv\Scripts\python.exe scripts/nir2_extension.py conclusions  # Задача 23: вердикты дополнения -> outputs/nir2/extension/conclusions.json
.venv\Scripts\python.exe scripts/nir2_extension.py handoff  # Задача 24: исправные трудные тесты главного эксперимента и E -> outputs/nir2/hard_tests_sound.json; покрытие окнами на E -> outputs/nir2/extension/window_coverage_E.json
```

Перед обучением и прогонами на GPU — `nvidia-smi`: если чужие процессы занимают заметную часть памяти видеокарты или загрузка высокая, запуск откладывается.

Пригодность метода для NER (задачи 17–18, вне главного эксперимента). Корпус FactRuEval-2016 (MIT) клонируется в `.cache/ner/factRuEval-2016` на коммите `dfe96237fce79fde13b2021d1938587e4ea3042e`:

```powershell
git clone https://github.com/dialogue-evaluation/factRuEval-2016 .cache/ner/factRuEval-2016
git -C .cache/ner/factRuEval-2016 checkout dfe96237fce79fde13b2021d1938587e4ea3042e
.venv\Scripts\python.exe scripts/nir2_ner.py input   # 300 предложений с ≥ 2 сущностями -> outputs/nir2/ner/input.jsonl, manifest.json
.venv\Scripts\python.exe scripts/nir2_ner.py run     # генератор S2, проверщик, инвариант «множество сущностей» -> outputs/nir2/ner/transfer.json
.venv\Scripts\python.exe scripts/nir2_ner.py pilot   # Natasha NER на исходниках и тестах ALLOW -> outputs/nir2/ner/pilot/ (пакет до 50 расхождений)
#   заполнить outputs/nir2/ner/pilot/review/reviews.json, читая packet.jsonl
.venv\Scripts\python.exe scripts/nir2_ner.py pilot-review   # подсчёт меток -> outputs/nir2/ner/pilot/review/summary.json
```

Прогоны и сводки регистрируются в `addenda` манифеста НИР-2 один раз. При повторном запуске готовые шаги не повторяются, а остановленный прогон продолжается.

- Генератор пишет `run.jsonl` (все кандидаты), `run.allowed.jsonl` (экспорт ALLOW с сертификатом), `run.manifest.json`, `run.summary.json`. Его продолжение, бюджеты и контрольные точки описаны в `GENERATOR.md`.
- Сборщик набора проверяет весь экспорт независимым проверщиком `scripts/check_qa_export.py`, соединяет экспорт с журналом строго 1:1, проверяет сертификат каждого вывода и сливает выводы одного теста. Любой сбой соединения или сертификата у ALLOW останавливает сборку. Набор пишется один раз в новый каталог.
- Модель запускается только на корпусах, к которым допущена (`sberquad_metrics`, `xquad_metrics` в `outputs/nir2/models/<M>/model.json`). CUDA обязательна; CPU — только по явному `--device cpu`.
- Сводка берёт только завершённые прогоны на наборах и отбрасывает контексты из `excluded_contexts` модели.

## Форматы

| Файл | Схема | Описание |
|---|---|---|
| `suite.jsonl` | `nir2_test` | Тест: исходный пример, новый контекст, перенесённые ответы, статус, коды причин, слои, основной вывод, сертификат, все выводы (`research/NIR2.md` §5) |
| `suite.json` | `nir2_suite` | Конфигурация генератора (S2/S3), хеши журнала, экспорта и кода, счётчики по слоям, семействам, позициям и кодам, ошибки сборки |
| `predictions.jsonl` | `nir2_prediction` | Ответы модели на исходнике и тесте, EM/F1, `source_correct`, `test_correct`, `violation`, `consistent`, `degradation`, `divergence` (`NIR2.md` §6–7) |
| `run.json` | `nir2_run` | Отпечаток прогона (модель, revision, хеши файлов, настройки, вход, код), статус, устройство, время, пик RAM/VRAM, вызовы модели |
| `summary.json` | `nir2_summary` | Корпус → набор → слой → модель: доли с бутстреп-интервалами, «мало данных», по семействам и позициям, парные разности, трудные тесты (`NIR2.md` §14) |
| `packet.jsonl`, `key.json`, `summary.json` в каталоге разбора | `nir2_review_key`, `nir2_review_summary` | Пакет со скрытыми моделью, слоем и корпусом; скрытая часть; доли ложных тревог (`NIR2.md` §15) |
| `outputs/nir2/eval/suites/counts.json` | `nir2_eval_suites` | Наборы S2 и S3 обоих корпусов: слои, семейства, позиции, проверщик, пересечение S2 и S3 (`NIR2.md` §20) |
| `outputs/nir2/eval/sources.json`, `runs.json` | `nir2_eval_sources`, `nir2_eval_runs` | EM, F1, доля верных исходников; знаменатели слоёв и время GPU (`NIR2.md` §21–22) |
| `outputs/nir2/eval/reading.json` | `nir2_reading` | Чтение В1, В2, В4, В6 по правилам протокола §8 (`NIR2.md` §23) |
| `outputs/nir2/hard_tests.json` | `nir2_hard_tests` | Трудные тесты слоёв S2 и B с моделями, нарушившими тест |
| `outputs/nir2/eval/false_alarms.json` | `nir2_false_alarms` | В3 и В5: доли ложных тревог, объединённые по моделям, разности и чтение (`NIR2.md` §24) |
| `outputs/nir2/eval/conclusions.json` | `nir2_conclusions` | Вердикты В1–В6 («подтверждено / не подтверждено / данных недостаточно») и правило перевода (`NIR2.md` §25) |
| `outputs/nir2/ner/transfer.json`, `pilot/summary.json` | `nir2_ner_transfer`, `nir2_ner_pilot` | NER: перенос сущностей генератором; пилот модели Natasha (`NIR2.md` §26–27) |

Все индексы — кодовые точки Python, конец исключён. JSONL пишется каноническим JSON (ключи отсортированы, UTF-8).

## Продолжение и бюджеты

- **Кэш предсказаний** — `outputs/nir2/cache/<модель>/<settings>/chunk-*.jsonl`, общий для всех прогонов модели. Ключ — модель, revision, SHA-256 контекста, SHA-256 вопроса, хеш настроек извлечения. Части пишутся атомарно и служат контрольными точками. Если все пары уже в кэше, модель не загружается.
- **Остановленный прогон** (Ctrl+C, `--time-budget` секунд, `--max-memory` МБ) продолжается той же командой с `--resume`. Отпечаток прогона должен совпасть, иначе запуск отказывает. Без `--resume` запуск в существующий каталог отказывает.
- Повторный прогон на тех же данных даёт побайтно тот же `predictions.jsonl`. Прогоны на GPU и CPU сравниваются по фрагментам ответов, а не по логитам: на dev-части фрагменты совпали у 773 из 773 вопросов.

## НИР-3: поиск критических последовательностей преобразований

Описание — `research/NIR3.md`, метод цепочек — `research/method.md` §16, план — `PLAN_NIR3.md`. Код — пакет `nir3/` и `scripts/nir3_*.py`. Ядро НИР-1 и код НИР-2 не меняются. Все команды ниже работают на dev-части (`data/sberquad_val_dev.jsonl`); оценочные корпуса — по протоколу `research/nir3_protocol.md` (Задача 16).

```powershell
# Адаптер с собственной нарезкой окон и его регрессия (задачи 2–3, GPU)
.venv\Scripts\python.exe scripts/nir3_adapter.py compare
.venv\Scripts\python.exe scripts/nir3_regression.py runs
.venv\Scripts\python.exe scripts/nir3_regression.py analysis

# Ходы, состояния цепочек, профили и пространства (задачи 8–10, 14а–14г; без моделей)
.venv\Scripts\python.exe scripts/nir3_moves.py dev
.venv\Scripts\python.exe scripts/nir3_chain.py dev
.venv\Scripts\python.exe scripts/nir3_spaces.py dev       # P-base, P-strict
.venv\Scripts\python.exe scripts/nir3_spaces.py wide      # P-wide
.venv\Scripts\python.exe scripts/nir3_spaces.py recount   # три профиля, два режима, с sentence_swap и без (6 процессов)
.venv\Scripts\python.exe scripts/nir3_swaps.py dev        # ход sentence_swap
.venv\Scripts\python.exe scripts/nir3_swap_quality.py select --parity even   # пакет оценки качества перестановок
.venv\Scripts\python.exe scripts/nir3_swap_quality.py score --parity even

# Сигнал, стратегии, минимизация (задачи 11–14, GPU)
.venv\Scripts\python.exe scripts/nir3_oracle.py dev
.venv\Scripts\python.exe scripts/nir3_search.py nir2      # S0 против слоя ALLOW НИР-2
.venv\Scripts\python.exe scripts/nir3_search.py dev       # S0–S4 с mbert_squad1
.venv\Scripts\python.exe scripts/nir3_minimize.py dev

# Ресурсы и выбор параметров протокола (Задача 15)
.venv\Scripts\python.exe scripts/nir3_resources.py spaces   # пространства до D = 4 без моделей (6 процессов, ≈ 32 мин; прогревает кэш разборов)
.venv\Scripts\python.exe scripts/nir3_resources.py search   # четыре модели без SberQuAD, вся сетка стратегий (GPU, свежий кэш предсказаний)
.venv\Scripts\python.exe scripts/nir3_resources.py choose   # модель стоимости и правило NIR3.md §24.1 -> outputs/nir3/resources/choice.json

# Протокол главного эксперимента НИР-3 (Задача 16): research/nir3_protocol.md, заморозка research/nir3_manifest.json
.venv\Scripts\python.exe scripts/nir3_protocol.py verify [--weights]   # intact
.venv\Scripts\python.exe scripts/nir3_protocol.py revise --path <файл> --task "Задача N" --reason "..."   # ревизия кода после заморозки

# Главный эксперимент на оценочных корпусах (задачи 17–18; сверка заморозки перед каждой командой)
.venv\Scripts\python.exe scripts/nir3_eval.py spaces     # Задача 17: пространства всех вопросов без моделей (10 процессов, ≈ 4 ч 40 мин, продолжается после остановки)
.venv\Scripts\python.exe scripts/nir3_eval.py warm       # время построения с прогретым кэшем на 10 % контекстов
.venv\Scripts\python.exe scripts/nir3_eval.py forecast   # прогноз Задачи 18 и правило сокращения -> outputs/nir3/eval/forecast.json
.venv\Scripts\python.exe scripts/nir3_eval.py build      # Задача 18, фаза 1: хранимые пространства (8 процессов, ≈ 2 ч 15 мин)
.venv\Scripts\python.exe scripts/nir3_eval.py runs       # Задача 18, фаза 2 (GPU): пять моделей на корпус, ≈ 6 ч 40 мин; ждёт сборку корпуса
.venv\Scripts\python.exe scripts/nir3_eval.py minimize   # Задача 19 (GPU): минимизация всех нарушений, Q_min (≈ 47 мин тремя процессами по корпусам, дольше всех E_A)
.venv\Scripts\python.exe scripts/nir3_eval.py transfer   # Задача 19 (GPU): минимальные состояния у всех допущенных моделей (Ц6)
.venv\Scripts\python.exe scripts/nir3_eval.py analysis   # Задача 19: чтение по протоколу §8 -> outputs/nir3/summary.json, reading.json, critical_chains.json
.venv\Scripts\python.exe scripts/nir3_eval.py packet     # Задача 20: пакет разбора (предел и прежние метки — протокол §9) -> outputs/nir3/eval/review/
#   заполнить outputs/nir3/eval/review/labels.jsonl по labels.template.jsonl, читая только packet.jsonl (key.json — после всех меток)
.venv\Scripts\python.exe scripts/nir3_eval.py review     # Задача 20: Ц3 и подтверждение Ц4 -> review/summary.json, review/reading.json, outputs/nir3/critical_chains_confirmed.json
.venv\Scripts\python.exe scripts/nir3_eval.py conclusions   # Задача 21: исчерпание бюджета, стоимость, подтверждённые цепочки, Ц1 и Ц2 после разбора -> outputs/nir3/conclusions.json (≈ 10 с, 5 процессов)

# Задача 22: копии контрольной модели с другими семенами (абляция вне замороженного набора; GPU, карта свободна)
.venv\Scripts\python.exe scripts/nir3_ctrl_seeds.py plan              # семена, порог и план сравнений -> addenda (до обучения)
.venv\Scripts\python.exe scripts/nir3_ctrl_seeds.py train 20261002    # scripts/nir2_train.py без изменений, меняется семя (≈ 32 мин); то же для 20261003
.venv\Scripts\python.exe scripts/nir3_ctrl_seeds.py sanity 20261002   # F1 на ctrl_sanity против 0,70 -> addenda
.venv\Scripts\python.exe scripts/nir3_ctrl_seeds.py runs 20261002     # S0–S4 на sberquad_val_eval в R1|P-base и R2|P-wide (≈ 11 мин)
.venv\Scripts\python.exe scripts/nir3_ctrl_seeds.py read              # Ц1 и Ц2 по моделям -> outputs/nir3/ctrl_seeds/reading.json

# Задача 23: передача и снимок
.venv\Scripts\python.exe scripts/nir3_eval.py handoff     # регрессионный набор правила регистра recase -> outputs/nir3/recase_regression.json
.venv\Scripts\python.exe scripts/nir3_snapshot.py         # тесты, шесть проверок и хеши НИР-3 -> research/verification.json (снимок НИР-2 — в истории); с 07.10.2026 снимок НИР-3 в истории, а запуск поверх снимка семестра 4 останавливается

# Сжатый кэш разборов (правило 8 PLAN_NIR3.md)
.venv\Scripts\python.exe scripts/nir3_parse_cache.py migrate   # перенос несжатых записей НИР-1/НИР-2 в сжатые
```

**Кэши и продолжение.**
- **Разборы** — `.cache/parses/<отпечаток>/<sha[:2]>/<sha>.json.zlib` (`nir3/parse_cache.py`):
  - отпечаток и проверка записи — как у `nir1/parse_cache.py`, записи сжаты zlib;
  - если на диске меньше 20 ГБ, запуск останавливается;
  - скрипты НИР-1 и НИР-2 по-прежнему пишут несжатые `<sha>.json`, команда `migrate` переносит их.
- **Предсказания НИР-3** — `outputs/nir3/cache/<модель>/<отпечаток>/chunk-*.jsonl` (`nir3/oracle.py`):
  - ключ — модель, revision, настройки адаптера, определение сигнала, контекст, вопрос и эталонные аннотации;
  - части пишутся атомарно;
  - повторный прогон берёт ответы из кэша, и записи поиска совпадают байт в байт (Задача 12).
- **Бюджет** — логический: различные состояния, запрошенные стратегией для вопроса и модели, без исходника, независимо от попаданий в кэш (`NIR3.md` §16). Результат при меньшем бюджете — начальный отрезок прогона с большим бюджетом (проверено в Задаче 15).

**Форматы НИР-3.**

| Файл | Схема | Описание |
|---|---|---|
| `searches.jsonl` | `nir3_search` | Поиск одной стратегии на одном вопросе и модели: пространство, запросы, первое и все нарушения с цепочками (`NIR3.md` §7.1) |
| `states.jsonl` | `qa_handoff` + `nir3_chain` | Нарушающие состояния с составным сертификатом; проходят `scripts/check_qa_export.py` (§6.2) |
| `search_run.json` | `nir3_search_run` | Манифест прогона: модель, адаптер, код, вход, стратегия, режим, профиль, бюджет, ресурсы (§7.2) |
| `minimizations.jsonl` | `nir3_minimization` | Минимальная цепочка, класс, проверенные подцепочки, Q_min (§7.3) |
| `outputs/nir3/spaces/*.json`, `outputs/nir3/resources/*.json` | `nir3_spaces_*`, `nir3_resources_*` | Счётчики пространств, ресурсы, модель стоимости и выбранные параметры (§15, §23, §24) |
| `outputs/nir3/eval/review/{packet.jsonl,key.json,labels.jsonl}`, `summary.json`, `reading.json`, `outputs/nir3/critical_chains_confirmed.json` | `nir3_review_*`, `nir3_critical_chains_confirmed` | Пакет разбора со скрытыми моделью, сочетанием и корпусом; скрытая часть с группами и вероятностями включения; метки; доли ложных тревог, Ц3, Ц4; исправные минимальные цепочки (§29) |
| `outputs/nir3/ctrl_seeds/{training,models}/`, `reading.json` | `nir2_training`, `nir2_model`, `nir3_ctrl_seeds_reading` | Копии `mdeberta_ctrl` с семенами 20261002 и 20261003: манифест обучения и порог, запись модели, Ц1 и Ц2 по моделям (§31) |
| `outputs/nir3/recase_regression.json` | `nir3_recase_regression` | 748 размеченных состояний разбора: 41 с ошибкой регистра (шаг, вид, решение генератора, другой дефект) и 707, которые после правки `recase` не должны измениться; причина, исправление, критерий приёмки (§32.2) |
| `outputs/nir3/conclusions.json` | `nir3_conclusions` | Чем кончается каждый поиск при каждом бюджете, логические запросы и физические вызовы, Q_min, подтверждённые цепочки с весами разбора, Ц1 и Ц2 после разбора (§30) |

**Ресурсы на dev** (Задача 15, RTX 4070): модель отвечает за 8–21 мс на запрос (в поиске пакеты около 3 пар); шесть пространств вопроса до D = 4 строятся в среднем за 2,35 с, у самого тяжёлого вопроса — 727 с; `spaces` идёт 32 мин, `search` — 47 мин; пик видеопамяти — 2,9 ГБ. Прогноз главного эксперимента и выбранные параметры — `research/NIR3.md` §24.

## NER — вторая задача (PLAN_NER.md)

Определения, ход и итоги — `research/NER.md` (§12 — итоги), протокол — `research/ner_protocol.md`, код — `nir_ner/`. Нужны те же пакеты и GPU, что для НИР-2 (новых пакетов нет); корпус FactRuEval-2016 клонируется на закреплённом коммите (команда — в `tests/needs.py`). Шаги продолжаются после остановки; повтор из кэша даёт те же байты.

```powershell
git clone https://github.com/dialogue-evaluation/factRuEval-2016 .cache/ner/factRuEval-2016
git -C .cache/ner/factRuEval-2016 checkout dfe96237fce79fde13b2021d1938587e4ea3042e
python scripts/ner_eval.py data                       # окна dev и eval -> outputs/ner/data/ (разбор генератора, без моделей)
python scripts/ner_eval.py models --download          # три трансформера на закреплённых коммитах -> .cache/ner_models/, записи моделей
python scripts/ner_eval.py models                     # проверка моделей на исходниках dev (GPU; Natasha — CPU)
python scripts/ner_eval.py suites --part dev          # одношаговые тесты окон, оба проверщика, слои ALLOW / DEFER / B
python scripts/ner_eval.py runs --part dev            # модели на окнах и тестах, кэш outputs/ner/cache/, счётчики и прогноз
python scripts/ner_eval.py suites --part eval         # то же на eval — только после коммита research/ner_protocol.md
python scripts/ner_eval.py runs --part eval
python scripts/ner_eval.py analysis                   # Н1 (вердикт), проверки чувствительности, Н3 -> outputs/ner/eval/reading.json
python scripts/ner_eval.py packet                     # пакет разбора R1–R5 (элементы вперемешку по хешу id теста)
#   заполнить outputs/ner/eval/review/reviews.json, читая только packet.jsonl (key.json — после всех меток)
python scripts/ner_eval.py review                     # Н2 и уточнение к Н1 -> review/summary.json
python scripts/ner_eval.py chains --part dev          # цепочки НИР-3: R1, P-base, S0–S2, бюджеты 8 / 16 / 64, минимизация
python scripts/ner_eval.py chains --part eval         # только после раздела «Цепочки» протокола
python scripts/ner_eval.py minimize --part eval --packet   # пакет минимальных цепочек длины ≥ 2
#   заполнить outputs/ner/eval/chains/review/reviews.json, читая только packet.jsonl
python scripts/ner_eval.py minimize --part eval --read     # НЦ1, НЦ2 -> outputs/ner/eval/chains/reading.json
python scripts/ner_eval.py demo                       # демонстрационный корпус NER комплекса -> nir4/data/demo_ner.jsonl
python scripts/ner_eval.py complex                    # этапы комплекса (task ner) против эксперимента на ner_dev из кэша
python scripts/ner_eval.py reference                  # эталон демонстрации NER (Natasha, CPU) -> nir4/data/demo_ner_reference.json
python scripts/nir4.py run nir4/data/demo_ner_settings.json   # демонстрация NER в комплексе (демонстрация, а не измерение)
```

Тесты — `tests/test_ner_*.py`; NER в комплексе — `tests/test_ner_complex.py`, `tests/test_ner_stages.py`, `tests/test_ner_web.py` (форма, страницы, эталон демонстрации и сквозной путь через очередь на настоящей Natasha) (синтетика; настоящий корпус, веса и записи прогонов вне git — через `tests/needs.py`). Ресурсы на RTX 4070 при свободной карте: прогон четырёх моделей на `eval` — около 5 мин GPU, цепочки на `eval` — около 2 мин; пик памяти одной модели — 2,2 ГБ.

## Проверки

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v    # весь набор тестов
.venv\Scripts\python.exe scripts/main_experiment.py verify   # замороженное ядро НИР-1 (тег nir1-frozen + документированные патчи Задачи 9а): intact
.venv\Scripts\python.exe scripts/nir2_data.py verify         # данные НИР-2: intact
.venv\Scripts\python.exe scripts/nir2_protocol.py verify --weights   # заморозка главного эксперимента (с весами моделей): intact
.venv\Scripts\python.exe scripts/nir2_protocol.py verify --extension --weights   # заморозка дополнения (с весами, включая mdeberta_ctrl): intact
.venv\Scripts\python.exe scripts/nir2_extension.py verify-data   # данные дополнения: intact
.venv\Scripts\python.exe scripts/nir3_protocol.py verify       # заморозка главного эксперимента НИР-3: intact
.venv\Scripts\python.exe scripts/nir2_snapshot.py            # снимок НИР-2 (главный эксперимент и дополнение); с 04.10.2026 он в истории verification.json, а запуск поверх снимка НИР-3 останавливается
.venv\Scripts\python.exe scripts/nir3_snapshot.py            # снимок НИР-3: тесты, шесть проверок, хеши файлов; с 07.10.2026 он в истории verification.json (history_2026_10_04_nir3), тест tests/test_nir3_snapshot.py сверяет его там
.venv\Scripts\python.exe scripts/nir4_snapshot.py write      # снимок семестра 4: тесты, восемь проверок, проверки протоколов с весами, хеши -> research/verification.json (≈ 25 мин)
.venv\Scripts\python.exe scripts/nir2_smoke.py run           # сквозной прогон на train-рангах 1–100, ресурсы
.venv\Scripts\python.exe scripts/nir2_smoke.py pilot         # сверка с пилотом НИР-1 (mbert_squad1)
.venv\Scripts\python.exe scripts/nir2_attachment.py dev      # детекторы привязки на dev-части
```

Кэш предсказаний, веса моделей, `.cache/` и `.venv/` в репозиторий не входят; всё восстанавливается командами выше по закреплённым хешам.

## Семестр 4: программный комплекс

Описание и контракты — `research/NIR4.md`, план — `PLAN_NIR4.md`. Код — пакет `nir4/`, командная строка — `scripts/nir4.py`, результаты — `outputs/nir4/`. Движки `nir1/`, `nir2/`, `nir3/` вызываются без изменений.

Один файл настроек задаёт весь прогон: генерация → тестирование одношаговых преобразований → поиск цепочек → минимизация → пакет разбора → чтение → отчёт.

```powershell
# демонстрационный прогон: подставная модель stub на демонстрационном корпусе, без GPU (около 25 с)
.venv\Scripts\python.exe scripts/nir4.py run nir4/data/demo_settings.json
.venv\Scripts\python.exe scripts/nir4.py run nir4/data/demo_settings.json --until test   # только до этапа test
.venv\Scripts\python.exe scripts/nir4.py status outputs/nir4/runs/demo     # состояние, прогресс и время этапов
.venv\Scripts\python.exe scripts/nir4.py resume outputs/nir4/runs/demo     # продолжить с контрольных точек
.venv\Scripts\python.exe scripts/nir4.py verify outputs/nir4/runs/demo     # выходы этапов против хешей: intact
.venv\Scripts\python.exe scripts/nir4.py report outputs/nir4/runs/demo     # report.json и report.md
#   разметка: заполнить packet/labels.jsonl по packet/labels.template.jsonl, читая только packet/packet.jsonl
.venv\Scripts\python.exe scripts/nir4.py open-key outputs/nir4/runs/demo   # ключ — только после всех меток
.venv\Scripts\python.exe scripts/nir4.py resume outputs/nir4/runs/demo     # чтение и отчёт с долями ложных тревог
.venv\Scripts\python.exe -m nir4.demo                                      # пересобрать nir4/data/demo.jsonl
```

**Файл настроек** — JSON-объект `nir4_settings`. Обязательны `schema`, `name`, `model`, `corpus`; остальные поля имеют значения по умолчанию из `research/NIR3.md` §30.7: `kind` = `chains`, `chain_mode` = `R1`, `profile` = `P-strict`, `strategies` = `["S1"]`, `budgets` = `[16]`, `depth` = 4, `device` = `cuda`. Все поля и допустимые значения — `research/NIR4.md` §4.2 и `nir4/settings.py::FIELDS`. Неизвестное поле — ошибка. Все ошибки выводятся сразу: поле, значение, что допустимо. Пример:

```json
{"schema": "nir4_settings", "name": "demo", "model": "stub", "corpus": "demo", "device": "cpu"}
```

Модели — реестр `nir4/registry.py`: пять моделей НИР-2, `mdeberta_ctrl` и две её копии НИР-3, новая модель протокола семестра 4 `xlmr_base_squad2` (`deepset/xlm-roberta-base-squad2`; файлы — `python scripts/nir4_protocol.py model --download`), подставная `stub` (только `demo` и `sberquad_val_dev`, `"device": "cpu"`). Корпуса — `demo`, `sberquad_val_dev`, `sberquad_val_eval`, `xquad_ru`, `sberquad_train_free` (E_A); допуск модели к корпусу — по её записи `model.json`, как в НИР-2 и НИР-3. Тексты оценочных корпусов не печатаются: только счётчики.

**Продолжение и проверки.**
- Каждый этап пишет `stage.json` (`nir4_stage`): хеши входов, кода и выходов, статус, прогресс, контрольную точку, время. Завершённый этап не повторяется. Остановленный (Ctrl+C, сбой) продолжается той же командой или `resume`. Если изменились настройки, входы или код, этап отказывается работать в том же каталоге: новый прогон — в другой `output`.
- Этапы `read` и `report` пересчитываются при новых метках и открытом ключе.
- Перед каждым этапом проверяется свободное место (`min_free_disk_gb`, по умолчанию 20 ГБ). Перед загрузкой модели на GPU (этапы `test`, `search`, `minimize`; если все ответы уже в кэше, модель не загружается и карта не проверяется) — `nvidia-smi`: модель не загружается, если свободно меньше 3 ГиБ видеопамяти (`--min-free-vram МИБ` у `run` и `resume` меняет порог, на записи он не влияет); загрузка карты сама по себе не останавливает этап и записывается в `stage.json` (`gpu_before`: занятая и общая память, загрузка, драйвер, число процессов). Рядом с другой нагрузкой на карте (например, игрой) прогоны идут медленнее, ответы те же.
- Кэш предсказаний комплекса — `outputs/nir4/cache/<reader>/` (поле `prediction_cache`), в репозиторий не входит.

| Файл в `outputs/nir4/runs/<имя>/` | Схема | Описание |
|---|---|---|
| `settings.json` | `nir4_settings` | Нормализованные настройки прогона |
| `<этап>/stage.json` | `nir4_stage` | Манифест этапа (`research/NIR4.md` §4.3) |
| `generate/input.jsonl`, `run.*`, `checker.json` | НИР-1 | Выборка (исходные строки корпуса), журнал и экспорт генератора, вывод независимого проверщика |
| `test/suite.jsonl`, `suite.json` | `nir2_test`, `nir2_suite` | Набор НИР-2 |
| `test/sources/`, `test/run/` | `nir2_run`, `nir2_prediction` | Прогоны НИР-2 на исходниках и на тестах |
| `test/metrics.json` | `nir4_test_metrics` | Доли нарушений и согласованности по слоям, семействам и позициям с интервалами, типы расхождений, исходники |
| `search/searches.jsonl`, `states.jsonl` | `nir3_search`, `qa_handoff` + `nir3_chain` | Записи поиска НИР-3 и нарушающие состояния с составным сертификатом |
| `search/spaces.jsonl`, `search_run.json` | —, `nir4_search_run` | Размеры S(D) по вопросам; сводка поиска |
| `minimize/minimizations.jsonl`, `minimal_states.jsonl` | строки `min` / `qmin` / `done` НИР-3 | Минимальные цепочки, классы, Q_min; экспорты минимальных состояний |
| `packet/packet.jsonl`, `key.json`, `labels.template.jsonl`, `labels.jsonl`, `key_opened.json` | `nir4_review_key` | Пакет разбора со скрытыми полями, ключ, шаблон и метки (`reviewer`, `independent`), отметка об открытии ключа |
| `read/reading.json` | `nir4_reading` | Описательные показатели одной модели с интервалами, без вердиктов |
| `report.json`, `report.md` | `nir4_report` | Отчёт прогона; `report.md` строится только из `report.json` |

**Эквивалентность с НИР-2 и НИР-3** (Задача 6, ядро до правки; ответы из кэшей НИР-2 и НИР-3, модель не загружается):

```powershell
.venv\Scripts\python.exe scripts/nir4_equivalence.py prepare   # части кэшей mbert_squad1 -> outputs/nir4/cache/equivalence/
.venv\Scripts\python.exe scripts/nir4_equivalence.py run       # конвейер до minimize: S2 НИР-2 и R1 / P-base, S1 протокола НИР-3 (≈ 7 мин)
.venv\Scripts\python.exe scripts/nir4_equivalence.py compare   # -> outputs/nir4/equivalence.json
```

**Патч правила регистра ядра НИР-1** (Задача 8, `research/method.md` §17; тег состояния до патча — `nir3-frozen`):

```powershell
.venv\Scripts\python.exe scripts/nir4_patch.py before       # только на нетронутом ядре: демонстрации и dev S2 «до», проверка способа повторного вывода 748 состояний
.venv\Scripts\python.exe scripts/nir4_patch.py regression   # после патча: 748 состояний (41 / 707), демонстрации и dev, этап test на sberquad_val_eval -> outputs/nir4/recase/regression.json
.venv\Scripts\python.exe scripts/nir4_patch.py register     # один раз: post_freeze_patches в манифесте НИР-1, code_revision в манифестах НИР-2, дополнения и НИР-3
```

После патча кэш разборов пишется под новым отпечатком: он хеширует `scripts/audit_sberquad.py`, где лежит и разборщик; первый прогон на корпусе разбирает тексты заново. `main_experiment.py verify --canary` сообщает «canary decisions differ» — это записанное следствие патча (`NIR4.md` §12); шесть проверок его не запускают.

**Детекторы риска** (блок 3, `research/method.md` §18; код — `nir4/detectors/`; модель не вызывается, только разборщики на CPU):

```powershell
.venv\Scripts\python.exe scripts/nir4_detectors.py classes     # состав классов А, Б, В для воспроизведения -> outputs/nir4/detectors/classes.json
.venv\Scripts\python.exe scripts/nir4_detectors.py dev         # слой 1 R1 / P-strict на dev: сколько ALLOW уходит в DEFER -> dev.json (≈ 25 с при прогретом кэше разборов)
.venv\Scripts\python.exe scripts/nir4_detectors.py reproduce   # 748 размеченных состояний НИР-3, описательно -> reproduction.json
# приёмка (Задача 13, правило research/method.md §18.7): один раз, по порядку
.venv\Scripts\python.exe scripts/nir4_detectors.py eval-frame  # слой 1 R1 / P-strict на sberquad_val_eval, только счётчики -> eval.json (≈ 4 мин)
.venv\Scripts\python.exe scripts/nir4_detectors.py sample      # хеши детекторов в ключ, половины из свежих контекстов -> acceptance/packet.jsonl, key.json
#   разметка: acceptance/labels.jsonl по labels.template.jsonl, читая только packet.jsonl
.venv\Scripts\python.exe scripts/nir4_detectors.py open-key    # ключ — только после всех меток
.venv\Scripts\python.exe scripts/nir4_detectors.py read        # p1, p0, интервал разности, решение -> acceptance/acceptance.json
```

**Минимизация R2 с повторным выводом подцепочек по текущему состоянию** (Задача 14, `research/method.md` §19; конвейер использует её на этапе `minimize`):

```powershell
.venv\Scripts\python.exe scripts/nir4_minimize.py prepare       # копии кэшей предсказаний НИР-3 -> outputs/nir4/cache/minimize/ (каталоги НИР-3 только читаются)
.venv\Scripts\python.exe scripts/nir4_minimize.py interaction   # 442 взаимодействующие цепочки разбора НИР-3, правило НИР-3 против нового -> outputs/nir4/minimize/interaction.json (≈ 5 мин, GPU только для новых состояний)
```

Итог приёмки: ни один детектор не принят, профиль по умолчанию — P-strict (`research/NIR4.md` §17). Детекторы включаются опцией настроек конвейера `"generator": {"guards": ["predicate_attachment", "group_integrity", "coordination"]}` (любое подмножество): на этапе `test` они переводят тесты ALLOW генератора в DEFER (размеченный журнал — `<прогон>/test/guarded/`), на этапах `search`, `minimize`, `packet` — допущенные ходы.

Записи `dev` по вопросам (`outputs/nir4/detectors/dev/layer1.jsonl`, без текстов) в репозиторий не входят: они воспроизводятся, их хеш — в `dev.json`. Тест `tests/test_nir4_detectors.py` проверяет, что `dev.json` и `reproduction.json` сделаны текущим кодом детекторов.

**Протокол проверки комплекса** (блок 7, `research/nir4_protocol.md`; основания — `outputs/nir4/eval/`):

```powershell
.venv\Scripts\python.exe scripts/nir4_protocol.py choice              # один раз: кандидаты с фактами Hugging Face, выбор новой модели -> model_choice.json
.venv\Scripts\python.exe scripts/nir4_protocol.py model --download    # GPU: файлы модели (один раз), хеши Hugging Face, токенизатор, время, dev -> model_check.json
.venv\Scripts\python.exe scripts/nir4_protocol.py baseline            # числа НИР-3 при настройках протокола, без текстов -> baseline.json (≈ 30 с)
.venv\Scripts\python.exe scripts/nir4_protocol.py settings            # файлы настроек четырёх прогонов и двойников -> settings/
.venv\Scripts\python.exe scripts/nir4_protocol.py forecast            # прогноз машинного времени -> forecast.json
.venv\Scripts\python.exe scripts/nir4_protocol.py freeze              # один раз, до прогонов -> research/nir4_manifest.json
.venv\Scripts\python.exe scripts/nir4_protocol.py verify              # intact; --weights сверяет и веса новой модели
```

После заморозки код меняется только записью `code_revision`: `scripts/nir4_protocol.py revise --path ФАЙЛ --task "Задача N" --reason ПРИЧИНА`.

Прогоны протокола (Задача 23, `research/NIR4.md` §27) — через веб-интерфейс, страница «Прогоны»; их запись и двойники — из командной строки:

```powershell
.venv\Scripts\python.exe scripts/nir4_protocol.py preflight                     # до прогонов: прогноз, карта и диск, двойники на демо -> addenda
.venv\Scripts\python.exe scripts/nir4_protocol.py register eval-sberquad-pstrict # после прогона через интерфейс -> addenda (run)
.venv\Scripts\python.exe scripts/nir4_protocol.py twin eval-sberquad-pstrict     # копия кэша новой модели в корень двойника
.venv\Scripts\python.exe scripts/nir4.py run outputs/nir4/eval/settings/eval-sberquad-pstrict.json --until packet --root outputs/nir4/eval/cli/cli-sberquad-pstrict
.venv\Scripts\python.exe scripts/nir4_protocol.py equivalence                   # П4 и машинное время -> outputs/nir4/eval/equivalence.json
```

Разбор и чтение (Задача 24, `research/NIR4.md` §28): метки четырёх пакетов — на странице «Разбор» (оценщик `assistant`), затем «Открыть ключ» и «Пересчитать чтение и отчёт» у каждого пакета; после этого:

```powershell
.venv\Scripts\python.exe scripts/nir4_protocol.py read                          # П1–П3 и описательное чтение -> outputs/nir4/eval/reading.json, addenda (reading)
```

Передача (Задача 25, `research/NIR4.md` §30): исправление проверки карты — один загруженный читатель на процесс (`nir4/pipeline.py`, тест `tests/test_nir4_cli.py::GpuTest::test_one_reader_per_process`); эталон демонстрационного прогона снят заново; чистая установка и снимок:

```powershell
.venv\Scripts\python.exe scripts/nir4_install_check.py reference                # эталон демонстрационного прогона после правки кода этапов
.venv\Scripts\python.exe scripts/nir4_install_check.py check --result outputs/nir4/handover/clean_install.json   # ≈ 25 мин
.venv\Scripts\python.exe scripts/nir4_snapshot.py write                         # тесты, восемь проверок, проверки с весами, хеши -> research/verification.json
```

**Веб-интерфейс: руководство по запуску** (блок 5, `research/NIR4.md` §19–23). Сервер слушает только `127.0.0.1`; страницы не обращаются к внешним адресам — HTMX 2.0.4 и свои стили лежат в проекте (`nir4/web/static/`, хеш и лицензия HTMX — в `htmx.json`).

1. **Установка** (один раз; версии закреплены, уже закреплённые пакеты не сдвигаются):

```powershell
.venv\Scripts\python.exe -X utf8 -m pip install -r requirements-web.txt -c requirements-lock.txt -c requirements-qa.txt
```

2. **Запуск:**

```powershell
.venv\Scripts\python.exe -m nir4.web
```

Интерфейс — http://127.0.0.1:8000/ (другой порт — `--port 8765`). Остановка — Ctrl+C. На одном корне — один сервер (блокировка `outputs/nir4/jobs.lock`): второй на том же корне не запускается, рядом — только с другим `--root`. Задачи — отдельные процессы. Если процесс задачи оборвался вместе с сервером, задача получит «ошибка», и кнопка «Продолжить» доведёт её с контрольных точек. Чтобы попробовать интерфейс, не оставляя задач и прогонов в `outputs/nir4/`, сервер запускают с временным корнем:

```powershell
.venv\Scripts\python.exe -m nir4.web --port 8765 --root $env:TEMP\nir4-web
```

3. **Страницы и обычный порядок работы:**
   - «Очередь» (`/`) — карта (по `nvidia-smi`), диск, задачи. Одновременно идут одна задача с GPU и одна без GPU. Перед задачей с GPU проверяются карта (свободно не меньше 3072 МиБ) и место на диске; при отказе задача ждёт с причиной.
   - «Прогоны» (`/runs`, §20) — форма из схемы настроек со значениями по умолчанию или загруженный в неё файл настроек; проверка схемой при каждом изменении; «Поставить в очередь». Список задач с прогрессом этапов и оценкой оставшегося времени; страница задачи с журналом; «Остановить» и «Продолжить» (прогон продолжается с контрольных точек).
   - «Результаты» (`/results`, §21) — таблицы этапов `test` и `read` с интервалами, сравнение стратегий, критические цепочки с фильтрами, страница цепочки с подсветкой по карте сертификата; выгрузки `report.md`, `report.json`, `reading.json`, CSV и JSON. Тексты цепочки оценочного корпуса — только по кнопке «Показать тексты этой цепочки», и каждое раскрытие пишется в журнал прогона.
   - «Разбор» (`/review`, §22) — пакет разбора прогона. Элемент показывает только вопрос, тексты с подсветкой и шаги. Метка — клавиши 1–4, номер дефектного хода — 5–8, S или Ctrl+Enter — записать, N / P — следующий / предыдущий; в полях ввода клавиши печатают текст, Alt+… — запасной путь. Ассистент размечает под именем `assistant`. После всех меток — «Открыть ключ», затем «Пересчитать чтение и отчёт» (задача очереди). Отчёт с долями ложных тревог — на странице «Результаты».
   - «Целостность» (`/integrity`, §23) — «Запустить проверки» ставит задачу очереди: шесть проверок НИР-1–3, тест снимка проекта и сверка протокола семестра 4, последний результат каждой — в таблице. Манифесты, журналы `addenda`, патчи ядра (`post_freeze_patches`), ревизии кода (`code_revision`), протоколы и снимок — только чтение.
4. **Где что лежит:**
   - реестр задач — `outputs/nir4/jobs.sqlite`; журналы задач — `outputs/nir4/logs/<id>.log`; результаты проверок — `outputs/nir4/logs/checks/<id>.json` (всё это в git не входит);
   - прогоны — `outputs/nir4/runs/<имя>/`: их тяжёлые записи не входят в git, а `settings.json`, манифесты этапов и отчёт — входят, если прогон коммитится;
   - метки — `packet/labels*.jsonl` и журнал их записи `packet/labels.log.jsonl`; журнал раскрытий текстов — `<прогон>/reveals.jsonl`.

Проверки из командной строки — `python scripts/nir4.py checks` (или `--only ИМЯ …`); задачу прогона можно поставить и из Python, без интерфейса:

```powershell
.venv\Scripts\python.exe -c "import json; from nir4 import jobs; print(jobs.Queue().submit(json.load(open('nir4/data/demo_settings.json', encoding='utf8')))['id'])"
```

Документация комплекса — `docs/architecture.md`, `docs/user_guide.md`, `docs/cli.md`; тест `tests/test_nir4_docs.py` проверяет, что каждая команда из них существует. Тесты интерфейса — `tests/test_nir4_web*.py`. Сквозной тест `tests/test_nir4_web_flow.py` проходит путь пользователя на подставной модели настоящими процессами очереди: задача из формы → результаты → разметка, ключ и пересчёт → `report.md` → проверки кнопкой. Затем он обходит все страницы и статические файлы в поисках внешних адресов.

Тесты семестра 4 — `tests/test_nir4_*.py`; они работают на демонстрационном корпусе с подставной моделью, без GPU и без сети.

## Исправления по ревью (08.10.2026)

Находки независимого ревью — `REVIEW.md`, план исправлений — `PLAN_REVIEW_FIXES.md`, решения и числа — `research/NIR4.md` §31, сводка по задачам — `research/PROGRESS_REPORT.md`, раздел «Исправления по ревью». Команды — `scripts/review_fixes.py` (все одиннадцать с назначением — `docs/cli.md`, раздел `scripts/review_fixes.py`), тесты — `tests/test_review_fixes.py`; задачи 7–11 (очередь и веб-слой) команд не добавляют — их проверяют тесты, перечисленные ниже.

```powershell
# Задача 1: ревизия кода, замороженного несколькими манифестами (НИР-2, дополнение, НИР-3, семестр 4) — одна команда
.venv\Scripts\python.exe scripts/review_fixes.py revise --path nir3/chain.py --task "Задача 2" --reason ПРИЧИНА
# после правки кода этапов: эталон демонстрации заново, выходы равны прежним байт в байт, запись code_revision (≈ 20 с)
.venv\Scripts\python.exe scripts/review_fixes.py reference --task "Задача 2"
# Задача 3: скан записей на дефект окна R1 (только счётчики) -> outputs/nir4/review_fixes/r1_case_scan.json; --register — запись addenda (≈ 4 мин)
.venv\Scripts\python.exe scripts/review_fixes.py scan-r1-case --register
# Задача 4: эталон после правки концов строк — выходы search и minimize сверяются с прежними построчно
.venv\Scripts\python.exe scripts/review_fixes.py reference --task "Задача 4" --line-endings
# Задача 5: каталоги кэша прежней раскладки — план (печать) и записи addenda cache_legacy (только они разрешают их чтение)
.venv\Scripts\python.exe scripts/review_fixes.py cache-legacy
.venv\Scripts\python.exe scripts/review_fixes.py cache-legacy --register
# Задача 6: каждый модуль, определения которого использует код этапа, лежит в его списке кода (статически, ast)
.venv\Scripts\python.exe -m unittest tests.test_nir4_stage_code
```

Запись уходит во все манифесты, где путь есть в замороженном коде или в списке кода (новый файл); пути ядра НИР-1 команда отвергает. Сверка протокола семестра 4 принимает изменённые манифесты НИР-2, дополнения и НИР-3 только с хвостом таких записей (`tests/test_nir4_protocol.py::EarlierManifestsTest`).

Задача 2 (находка 1): окно хода R1 и смена регистра вне окна — `tests/test_nir3_chain.py::LowerCaseSentenceTest` (без Natasha, ход собран `move_with_map`).

Задача 3: признак дефекта окна R1 на синтетике — `tests/test_review_fixes.py::ScanR1CaseTest`. Новый файл результата в `outputs/nir4/` тест снимка принимает только по `files_sha256` записи `addenda` после снимка (`tests/test_nir4_snapshot.py`).

Задача 4: LF в дописываемых JSONL и продолжение после обрезанной строки — `tests/test_nir4_chains.py::ContinuationTest::test_line_feeds_after_a_cut_line`; построчная сверка эталона — `tests/test_review_fixes.py::LineEndingCheckTest`.

Задача 5: каталог кэша с хешем адаптера и правило каталогов прежней раскладки — `tests/test_nir2_runner.py::CacheDirectoryTest`, `tests/test_nir3_oracle.py::CacheDirectoryTest`, `tests/test_review_fixes.py::CacheLegacyTest` (демонстрационный прогон без вызовов модели только с записями `cache_legacy`), `CacheLegacyPlanTest`.

Задача 6: полнота списков кода этапов — `tests/test_nir4_stage_code.py` (статический анализ использования определений; модуль, который только импортирован, не считается).

Задача 7: процесс задачи после перезапуска сервера — `tests/test_nir4_jobs.py::RestartTest` (настоящий посторонний процесс; pid с другим временем создания не считается задачей и не завершается; строка прежней схемы реестра).

Задача 8: атомарные переходы состояний задач — `tests/test_nir4_jobs.py::AtomicTest` (два планировщика на одном реестре, остановка во время запуска, сбой запуска, `resume` при живом процессе, прерванный запуск).

Задача 9: один сервер на корень — `tests/test_nir4_web.py::ServerLockTest` (блокировка, второе приложение, второй настоящий процесс `python -m nir4.web`).

Задача 10: журнал раскрытий пишут только POST-действия страниц — `tests/test_nir4_web_results.py` (`test_reveals_are_journaled`, `test_evaluation_texts_only_on_request`), `tests/test_nir4_web_review.py::test_openings_before_labels_are_reported`.

Задача 11: числа форм и схема настроек — `tests/test_nir4_web_runs.py::PageTest::test_numbers_that_are_not_numbers`, `tests/test_nir4_web_review.py::test_a_move_that_is_not_a_number`, `tests/test_nir4_settings.py::test_numbers_are_finite`.

Задача 12: проверка с ожиданием «OK» не проходит при пропущенных тестах (`tests/test_nir4_web_integrity.py`); `scripts/nir4_snapshot.py write` пишет снимок с `checks: null`, затем запускает восемь проверок — тест снимка проверяет записанный снимок — и пишет снимок ещё раз (`tests/test_nir4_snapshot.py::OrderTest`).

Задача 13: тест снимка сверяет все файлы снимка — код (по `code_revision`), документы и `tests/*.py` (по последней записи `files_sha256` после снимка), данные, результаты, манифест семестра 4 (усечённым хешем `manifest_sha256_at_snapshot`) и число тестов (`tests.discovered`). После снимка изменённые документы и тесты регистрируются одной записью на задачу:

```powershell
.venv\Scripts\python.exe scripts/review_fixes.py documents --task "Задача N" --reason ЧТО_ИЗМЕНЕНО
```

Задача 14: определения под хешем — `scripts/nir4_protocol.py verify` сверяет `research/method.md` и `research/NIR2.md` с последней записью `addenda` `definitions` (`tests/test_nir4_protocol.py::DefinitionsTest`); новая запись — `scripts/review_fixes.py definitions --task "Задача N" --reason ПРИЧИНА`.

Задача 15: интервалы бутстрепа закреплены числом — `tests/test_nir2_metrics.py::KnownIntervalTest`, `tests/test_nir3_reading.py::KnownIntervalTest`. Случай: 40 контекстов по одному наблюдению, 20 нарушений и 20 без; доля на перевыборке распределена как Binomial(40; 0,5)/40, 95 % интервал — [0,35; 0,65] (границы проверяются как 0,30 < low < 0,40, 0,60 < high < 0,70 и литералом при семени 20260924 и 10 000 перевыборок). Перцентили 25–75 дают [0,45; 0,55], 0,05–99,95 — [0,25; 0,75]: обе подмены роняют оба теста.

Задача 16: перенос вставленной запятой через следующий шаг — `tests/test_nir3_chain.py::ComposeTest::test_an_inserted_comma_is_carried_by_a_later_step` (два хода `source_group_move` со вставкой запятой из `nir1/families.py::move_source`; ход более раннего предложения вторым сдвигает запятую первого шага с 35 на 36). `compose` без `{step[j] …}` роняет этот тест.

Задача 17 (находка 13; расширено решением пользователя 08.10.2026): на клоне без `.cache/` и без файлов `outputs/`, исключённых из git, тесты, которым они нужны, пропускаются, а не падают. Правило одно — `tests/needs.py`: тест пропускается только из-за отсутствующего внешнего или воспроизводимого файла, причина называет файл и команду, которая его приносит (`needs.need(...)` — декоратор, `needs.require(...)` — внутри теста; готовые `needs.udpipe`, `needs.sberquad`, `needs.main_runs`, `needs.weights(имя)` для весов моделей); `FileNotFoundError` из-за такого файла не допускается. `tests/test_needs.py` проверяет правило: каждый путь, который тесты называют через помощник, игнорируется git и не отслеживается, каждая команда называет скрипт проекта, константы равны константам кода. Модули, временные каталоги которых лежат в `.cache/`, создают его в `setUpModule` (12 модулей). Проверка — на настоящем клоне (переименовывать `.cache` нельзя):

```powershell
git -c core.autocrlf=false clone --config core.autocrlf=false . $env:TEMP\nir-clone
cd $env:TEMP\nir-clone
D:\my-maga\.venv\Scripts\python.exe -X utf8 -m unittest tests.test_corpus_integrity tests.test_nir4_cli   # пропуски вместо ошибок
```

`core.autocrlf=false` — чтобы файлы клона совпали с проектом байт в байт (файлы НИР-1 хранятся с CRLF). Пять `verify` и восемь проверок на голом клоне не работают: сверка окружения (`scripts/main_experiment.py::environment`, ей пользуются все пять) хеширует модель UDPipe из `.cache/udpipe` и падает на `FileNotFoundError`; модели Natasha ставятся пакетами pip и на клоне есть (`research/NIR4.md` §31.8). Проверка установки поэтому идёт при сохранённом `.cache/`. Кэши, которые проверка установки сохраняет и записывает, — `tests/test_nir4_install_check.py::CachesTest`.

Задача 18 (находка 10): «опровергнуто» для интервала ниже 0 в `one_sided` и `defer_rule` (`tests/test_nir2_eval.py::VerdictWordsTest`, `tests/test_nir2_extension_reading.py::MappingTest`); правило малого числа событий в Ц6 через `nir3/reading.py::share_verdict` (`tests/test_nir3_reading.py::ReadTest::test_c6_few_baseline_events`: у базы 3 события из 60 — при 10 переносах «мало событий», хотя бутстреп разности выше 0; при 15 — «выше 0»). Пересчёт вердиктов исправленным кодом без записи в `outputs/` НИР-2 и НИР-3 (≈ 1 мин; `tests/test_review_fixes.py::ReadingRecheckTest`):

```powershell
.venv\Scripts\python.exe scripts/review_fixes.py reading-recheck   # -> outputs/nir4/review_fixes/reading_recheck.json; --register — запись addenda
```

Задача 19 (находка 5): структурная оговорка к Ц2 — по сохранённым `searches.jsonl` НИР-3 при бюджетах 8, 16, 32, 64 доля вопросов «пространство больше бюджета» с тождественными записями S3 и S4, остаток бюджета после слоя глубины 1 и совпадение агрегатов S4 − S1 и S3 − S1 `reading.json` (≈ 35 с; только счётчики; `tests/test_review_fixes.py::C2BudgetTest` — синтетика двух вопросов):

```powershell
.venv\Scripts\python.exe scripts/review_fixes.py c2-budget   # -> outputs/nir4/review_fixes/c2_budget.json; --register — запись addenda c2_budget_8
```

Задача 21: эквивалентность Задачи 6 на исправленном движке из кэша (≈ 7 мин, загрузка модели запрещена). Сверки: с записями НИР-2 и НИР-3 — отличия генератора разбираются по кодам причин (патч регистра `recase_2026_10_05` пришёл после Задачи 6); с тем же прогоном кода до ревью — записи равны, кроме хешей кода, CRLF прежнего кода и `cache_directory` (`tests/test_review_fixes.py::AgainstPreReviewTest`, `AgainstFormerRunTest`). Прогон кода до ревью делается в клоне на коммите `7e1d7d1` с копией `outputs/nir4/cache/equivalence/` и тем же кэшем разборов (каталожное соединение `.cache/parses`), см. `research/NIR4.md` §31.11:

```powershell
.venv\Scripts\python.exe scripts/review_fixes.py equivalence-after-fixes --run --register --pre-review КАТАЛОГ_ПРОГОНА_В_КЛОНЕ
```

Задача 24 (остатки повторной проверки ревью, 11.10.2026): число из 5000 цифр в файле настроек — `tests/test_nir4_web_runs.py` (загрузка), `tests/test_nir4_settings.py::test_a_number_of_5000_digits_in_a_file`; повторная остановка живого процесса и два планировщика в двух потоках — `tests/test_nir4_jobs.py::AtomicTest::test_a_repeated_stop_ends_a_living_process_again`, `test_two_schedulers_in_two_threads`; предел пропусков (`MAX_SKIPPED`) и все ключи снимка — `tests/test_nir4_snapshot.py`; строгий критерий «только коды регистра» — `tests/test_review_fixes.py::CaseCodesStrictTest`. Новые файлы (прежние `reading_recheck.json` и `equivalence_after_fixes.json` не меняются):

```powershell
.venv\Scripts\python.exe scripts/review_fixes.py case-codes --register    # -> outputs/nir4/review_fixes/equivalence_after_fixes_case_codes.json
.venv\Scripts\python.exe scripts/review_fixes.py c6-baseline --register   # -> outputs/nir4/review_fixes/reading_recheck_c6_baseline.json (≈ 1 мин)
```

## Второе ревью (11.10.2026)

План — `PLAN_SECOND_REVIEW.md` по находкам `SECOND_REVIEW.md`; решения и числа — `research/NIR4.md` §32; определения анализов записаны до подсчётов — `research/second_review_definitions.md` (записи `protocol_addendum` / `second_review_definitions…`). Команды регистрации — `scripts/review2.py revise | reference | documents | definitions | addendum` (`docs/cli.md`). Анализы читают только сохранённые записи (модель не вызывается) и пишут счётчики, доли и интервалы в `outputs/nir4/review2/`; `--register` — запись `addenda` с `files_sha256` файла:

```powershell
.venv\Scripts\python.exe scripts/review2.py measure-nir2 --register            # Задача 2: мера нарушения НИР-2 по V0–V6 (≈ 2 мин)
.venv\Scripts\python.exe scripts/review2.py verdicts-nir2 --register           # Задача 3: вердикты НИР-2 при V0–V6 (≈ 20 мин)
.venv\Scripts\python.exe scripts/review2.py measure-nir3 --register            # Задача 4: мера нарушения в записях НИР-3 (≈ 15 мин)
.venv\Scripts\python.exe scripts/review2.py c1-spend --register                # Задача 5: Ц1 — фактические и равные траты, знаковый тест
.venv\Scripts\python.exe scripts/review2.py c6-controls --register             # Задача 6: Ц6 — база по тому же вопросу, метки
.venv\Scripts\python.exe scripts/review2.py c3-strata --register               # Задача 7: Ц3 по слоям и рубрика
.venv\Scripts\python.exe scripts/review2.py ht --register                      # Задача 7: интервалы оценки Хорвица — Томпсона
.venv\Scripts\python.exe scripts/review2.py bootstrap-calibration --register   # Задача 8: калибровка бутстрепа, нулевые группы, мощность П1 (≈ 1 ч)
.venv\Scripts\python.exe scripts/review2.py power-p1                           # Задача 8: мощность П1 (печать)
.venv\Scripts\python.exe scripts/review2.py word-integrity-scan --register     # Задача 9: целостность слов во всех экспортах и состояниях (≈ 30 мин)
.venv\Scripts\python.exe scripts/review2.py word-integrity-equivalence --run --register   # Задача 10: прогон эквивалентности из кэша с проверкой в конвейере против прогона кода до правки, состояния хранимых пространств НИР-3 (≈ 10 мин + 15 мин)
.venv\Scripts\python.exe scripts/review2.py mutations --register                       # Задача 18: тесты tests/test_review2_mutants.py против 13 выживших мутаций — на мутанте падают, на коде проходят (≈ 10 с)
.venv\Scripts\python.exe scripts/review2.py answer-relocation --register               # Задача 19: повторный поиск строки ответа (точный и без учёта регистра) против позиции по свидетельству на всех экспортах ALLOW и состояниях (≈ 10 с)
.venv\Scripts\python.exe scripts/review2.py eda-baseline --build --run --packet   # Задача 20: набор EDA swap (оба проверщика), прогоны четырёх моделей на GPU, пакет разбора (один раз; ≈ 3 мин)
.venv\Scripts\python.exe scripts/review2.py eda-baseline --register                 # Задача 20: после меток eda_review/reviews.json — чтение разбора и запись eda_baseline
```

**Целостность слов** (Задача 9, `research/method.md` §20, `SECOND_REVIEW.md` §8). Автономный проверщик только на стандартной библиотеке, как `scripts/check_qa_export.py`: W1 — каждое слово нового текста — образ одного целого слова источника по карте символов; W2 — смена регистра только у первой буквы слова; W3 — правок запятых не больше, чем шагов `source_group_move`; W4 — текст изменён; у состояний цепочек — и каждый шаг по восстановленным промежуточным текстам (W0). Код выхода 1 при отказе; печатаются только счётчики и номера строк:

```powershell
.venv\Scripts\python.exe -I -S scripts/check_word_integrity.py outputs/generator/demo.allowed.jsonl
.venv\Scripts\python.exe -m unittest tests.test_check_word_integrity   # девять подделок ревью проходят check_qa_export.py и ловятся
```

С Задачи 10 проверка стоит в конвейере рядом с `check_qa_export.py`: экспорт ALLOW этапа `generate`, проверка экспорта состояния цепочки (`nir3/chain.py::checks`) и ветка P-wide профилей для ходов ALLOW и DEFER (`nir3/profiles.py`); отказ — как у `check_qa_export.py`. Прогон «до правки» для сравнения делается тем же способом на коммите до правки в каталог `outputs/nir4/review2/equivalence_before/` (оба каталога — вне git). Состояние, равное исходнику, проверка отказывает (W4); поиск и минимизация НИР-3 откладывают такие состояния в `to_source` до проверки (`tests.test_nir3_minimize.ToSourceBeforeChecksTest`), а диагностическая прогулка `scripts/nir3_chain.py r2` — нет (`research/NIR4.md` §32.10).

Каждая команда сначала воспроизводит записанные числа протокола (V0, Ц1, Ц6, Ц3, оценки) и останавливается, если они не совпали.

**Минимальные состояния R2 и текущий код** (второе ревью, `SECOND_REVIEW.md` §14; Задача 8). 50 минимальных состояний R2 (9 / 10 / 31 по корпусам `sberquad_val_eval`, `xquad_ru`, `sberquad_train_free`) текущим кодом заново не строятся: патч правила регистра `recase_2026_10_05` (семестр 4) меняет тексты заново выведенных ходов R2, на основном корпусе 8 из 9 отличаются только регистром («Банк» → «банк»). Записи НИР-3 воспроизводятся командой `scripts/nir3_eval.py minimize` только на замороженном коде — теге `nir3-frozen`; утверждение `research/NIR3.md` о повторной сборке относится к нему.

**Предупреждение transformers «fix_mistral_regex» ложное** (второе ревью, `SECOND_REVIEW.md` §14; проверено по коду transformers 5.17.0, `tokenization_utils_tokenizers.py::_patch_mistral_regex`). При загрузке токенизаторов `deepset/xlm-roberta-large-squad2`, `mrm8488/…-tydiqa-goldp`, `deepset/xlm-roberta-base-squad2`, `microsoft/mdeberta-v3-base` в журнале появляется «incorrect regex pattern … fix_mistral_regex». В их `config.json` нет поля `transformers_version`, и transformers не может исключить, что это токенизатор Mistral. Флаг `fix_mistral_regex` не передаётся, поэтому transformers только пишет предупреждение и токенизатор не меняет. Ответы моделей и записи от него не зависят; передавать `fix_mistral_regex=True` не нужно.

## Доработка комплекса (13.10.2026)

План — `PLAN_NIR4_FINISH.md`; решения и числа — `research/NIR4.md` §33. Записи — `scripts/review2.py … --series "Доработка комплекса" --task "Задача N"`.

**Заморозить прошлое, не замораживать новое** (Задача 3а, правило 12 плана; тег `freeze-end`):
- под записями — только прошлое: замороженный код (`revise`), определения `research/method.md` и `research/NIR2.md` (`definitions`), данные и записанные результаты, протоколы, ядро НИР-1, `requirements-lock.txt`, `requirements-qa.txt`, `requirements-web.txt`;
- документы, тесты и новые файлы результатов меняются без записей; число тестов не регистрируется;
- эталон демонстрации `nir4/data/demo_reference.json` не переснимается: демонстрация сравнивается с ним по статусу и выходам этапов, изменённый код этапов — сведение;
- снимок `research/verification.json` не переснимается. Последняя запись `documents` — «Доработка комплекса, Задача 3а».

```powershell
.venv\Scripts\python.exe scripts/review2.py revise --path nir4/jobs.py --task "Задача 4" --series "Доработка комплекса" --reason ПРИЧИНА
.venv\Scripts\python.exe scripts/review2.py definitions --task "Задача 6" --series "Доработка комплекса" --reason ПРИЧИНА
.venv\Scripts\python.exe -m unittest tests.test_nir4_snapshot                 # прошлое как в снимке; документы, тесты и новые результаты не сверяются (FrozenPastTest)
.venv\Scripts\python.exe -m unittest tests.test_nir4_install_check.ReferenceTest   # демонстрация даёт выходы эталона (нужна модель UDPipe)
```

**Запуск на чужой машине** (Задача 5, `THIRD_REVIEW.md`, находка 2). Демонстрация без GPU ставится из `requirements-demo.txt` (README, «Как запустить»). `doctor` проверяет окружение и печатает команды для PowerShell и POSIX; тесты — `tests.test_nir4_doctor`. Долгие команды разработчика, убранные из «Быстрого старта» README: проверка установки в новом окружении (≈ 20 мин) и снимок проверки (≈ 25 мин; с Задачи 3а не переснимается — правило 12):

```powershell
.venv\Scripts\python.exe scripts/nir4.py doctor --download-udpipe
.venv\Scripts\python.exe -m unittest tests.test_nir4_doctor
.venv\Scripts\python.exe scripts/nir4_install_check.py check
.venv\Scripts\python.exe scripts/nir4_snapshot.py write
```

**Уточнения выводов и ход вдали от ответа** (задачи 6–7, `THIRD_REVIEW.md`, находки 11–14; определения (с)–(ф) `research/second_review_definitions.md` записаны коммитами до счёта). Только сохранённые записи и кэш предсказаний, модели не вызываются; результаты — `outputs/nir4/finish/`:

```powershell
.venv\Scripts\python.exe scripts/review2.py p1-power-nested         # (с) мощность П1 при вложенных совокупностях (≈ 30 мин, симуляция)
.venv\Scripts\python.exe scripts/review2.py b2-common               # (т) В2′ и В2 на общих вопросах
.venv\Scripts\python.exe scripts/review2.py false-alarms-per-test   # (у) ложные тревоги В3/В5 по различным тестам
.venv\Scripts\python.exe scripts/review2.py w5-scan                 # правило W5 на всех экспортах и состояниях (≈ 30 мин)
.venv\Scripts\python.exe scripts/review2.py w5-equivalence          # прогон эквивалентности кодом с W5 из кэша (≈ 12 мин)
.venv\Scripts\python.exe scripts/review2.py glue-scan               # стражи §32.12 со склейкой предложений (≈ 1 мин)
.venv\Scripts\python.exe scripts/review2.py distant-moves           # (ф) ход вдали от ответа, кэш НИР-3 (≈ 4 мин)
.venv\Scripts\python.exe scripts/review2.py finish-mutations        # тесты против 7 выживших мутантов (≈ 1 мин)
.venv\Scripts\python.exe -m unittest tests.test_nir4_finish tests.test_nir4_glue tests.test_check_word_integrity
```

Сборка EDA второго ревью вызывает проверщик целостности слов с `--without-w5` — как в её протоколе (решение пользователя 14.10.2026).
