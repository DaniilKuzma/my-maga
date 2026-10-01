# Система тестирования QA-моделей (НИР-2)

Программа проверяет, как готовые extractive-QA-модели отвечают на структурные перестановки русских текстов. Тесты строит генератор НИР-1 (`GENERATOR.md`). Модели прогоняются на GPU с кэшем и продолжением, нарушения считаются по заранее заданным определениям. Определения, данные, модели и решения описаны в `research/NIR2.md`, метод генератора — в `research/method.md`. Этот файл — инструкция: установка, команды, форматы, продолжение.

## Установка

Windows, Python 3.12.1, GPU NVIDIA с драйвером для CUDA 13.0 и новее (проверено на RTX 4070 12 ГБ, драйвер 610.62).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install -c requirements-lock.txt -r requirements-qa.txt
.venv\Scripts\python.exe scripts/nir2_models.py cuda        # "available": true
.venv\Scripts\python.exe scripts/nir2_models.py download    # веса моделей в .cache/nir2_models, хеши сверяются с outputs/nir2/models/*/model.json
```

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

## Проверки

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v    # весь набор тестов
.venv\Scripts\python.exe scripts/main_experiment.py verify   # замороженное ядро НИР-1 (тег nir1-frozen + документированные патчи Задачи 9а): intact
.venv\Scripts\python.exe scripts/nir2_data.py verify         # данные НИР-2: intact
.venv\Scripts\python.exe scripts/nir2_protocol.py verify --weights   # заморозка главного эксперимента (с весами моделей): intact
.venv\Scripts\python.exe scripts/nir2_protocol.py verify --extension --weights   # заморозка дополнения (с весами, включая mdeberta_ctrl): intact
.venv\Scripts\python.exe scripts/nir2_extension.py verify-data   # данные дополнения: intact
.venv\Scripts\python.exe scripts/nir2_snapshot.py            # всё вместе (главный эксперимент и дополнение) + хеши файлов -> research/verification.json
.venv\Scripts\python.exe scripts/nir2_smoke.py run           # сквозной прогон на train-рангах 1–100, ресурсы
.venv\Scripts\python.exe scripts/nir2_smoke.py pilot         # сверка с пилотом НИР-1 (mbert_squad1)
.venv\Scripts\python.exe scripts/nir2_attachment.py dev      # детекторы привязки на dev-части
```

Кэш предсказаний, веса моделей, `.cache/` и `.venv/` в репозиторий не входят; всё восстанавливается командами выше по закреплённым хешам.
