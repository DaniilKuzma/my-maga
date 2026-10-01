# НИР-1: метаморфные тесты для русскоязычных QA-моделей

**НИР-2 завершена 29.09.2026:** система тестирования QA-моделей и главный эксперимент с моделями — раздел «НИР-2» ниже, [research/NIR2.md](research/NIR2.md), [TESTING.md](TESTING.md).

**Состояние НИР-1 на 24.09.2026.**
- Фаза A (программа, метод, главный эксперимент) и фаза A+ (три эксперимента, измеряющие признаки новизны) завершены. До конца НИР-1 осталось около 14%.
- Фаза B: тезисы и отчёт.
- Формулировка научного вклада с измеренными признаками — [research/CONTEXT.md](research/CONTEXT.md), раздел «Научный вклад», подраздел «Итог фазы A+».
- Главный эксперимент — [research/main_experiment_protocol.md](research/main_experiment_protocol.md), итоги — CONTEXT.md, раздел «Итоги главного эксперимента».
- Все смысловые оценки — ассистента (`independent: false`), независимой проверки нет.
- ALLOW означает прохождение правил и сертификата переноса разметки, а не гарантию смысла.

Метод описан в [research/method.md](research/method.md), программа — в [GENERATOR.md](GENERATOR.md), ход работы — в [research/PROGRESS_REPORT.md](research/PROGRESS_REPORT.md).

## Установка и проверка

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m unittest discover -s tests
```

- Python 3.12, только CPU, без обучения.
- `requirements-lock.txt` — полный закреплённый набор; `requirements-audit.txt` — прямые зависимости.
- Модель UDPipe для режима `--parser-check subtree` лежит в `.cache/udpipe/`. На другой машине загрузите `MODEL_URL` из `nir1/second_parser.py` в путь `DEFAULT_MODEL`; SHA-256 проверяется при открытии. Модель 45,9 МБ, [условия CC BY-NC-SA](https://ufal.mff.cuni.cz/udpipe/1/models).
- Проверка чистой установки — `research/verification.json`, раздел `clean_install`.
- Замороженное ядро НИР-1 — тег git `nir1-frozen`. После него в НИР-2 (Задача 9а) исправлены две краевые ошибки ядра (`load_checkpoints` при строке `null`, `jsonl_lines` при U+2028 внутри JSON-строки); патчи записаны в `post_freeze_patches` манифеста главного эксперимента, `main_experiment.py verify` их принимает, демонстрации и ранги 1–100 перегенерированы без изменений записей (`scripts/nir2_patch.py`).
- Пилот с QA-моделью (З30–З32) требует torch (CPU) и transformers. Они ставятся отдельно и не меняют основное окружение: `.venv/Scripts/python.exe -m pip install -c requirements-lock.txt -r requirements-qa.txt`. Модель загружается командой `python scripts/qa_pilot.py model` (709 МБ, в `.cache/qa_model/`). Без этих пакетов тесты с моделью пропускаются.

## Генератор

```powershell
python scripts/generate_qa.py data/generator_demo.jsonl --output outputs/my_demo/run.jsonl --source-reviews research/sberquad_reviews.json research/admissibility_reviews.json
python -I -S scripts/check_qa_export.py outputs/my_demo/run.allowed.jsonl
```

Вход — JSONL (один QA или группа `context/qas`) либо SQuAD JSON (`--input-format squad`). Выход:
- `run.jsonl` — все решения ALLOW / DEFER / REJECT с кодами причин;
- `run.allowed.jsonl` — экспорт `qa_handoff` с картой символов (сертификатом);
- шаблон оценок, сводка, манифест, контрольные точки.

`check_qa_export.py` — отдельный проверщик сертификатов на стандартной библиотеке Python. Он проверяет перенос разметки, а не смысл.

Поведение по умолчанию прежнее: две семьи и один кандидат на семью. Всё новое включается флагами:

| Флаг | Значения | Что делает |
|---|---|---|
| `--candidates` | `first` / `all` | один кандидат на семью или все перемещаемые группы (З7) |
| `--positions` | `start` / `clause` | исходные позиции или ещё начало клаузы и позиции у блока сказуемого (З8) |
| `--families` | список | `time_group_move`, `argument_group_move` (по умолчанию), `source_group_move`, `place_group_move`, `adverbial_clause_swap` (З9–З11) |
| `--casing` | `strict` / `lexicon` | словарная проверка регистра первого слова (З12а), экспериментальная |
| `--parser-check` | `none` / `subtree` | согласие состава группы с UDPipe |
| `--parse-cache DIR` | путь | постоянный кэш разборов, на результат не влияет (З14) |
| `--time-budget`, `--max-memory` | секунды, МБ | мягкая остановка между записями, продолжение через `--resume` (З15) |
| `--locality` | `none` / `boundary` | только `scripts/generate_ext.py`: запрет вставки внутрь чужой составляющей (З28), опция |

`scripts/generate_ext.py` принимает те же аргументы, что `generate_qa.py`, и добавляет опции, появившиеся после заморозки главного эксперимента. Замороженные файлы при этом не меняются. При `--locality none` его выход побайтно совпадает с `generate_qa.py`.

Пример: все пять семей, все кандидаты и позиции внутри клаузы:

```powershell
python scripts/generate_qa.py data/extended_demo.jsonl --output outputs/my_extended/run.jsonl --candidates all --positions clause --families time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap
```

Готовые демонстрации в `outputs/generator/`:
- `demo.*` — режим по умолчанию;
- `checked_demo.*` — с `--parser-check subtree`;
- `annotations_demo.*` — несколько вопросов и ответов;
- `extended_demo.*` — все семьи и режимы, 36 исходников, 31 ALLOW.

`checked_demo` повторяется командой, в которой, как и в исходном запуске, указаны оценки источников:

```powershell
python scripts/generate_qa.py data/generator_demo.jsonl --output outputs/my_checked/run.jsonl --parser-check subtree --source-reviews research/sberquad_reviews.json research/admissibility_reviews.json
```

Проверено 24.09.2026: записи, сводка и экспорт совпадают с сохранёнными. Отличаются только хеши изменившегося с тех пор кода и версия Python в манифесте.

## Главный эксперимент (З16–З25)

Протокол и заморозка сделаны до получения данных. Пять методов:
- M0 — по умолчанию;
- M1 — `all` + `clause`;
- M2 — M1 и пять семей;
- M2+S — M2 с проверкой вторым парсером;
- M2+L — M2 со словарной проверкой регистра.

Корпуса:
- SberQuAD, ранги 501–1500: 1000 контекстов, 4975 вопросов;
- русская часть XQuAD: 240 абзацев, 1190 вопросов.

```powershell
python scripts/main_experiment.py verify --canary      # код, окружение, модели, протокол не изменились
python scripts/main_experiment.py data                 # подготовка входов (один раз, уже выполнена)
python scripts/main_experiment.py run sberquad --task З18
python scripts/main_experiment.py summary              # outputs/main_experiment/summary.json
python scripts/main_experiment.py reviewed             # outputs/main_experiment/review_summary.json
```

Отбор для смысловой оценки — `scripts/review_selection.py` (заморожен). Пакет независимой проверки — `scripts/prepare_blind_review.py` → `outputs/blind_review/packet.md`; подсчёт согласия по заполненной форме — `scripts/ingest_blind_review.py`. Форма не заполнена.

Главные результаты (подробно — CONTEXT.md):

| | SberQuAD | XQuAD |
|---|---|---|
| Нарушений сертификата среди ALLOW | 0 из 4133 | 0 из 1871 |
| Контекстов с ≥1 ALLOW, M0 → M2 | 22,6% → 36,7% | 37,1% → 53,8% |
| Доля пригодных среди ALLOW, M0 / M2 (оценка ассистента) | 0,80 / 0,84 | 0,89 / 0,82 |
| Пригодных среди отложенных / отклонённых | 0,60 / 0,08 | 0,64 / 0,20 |

Основной источник ошибок допущенных тестов — неверная привязка перенесённой группы: вынос из придаточного или однородного ряда, разрыв даты.

## Эксперименты фазы A+ (З27–З32)

Протоколы записаны до прогонов. Каждый результат воспроизводится одной командой, сводки — побайтно.

```powershell
python scripts/mutation_checker.py                        # З27: outputs/mutation/summary.json
python scripts/locality_experiment.py development         # З28: ранги 1–500, outputs/locality/development.json
python scripts/locality_experiment.py summary             # З29: outputs/locality/summary.json
python scripts/qa_pilot.py originals                      # З30: ответы модели на исходниках (около 28 мин CPU)
python scripts/qa_pilot.py tests                          # З31: ответы на тестах трёх классов (около 20 мин)
python scripts/qa_pilot.py summary                        # З31: outputs/qa_pilot/summary.json
python scripts/qa_pilot.py review-summary                 # З32: outputs/qa_pilot/review/summary.json
```

Однократные шаги, которые уже выполнены и повторно отказываются перезаписывать результат: `locality_experiment.py data | fresh | select`, `qa_pilot.py model | review-packet`.

| Эксперимент | Протокол | Главный результат |
|---|---|---|
| Мутации проверщика (признак B) | `research/mutation_protocol.md` | Проверщик поймал 17 329 из 17 329 мутированных записей. Проверка текста ответа по координатам не видит 4 типа дефектов из 14 применимых |
| Условие локальности (признак A) | `research/locality_protocol.md` | На свежих рангах 1501–2000 убраны 6 из 555 ALLOW, все непригодны; охват −0,2 п. п. Снижение брака не доказано, условие — опция |
| Пилот с QA-моделью (признак C) | `research/qa_pilot_protocol.md` | Ложные тревоги среди расхождений: ALLOW 0,12, DEFER 0,24, REJECT 0,86; на 100 тестов — 0,6 против 10,8. Польза DEFER не показана |

## НИР-2: система тестирования и устойчивость QA-моделей (PLAN_NIR2.md)

Состояние на 01.10.2026: задачи 1–19 выполнены, включая необязательные 17–18 (NER). Выполнено дополнение (блок 6, задачи 20–24): расширенная выборка и контрольная модель. Вердикты главного эксперимента не пересматривались.
- [research/NIR2.md](research/NIR2.md) — контракты, определения, данные, модели, результаты по задачам; «Итоги» — §25.
- [research/nir2_protocol.md](research/nir2_protocol.md) — протокол главного эксперимента, записан до данных. [research/nir2_manifest.json](research/nir2_manifest.json) — заморозка и `addenda`: ревизии кода, прогоны, дополнения.
- [research/nir2_extension_protocol.md](research/nir2_extension_protocol.md) — протокол дополнения, записан до данных. [research/nir2_extension_manifest.json](research/nir2_extension_manifest.json) — его заморозка и `addenda`. Итоги дополнения — `research/NIR2.md` §29.5.
- [TESTING.md](TESTING.md) — установка, команды, форматы, продолжение.
- [research/PROGRESS_REPORT.md](research/PROGRESS_REPORT.md) — ход работ и «Итог НИР-2».

Для НИР-2 нужен GPU NVIDIA с драйвером CUDA 13 и пакеты `requirements-qa.txt` (torch 2.14.0+cu130). Веса моделей загружает `python scripts/nir2_models.py download`. Каждый шаг ниже воспроизводится, готовые шаги не повторяются:

```powershell
python scripts/nir2_data.py build              # данные: SberQuAD validation (dev / eval), XQuAD ru
python scripts/nir2_protocol.py verify         # заморозка протокола, кода, моделей, данных: intact
python scripts/nir2_eval.py suites             # наборы S2 и S3 (слои D и B) на обоих корпусах
python scripts/nir2_eval.py sources            # модели на исходных вопросах (GPU)
python scripts/nir2_eval.py runs               # модели на наборах (GPU)
python scripts/nir2_eval.py analysis           # В1, В2, В4, В6; трудные тесты
python scripts/nir2_eval.py packet             # пакет разбора нарушений
python scripts/nir2_eval.py review             # В3, В5 по меткам разбора
python scripts/nir2_eval.py conclusions        # вердикты В1–В6
python scripts/nir2_ner.py run                 # NER: перенос сущностей генератором (FactRuEval-2016)
python scripts/nir2_ner.py pilot               # NER: пилот модели Natasha
python scripts/nir2_extension.py data          # дополнение: корпус E и данные контрольной модели
python scripts/nir2_train.py train             # дополнение: контрольная модель mdeberta_ctrl (GPU, ≈35 мин)
python scripts/nir2_extension.py suites        # дополнение: набор S2 на корпусе E
python scripts/nir2_extension.py runs          # дополнение: прогоны (GPU)
python scripts/nir2_extension.py analysis      # дополнение: В1, В4, В6 на E, В2′
python scripts/nir2_extension.py packet        # дополнение: пакет разбора
python scripts/nir2_extension.py review        # дополнение: В3, В5 на E
python scripts/nir2_extension.py conclusions   # дополнение: вердикты
python scripts/nir2_extension.py handoff       # общий список исправных трудных тестов, покрытие окнами на E
python scripts/nir2_snapshot.py                # тесты, проверки и хеши -> research/verification.json
```

Главные результаты. Основной корпус — SberQuAD validation (eval-часть), перенос проверяется на XQuAD ru; по четыре модели на корпус.

| Вопрос | Вердикт | Число |
|---|---|---|
| В1. Какие семейства и позиции критичнее | не подтверждено | доля нарушений на S2: 0,033–0,085 (SberQuAD eval), 0,027–0,066 (XQuAD) |
| В2. Зависит ли чувствительность от происхождения модели | не подтверждено | −0,003 [−0,044; 0,036] |
| В3. Снижает ли отбор ALLOW ложные тревоги против «без фильтров» | подтверждено | 0,06 против 0,83 |
| В3. Снижают ли их детекторы привязки | не подтверждено | S3 как фильтр не рекомендуется |
| В4. Наиболее частый тип ошибки модели | данных недостаточно | в сумме чаще всего сдвиг границы: 55 из 80 |
| В5. Больше ли ложных тревог в DEFER, чем в ALLOW | подтверждено (SberQuAD eval) | 0,30 [0,13; 0,46] |
| В6. Есть ли тесты, ломающие несколько моделей | подтверждено | 32 исправных трудных теста передаются в НИР-3 |

Смысловые оценки — ассистента (`independent: false`). ALLOW — не гарантия смысла. Контексты SberQuAD validation есть в train: для моделей, дообученных на SberQuAD, незнакомы только вопросы.

Дополнение (01.10.2026, `research/NIR2.md` §29). Корпус E — 3992 свободных контекста train SberQuAD (21 042 вопроса), на нём четыре модели без SberQuAD. Контрольная модель `mdeberta_ctrl` дообучена на SberQuAD train с известным разбиением.

| Вопрос (дополнение) | Вердикт | Число |
|---|---|---|
| В1 на E | не подтверждено | ни одна разность семейств и позиций не у 3 из 4 моделей |
| В2′. Контрольная модель против `mdeberta_squad2` | подтверждено (SberQuAD eval) | −0,020 [−0,040; −0,001]; на XQuAD не показано |
| В3 на E. ALLOW против B | подтверждено | 0,086 против 0,826 |
| В4 на E | подтверждено | `boundary_shift` — самый частый тип у 3 из 4 моделей |
| В5 на E | подтверждено | 0,117 [0,037; 0,202] |
| В6 на E | подтверждено | в НИР-3 всего передаются 74 исправных трудных теста (eval, XQuAD, E) |

Ограничение, найденное в дополнении: при длинном контексте установленная `tokenizers` 0.23.2 даёт не больше одного окна, и адаптер видит примерно первые 384 токена. Ответ оказывается за пределами окон у ≤ 0,3 % вопросов SberQuAD и ≤ 1,4 % вопросов XQuAD. Исправление — первая техническая задача НИР-3.

## Где что находится

- `nir2/` — система тестирования НИР-2:
  - `data.py` — данные;
  - `models.py` — модели и адаптер ответа;
  - `runner.py` — прогон с кэшем и продолжением;
  - `suite.py` — наборы из журнала генератора;
  - `oracle.py`, `metrics.py` — события, доли, интервалы;
  - `triage.py` — пакеты разбора;
  - `reading.py` — правила чтения протокола;
  - `extension.py`, `extension_reading.py` — данные и правила чтения дополнения;
  - `ner.py` — адаптер NER.
- `nir1/ext/attachment.py` — детекторы привязки (набор S3, `generate_ext.py --attachment-guards tree`).
- `scripts/nir2_*.py` — CLI НИР-2.
- `outputs/nir2/` — результаты НИР-2:
  - `eval/` — главный эксперимент;
  - `extension/` — дополнение (корпус E, контрольная модель, прогоны, разбор, вердикты);
  - `ner/` — NER;
  - `smoke/`, `attachment/`, `models/`, `data/`, `patch/` — подготовительные задачи.
- `nir1/` — библиотека генератора:
  - `generator.py` — решения;
  - `candidates.py` — режимы `all` / `clause`;
  - `families.py` — три новые семьи;
  - `casing.py` — словарная проверка регистра;
  - `quality.py` — дополнительные отказы;
  - `inputs.py` — чтение входа;
  - `parse_cache.py` — кэш разборов;
  - `resources.py` — бюджеты;
  - `second_parser.py`, `udpipe_adapter.py` — второй парсер;
  - `ext/locality.py` — условие локальности (после заморозки; CLI `scripts/generate_ext.py`).
- `scripts/` — CLI генератора, проверщик, скрипты экспериментов. `audit_sberquad.py` заморожен.
- `data/`:
  - прежние корпуса рангов 1–150;
  - демонстрации;
  - `diagnostic_cases.json` — D01–D50;
  - входы главного эксперимента `sberquad_main.jsonl` и `xquad_ru.jsonl`;
  - свежие ранги 1501–2000 для проверки локальности — `sberquad_locality.jsonl`;
  - НИР-2: `sberquad_val_dev.jsonl` (разработка) и `sberquad_val_eval.jsonl` (главный эксперимент).
- `outputs/` — результаты. Исторические не переписываются, новые — в новых директориях:
  - `main_experiment/`, `blind_review/`, `resources/` — фаза A;
  - `mutation/`, `locality/`, `qa_pilot/` — фаза A+;
  - остальные — прежние этапы.
- `research/` — контекст, метод, обзор аналогов, протоколы, манифесты и оценки, отчёт о ходе, `verification.json`. Для НИР-2 — `NIR2.md`, `nir2_protocol.md`, `nir2_manifest.json`.

## История исследования до главного эксперимента

Числа в этом разделе относятся ко времени соответствующих этапов (20–23.09.2026), код с тех пор расширялся. Режим по умолчанию сохранён.

- **Ранги 1–250.** Первый набор: 41 из 50 структурно пригодны. Второй: контроль локальной зоны не дал пользы сверх обычных условий. Третий: 5 допусков, предварительно 3 приемлемых и 2 спорных. Четвёртый (`nir1/placement.py`, `outputs/placement/`): новый выбор позиции не показал общего выигрыша. Пятый (`nir1/quality.py`, `outputs/quality/`): дополнительные отказы выигрыша не дали.
- **Второй парсер** (`outputs/second_parser/`, `outputs/parser_evaluation/`, ранги 251–300): совпадение состава поддерева на этих данных ничего не изменило.
- **Сводка шести блоков** (300 контекстов): `python scripts/summarize_evidence.py` → `outputs/evidence/summary.json`.
- **Проверка на рангах 301–500** (`outputs/confirmation/`, `python scripts/confirm_parsers.py report`). Допуски Natasha 15 пригодных / 7 спорных / 1 дефектный; с проверкой состава 15 / 5 / 0; с внешней связью 12 / 3 / 0; UDPipe 17 / 3 / 1.

Воспроизведение прежних аудитов:

```powershell
python scripts/audit_sberquad.py --offline --report .cache/audit.md
python scripts/validate_admissibility.py --report .cache/comparison.md
python scripts/evaluate_generator.py
python scripts/evaluate_parsers.py --summary-only --reviews outputs/parser_evaluation/reviews.json
```

Старый запуск генератора после изменения кода не продолжается: для нового запуска нужен другой путь результата.
