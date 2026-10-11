# НИР-1: метаморфные тесты для русскоязычных QA-моделей

**НИР-3 завершена 04.10.2026:** поиск критических цепочек преобразований для QA-моделей — раздел «НИР-3» ниже, [research/NIR3.md](research/NIR3.md) («Итоги» — §30), [TESTING.md](TESTING.md).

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
.venv/Scripts/python.exe -X utf8 -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m unittest discover -s tests
```

- Python 3.12, только CPU, без обучения.
- `requirements-lock.txt` — полный закреплённый набор; `requirements-audit.txt` — прямые зависимости.
- Модель UDPipe для режима `--parser-check subtree` лежит в `.cache/udpipe/`. На другой машине загрузите `MODEL_URL` из `nir1/second_parser.py` в путь `DEFAULT_MODEL`; SHA-256 проверяется при открытии. Модель 45,9 МБ, [условия CC BY-NC-SA](https://ufal.mff.cuni.cz/udpipe/1/models).
- Проверка чистой установки — `research/verification.json`, раздел `clean_install`; комплекса семестра 4 — `scripts/nir4_install_check.py check` (новое окружение Python при сохранённых кэшах: веса моделей, выгрузка SberQuAD, кэш разборов и модель UDPipe остаются в `.cache/`, итог записывает, какие из них были (`caches`); на клоне без `.cache/` тесты, которым он нужен, пропускаются), результат — `outputs/nir4/clean_install.json`.
- `-X utf8` обязателен: в файлах зависимостей комментарии по-русски в UTF-8, а pip 23.2.1 без режима UTF-8 читает их в кодировке локали Windows (cp1251) и останавливается с `UnicodeDecodeError` (найдено проверкой чистой установки, `scripts/nir4_install_check.py`, Задача 20 семестра 4).
- Замороженное ядро НИР-1 — тег git `nir1-frozen`. После него в НИР-2 (Задача 9а) исправлены две краевые ошибки ядра (`load_checkpoints` при строке `null`, `jsonl_lines` при U+2028 внутри JSON-строки); патчи записаны в `post_freeze_patches` манифеста главного эксперимента, `main_experiment.py verify` их принимает, демонстрации и ранги 1–100 перегенерированы без изменений записей (`scripts/nir2_patch.py`).
- Пилот с QA-моделью (З30–З32) требует torch (CPU) и transformers. Они ставятся отдельно и не меняют основное окружение: `.venv/Scripts/python.exe -X utf8 -m pip install -c requirements-lock.txt -r requirements-qa.txt`. Модель загружается командой `python scripts/qa_pilot.py model` (709 МБ, в `.cache/qa_model/`). Без этих пакетов тесты с моделью пропускаются.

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
python scripts/main_experiment.py verify --canary      # отвечает «canary decisions differ»: записанное следствие патча регистра (research/NIR4.md §12)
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
| В4. Наиболее частый тип ошибки модели | описательно | по моделям на SberQuAD eval тип не показан ни у одной: у `mbert_squad1`, `mbert_tydiqa`, `mdeberta_squad2` данных недостаточно (13–19 нарушений), у `xlmr_large_squad2` различие не показано; в сумме чаще всего сдвиг границы: 55 из 80; правила большинства для В4 протокол не задаёт (`research/NIR4.md` §31.9) |
| В5. Больше ли ложных тревог в DEFER, чем в ALLOW | подтверждено (SberQuAD eval) | 0,30 [0,13; 0,46] |
| В6. Есть ли тесты, ломающие несколько моделей | подтверждено | 32 исправных трудных теста передаются в НИР-3 |

Смысловые оценки — ассистента (`independent: false`). ALLOW — не гарантия смысла. Контексты SberQuAD validation есть в train: для моделей, дообученных на SberQuAD, незнакомы только вопросы.

Дополнение (01.10.2026, `research/NIR2.md` §29). Корпус E — 3992 свободных контекста train SberQuAD (21 042 вопроса), на нём четыре модели без SberQuAD. Контрольная модель `mdeberta_ctrl` дообучена на SberQuAD train с известным разбиением.

| Вопрос (дополнение) | Вердикт | Число |
|---|---|---|
| В1 на E | не подтверждено | ни одна разность семейств и позиций не у 3 из 4 моделей |
| В2′. Контрольная модель против `mdeberta_squad2` | подтверждено (SberQuAD eval) | −0,020 [−0,040; −0,001]; на XQuAD не показано |
| В3 на E. ALLOW против B | подтверждено | 0,086 против 0,826 |
| В4 на E | описательно | `boundary_shift` — самый частый тип у 3 из 4 моделей; правила большинства для В4 протокол не задаёт, вывод — по каждой модели (`research/NIR4.md` §31.9) |
| В5 на E | подтверждено | 0,117 [0,037; 0,202] |
| В6 на E | подтверждено | в НИР-3 всего передаются 74 исправных трудных теста (eval, XQuAD, E) |

Ограничение, найденное в дополнении: при длинном контексте установленная `tokenizers` 0.23.2 даёт не больше одного окна, и адаптер видит примерно первые 384 токена. Ответ оказывается за пределами окон у ≤ 0,3 % вопросов SberQuAD и ≤ 1,4 % вопросов XQuAD. Исправление — первая техническая задача НИР-3.

## НИР-3: поиск критических цепочек преобразований (PLAN_NIR3.md)

Состояние на 04.10.2026: задачи 1–23 и 14а–14г выполнены. Задача 22 — абляция вне замороженного набора.

**Что исследовалось.** Цепочка — последовательность допущенных перестановок в предложениях контекста. Каждое состояние цепочки несёт составной сертификат и проходит прежний проверщик НИР-1. Исследование задавало два вопроса:
- находят ли цепочки нарушения QA-моделей там, где одиночных ходов не хватает;
- какой ценой и с какой долей ложных тревог.

Найденные нарушения минимизируются (ddmin с повторной сертификацией). Цепочка длины ≥ 2, у которой ни одна собственная подцепочка не нарушает модель, называется взаимодействующей.

**Документы:**
- [research/NIR3.md](research/NIR3.md) — контракты, решения, результаты по задачам. «Итоги» — §30, устойчивость по семени — §31, «Что дальше» — §32.
- [research/nir3_protocol.md](research/nir3_protocol.md) — протокол, записан до прогонов. [research/nir3_manifest.json](research/nir3_manifest.json) — заморозка и `addenda`: ревизии кода, прогоны, решения пользователя, исправления.
- [research/method.md](research/method.md) §16 — метод цепочек. [research/related_work_chains.md](research/related_work_chains.md) — аналоги и вердикт по кандидатам на вклад.
- [TESTING.md](TESTING.md) — команды и форматы. [research/PROGRESS_REPORT.md](research/PROGRESS_REPORT.md) — ход работ и «Итог НИР-3».

Нужен тот же GPU и пакеты, что для НИР-2. Сжатый кэш разборов требует не меньше 20 ГБ свободного места. Конвейер главного эксперимента (шаги продолжаются после остановки):

```powershell
python scripts/nir3_protocol.py verify         # заморозка протокола, кода, моделей, данных: intact
python scripts/nir3_eval.py spaces             # пространства S(4) всех вопросов без моделей
python scripts/nir3_eval.py build              # хранимые пространства
python scripts/nir3_eval.py runs               # стратегии S0–S4 в шести сочетаниях режима и профиля (GPU)
python scripts/nir3_eval.py minimize           # минимизация всех нарушений (GPU)
python scripts/nir3_eval.py transfer           # минимальные состояния у всех моделей (GPU)
python scripts/nir3_eval.py analysis           # Ц1, Ц2, Ц4 (автоматически), Ц5, Ц6
python scripts/nir3_eval.py packet             # пакет разбора минимальных цепочек
python scripts/nir3_eval.py review             # Ц3 и подтверждение Ц4 по меткам
python scripts/nir3_eval.py conclusions        # исчерпание бюджета, стоимость, подтверждённые цепочки
python scripts/nir3_ctrl_seeds.py read         # Задача 22: Ц1 и Ц2 у копий контрольной модели
python scripts/nir3_eval.py handoff            # регрессионный набор правила регистра для семестра 4
python scripts/nir3_snapshot.py                # тесты, шесть проверок и хеши -> research/verification.json (с 07.10.2026 снимок НИР-3 — в истории)
```

**Главные результаты.** Основной корпус — SberQuAD validation (eval-часть), перенос проверяется на XQuAD ru и E_A. Всего 14 757 вопросов, пять моделей на корпус, глубина 4. Основное чтение — R1 / P-base, второе — R2 / P-wide.

| Вопрос | Вердикт | Число |
|---|---|---|
| Ц1. Находят ли цепочки больше нарушений, чем одиночные ходы (B = 16) | не подтверждено (R1 / P-base); подтверждено (R2 / P-wide) | 0 … +0,012 и +0,006 … +0,016. Во втором чтении у 13 из 46 вопросов выигрыша все цепочки — ложные тревоги |
| Ц2. Лучше ли направленные стратегии S3, S4 случайной S1 (B = 8) | не подтверждено² | разности от −0,004 до +0,017, ни одна не показана: S4 − S1 в R2 / P-wide — от −0,004 до +0,007 (`research/NIR3.md` §30.1), +0,017 — S3 − S1 у `xlmr_large_squad2` в R1 / P-base, интервал [0; 0,043] |
| Ц3. Больше ли ложных тревог у цепочек длины ≥ 2 | подтверждено | 0,318 против 0,119; P-wide и шаг DEFER — выше, P-strict — ниже |
| Ц4. Есть ли взаимодействующие цепочки, подтверждённые разбором | подтверждено¹ | 170 у всех моделей |
| Ц5. Сокращают ли допуск и канонизация пространство | подтверждено | допуск — в 319–710 раз, канонизация — ещё в 8–10 раз (R1 / P-base) |
| Ц6. Переносятся ли минимальные цепочки на другие модели | подтверждено | 0,08–0,24 против базовой доли 0,007–0,027 |

¹ Уточнение семестра 4 ([research/NIR4.md](research/NIR4.md) §18): после полного вывода собственных подцепочек R2 по текущему состоянию 27 размеченных «исправна» взаимодействующих цепочек оказались одношаговыми — у них нарушает и одиночный ход, который правило НИР-3 не выводило. Исправных взаимодействующих цепочек с полной проверкой подцепочек на 420 сравнимых — 201 (в НИР-3 — 170). Вердикт Ц4 не пересматривается, `research/NIR3.md` не правится.

² Уточнение по ревью ([research/NIR4.md](research/NIR4.md) §31.10): S3 и S4 сначала запрашивают весь слой глубины 1, и при B = 8 на направленный выбор у них остаётся в среднем 2,1–2,7 запроса (у 16–25 % вопросов — ни одного). Поэтому записи S3 и S4 совпадают у 72–91 % вопросов «пространство больше бюджета», а две проверки протокола почти одна: на основном корпусе разности S4 − S1 и S3 − S1 совпадают у 5 из 5 моделей в R2 / P-wide и у 4 из 5 в R1 / P-base. Вывод «направленные стратегии не лучше случайной» относится к этому бюджету; при B = 16 записи совпадают у 38–65 % вопросов. Вердикт Ц2 не пересматривается.

- **Подтверждённых разбором критических цепочек** — 517 в выборке (оценка на все 2031 различные минимальные цепочки — около 1498).
- **Стоимость** — 5 225 499 логических запросов и 900 572 вызова моделей; машинное время прогонов — 7 ч 18 мин.
- **Устойчивость к семени.** Две копии контрольной модели с другими семенами (Задача 22) дают те же вердикты Ц1 и Ц2 по моделям.
- **Главный устранимый источник ложных тревог — правило регистра ядра НИР-1** (`recase`): ошибка регистра есть в 41 из 198 новых дефектных меток разбора, в 29 из них она единственная. Правка передаётся в семестр 4 с регрессионным набором `outputs/nir3/recase_regression.json`.

Смысловые оценки (разбор) — ассистента (`independent: false`), слепой проверки нет.

## Семестр 4: программный комплекс (PLAN_NIR4.md)

Состояние на 07.10.2026: задачи 1–25 выполнены, программная часть семестра завершена. С 08.10.2026 идут исправления по независимому ревью (`REVIEW.md`, план `PLAN_REVIEW_FIXES.md`, решения и числа — `research/NIR4.md` §31): на 11.10.2026 план исправлений выполнен целиком (задачи 1–24): снимок `research/verification.json` переснят в его конце, чистая установка — `outputs/nir4/handover/clean_install_review.json`; записанные вердикты НИР-2, НИР-3 и семестра 4 не изменились. Находки ревью — [REVIEW.md](REVIEW.md), сводка «находка → задачи → коммиты → статус» и что не исправлялось — [REVIEW_FIXES.md](REVIEW_FIXES.md).

Генератор НИР-1, система тестирования НИР-2 и поиск цепочек НИР-3 собраны в одну программу с одним файлом настроек. Работать с ней можно через командную строку или через локальный веб-интерфейс; оба вызывают один программный слой `nir4/`.

**Документы:**
- [docs/user_guide.md](docs/user_guide.md) — установка, запуск интерфейса, первый прогон, чтение результатов, разметка (клавиши), выгрузка;
- [docs/architecture.md](docs/architecture.md) — слои, модули и их контракты, потоки данных, где лежат результаты, заморозка и патчи;
- [docs/cli.md](docs/cli.md) — все команды `scripts/nir4.py` с примерами;
- [research/NIR4.md](research/NIR4.md) — контракты (§4), решения и измерения по задачам; [PLAN_NIR4.md](PLAN_NIR4.md) — план; [TESTING.md](TESTING.md) — команды проверки и руководство по запуску интерфейса.

**Быстрый старт** (подставная модель на демонстрационном корпусе, без GPU):

```powershell
.venv\Scripts\python.exe -m nir4.web                                      # интерфейс: http://127.0.0.1:8000/
.venv\Scripts\python.exe scripts/nir4.py run nir4/data/demo_settings.json   # тот же прогон из командной строки
.venv\Scripts\python.exe scripts/nir4.py checks                            # шесть проверок НИР-1–3, тест снимка и сверка протокола семестра 4
.venv\Scripts\python.exe scripts/nir4_install_check.py check               # новое окружение Python при сохранённых кэшах и сверка
.venv\Scripts\python.exe scripts/nir4_snapshot.py write                     # снимок проверки -> research/verification.json (≈ 25 мин)
```

**Что сделано:**
- конвейер `generate → test → search → minimize → packet → read → report` с манифестами этапов, контрольными точками и продолжением; на нетронутом ядре он воспроизвёл записи НИР-2 и НИР-3 — байт в байт без полей хешей кода (`NIR4.md` §10);
- правило регистра ядра НИР-1 исправлено документированным патчем `recase_2026_10_05`, зарегистрированным в манифестах НИР-1–3: исправлено 23 из 41 дефекта регистра, 697 из 707 состояний без изменений (§12);
- три детектора риска для крупнейших классов брака разбора НИР-3 по правилу, записанному до приёмки, не приняты (доля дефектных среди помеченных ниже 0,5), остались опцией `generator.guards`; профиль по умолчанию — P-strict (§17);
- минимизация с повторным выводом подцепочек R2 (§18; уточнение к Ц4 — в сноске к таблице НИР-3 выше);
- локальный веб-интерфейс: очередь задач, «Прогоны», «Результаты», «Разбор», «Целостность» (§19–23);
- проверка установки — новое окружение Python при сохранённых кэшах `.cache/` (§24);
- проверка комплекса по замороженному протоколу на новой модели `xlmr_base_squad2` (`deepset/xlm-roberta-base-squad2`), четыре прогона через веб-интерфейс и разбор 77 минимальных цепочек (§26–28):
  - П4 — подтверждено: прогон через интерфейс и его двойник командной строки дали одни записи пяти этапов;
  - П1 — не подтверждено: доля ложных тревог у P-strict 0,152, у P-base 0,227, разность −0,076 [−0,188; 0,009];
  - описательно: фильтр детекторов убрал бы 9 из 33 цепочек P-strict; ложных тревог на 100 вопросов — 0,116 (P-strict) и 0,231 (P-base);
- итоги семестра и уточнения к НИР-3 (регистр, полный вывод подцепочек R2 и Ц4) — `research/NIR4.md` §29; передача — снимок `research/verification.json` и исправление проверки карты (§30).

Веб-интерфейс, очередь, конвейер и патч новизной не являются. Научная часть семестра — проверка комплекса по замороженному протоколу на новой модели (блок 7 плана). Смысловые оценки ассистента — `independent: false`.

## Где что находится

- `nir4/` — программный комплекс семестра 4 (`docs/architecture.md`):
  - `settings.py` — схема файла настроек; `registry.py` — модели, корпуса, допуск, подставная модель;
  - `pipeline.py` — этапы конвейера, манифесты, продолжение; `minimize.py` — повторный вывод подцепочек R2;
  - `detectors/` — детекторы риска (опция `generator.guards`);
  - `review.py`, `reading.py`, `report.py` — пакет и метки разбора, чтение, отчёт; `reveals.py` — журнал раскрытий текстов;
  - `jobs.py` — очередь задач; `checks.py` — проверки целостности;
  - `web/` — веб-интерфейс; `data/` — демонстрационный корпус, его настройки и эталон прогона.
- `scripts/nir4.py` — командная строка комплекса; `scripts/nir4_*.py` — проверка установки и скрипты задач семестра. `outputs/nir4/` — результаты семестра 4: прогоны (`runs/`), эквивалентность, регрессия правила регистра (`recase/`), детекторы, минимизация, `clean_install.json`, протокол проверки комплекса (`eval/`), проверка установки Задачи 25 (`handover/`); `docs/` — документация комплекса.

- `nir3/` — движок НИР-3:
  - `adapter.py` — собственная нарезка окон;
  - `moves.py` — ходы по всем предложениям;
  - `chain.py` — состояние цепочки и составной сертификат;
  - `profiles.py` — профили P-strict / P-base / P-wide;
  - `signal.py`, `oracle.py` — сигнал модели и учёт запросов;
  - `search.py` — пространство и стратегии S0–S4;
  - `minimize.py` — минимизация и классы цепочек;
  - `reading.py` — правила чтения протокола;
  - `parse_cache.py` — сжатый кэш разборов;
  - `context_moves.py` — `sentence_swap` (опция вне эксперимента).
- `scripts/nir3_*.py` — CLI НИР-3. `outputs/nir3/` — результаты НИР-3: `eval/` — главный эксперимент и разбор, `ctrl_seeds/` — копии контрольной модели.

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
- `research/` — контекст, метод, обзор аналогов, протоколы, манифесты и оценки, отчёт о ходе, `verification.json`. Для НИР-2 — `NIR2.md`, `nir2_protocol.md`, `nir2_manifest.json`. Для НИР-3 — `NIR3.md`, `nir3_protocol.md`, `nir3_manifest.json`, `related_work_chains.md`.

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
