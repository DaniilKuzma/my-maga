# Командная строка комплекса

Все команды запускаются из корня проекта интерпретатором `.venv\Scripts\python.exe` на Windows или `.venv/bin/python` на Linux и macOS (ниже — `python`). Командная строка и веб-интерфейс вызывают один программный слой: прогон, поставленный в интерфейсе, — это та же команда `scripts/nir4.py run`, запущенная очередью. Устройство — `docs/architecture.md`, работа через интерфейс — `docs/user_guide.md`.

## `scripts/nir4.py`

`<run>` — каталог прогона (по умолчанию `outputs/nir4/runs/<имя>`) или его файл настроек. У каждой команды есть `--root КАТАЛОГ`: корень, относительно которого лежат пути прогона, включая кэш предсказаний (по умолчанию — проект; очередь и тесты дают другой; относительный путь отсчитывается от текущего каталога). Печатаются только счётчики, тексты корпусов — никогда.

### `run` — прогон по файлу настроек

```powershell
python scripts/nir4.py run nir4/data/demo_settings.json
python scripts/nir4.py run settings.json --until test
python scripts/nir4.py run settings.json --min-free-vram 4096
python scripts/nir4.py run nir4/data/demo_settings.json --root $env:TEMP\nir4-demo
```

Этапы по порядку: `generate`, `test`, `search`, `minimize`, `packet`, `read`, `report`; `--until` — последний этап (по умолчанию `report`). Завершённый этап с теми же настройками, входами и кодом не повторяется, прерванный продолжается с контрольной точки, изменившийся отказывает (новый прогон — в новый каталог). Перед загрузкой модели на GPU проверяется, что свободно не меньше `--min-free-vram` МиБ (по умолчанию 3072); перед каждым этапом — что на диске не меньше `min_free_disk_gb` ГБ. `--job ID` печатает в журнал задачу очереди, которая запустила прогон (его ставит очередь).

### `resume` — продолжить прогон

```powershell
python scripts/nir4.py resume outputs/nir4/runs/demo
python scripts/nir4.py resume outputs/nir4/runs/demo --until read
```

Те же флаги, что у `run`; настройки берутся из `settings.json` каталога. После открытия ключа разбора `resume` пересчитывает `read` и `report`.

### `status` — состояние этапов

```powershell
python scripts/nir4.py status outputs/nir4/runs/demo
```

Для каждого этапа — состояние, сделано / всего, секунды.

### `report` — отчёт прогона

```powershell
python scripts/nir4.py report outputs/nir4/runs/demo
```

Пишет `report.json` и `report.md` в каталог прогона (этап `report`).

### `verify` — сверка записей с хешами

```powershell
python scripts/nir4.py verify outputs/nir4/runs/demo
```

Сверяет выходы завершённых этапов с хешами их манифестов и `report.md` с отрисовкой `report.json`; печатает `intact` или список расхождений (код выхода 1). Со второго ревью (Задача 16) ещё три проверки. Входы завершённого этапа, лежащие в каталоге прогона (выходы предыдущих этапов, метки), должны совпадать с файлами сейчас. Завершённый этап после незавершённого — расхождение; пропущенный этап считается сделанным. После открытия ключа `labels.jsonl` должен иметь хеш из `key_opened.json`.

`run`, `resume` и `report` держат блокировку каталога прогона `<run>/run.lock`. Второй процесс на том же прогоне (ещё одна команда или задача очереди) получает отказ с pid первого, а задача очереди ждёт в состоянии «в очереди» с этой причиной.

### `open-key` — открыть ключ разбора

```powershell
python scripts/nir4.py open-key outputs/nir4/runs/demo
```

Только когда у всех элементов пакета есть метка в `packet/labels.jsonl`; после этого — `resume`, чтобы пересчитать чтение и отчёт.

### `passport` — паспорт генератора

```powershell
python scripts/nir4.py passport outputs/nir4/runs/demo-validity
```

Для прогона с полем настроек `validity` (пакет из двух выборок, [docs/user_guide.md](user_guide.md), раздел 5), когда записаны все метки и открыт ключ. Печатает по файлу меток доли пригодных тестов в слоях ALLOW, DEFER и REJECT, долю ошибок на пригодных тестах рядом с обычной и то, кто ставил метки. Это те же таблицы, что в `report.md`; файлов команда не пишет. Если меток не хватает, ключ закрыт или поля `validity` нет, говорит об этом и завершается с кодом 1. Определения — `research/validity.md` §19.

### `model` — своя модель и свой корпус

```powershell
python scripts/nir4.py model nir4/data/custom_demo_settings.json
```

Для настроек со своей моделью (`custom_model`) загружает её на закреплённой ревизии.
- **Модель для извлечения ответа** — в `.cache/nir4_models/custom/`. Если файлы той же ревизии уже лежат в `.cache`, они копируются. Пишет запись с SHA-256 файлов и проверяет, что токенизатор быстрый, а модель — `AutoModelForQuestionAnswering`.
- **Генеративная модель** (`"kind": "generative"`; доработка комплекса, задачи 2 и 4) — файлы в `.cache/nir4_llm/<hf_id>@<коммит>/` (уже скачанные не перекачиваются), запись — в `.cache/nir4_models/custom/`. Проверяет, что в `config.json` архитектура `…ForCausalLM`, есть один шаблон чата (`chat_template.jinja`, иначе строка `chat_template` в `tokenizer_config.json` — в том же порядке, что читает transformers) и `eos_token_id`. В запись идут SHA-256 файлов, SHA-256 шаблона и оценка свободной видеопамяти перед загрузкой: веса × доля + 1024 МиБ, доля для NF4 откалибрована по LLM реестра (её 14 526 МиБ весов дают записанные 7680 МиБ), для bf16 — 1. Копии из `.cache` и проверки быстрого токенизатора у генеративной модели нет.

Ошибка модели (нет CUDA, изменённые веса, запрос длиннее 8192 токенов — с id вопроса) печатается одной строкой, код выхода 1. Для своего корпуса (`corpus_file`) приводит файл к строкам проекта в `.cache/nir4_corpora/`. Этапы `test` и `search` делают то же сами, команда нужна, чтобы подготовить всё заранее. Такой прогон — вне протокола: знакомство модели с корпусом не проверено (второе ревью, Задача 17; [docs/user_guide.md](user_guide.md), раздел «Своя модель и свой корпус»).

### `checks` — проверки целостности

```powershell
python scripts/nir4.py checks
python scripts/nir4.py checks --only nir1_core snapshot
```

Восемь проверок — шесть проверок заморозки НИР-1–3, тест снимка и сверка протокола семестра 4 (с Задачи 23): `nir1_core`, `nir2_data`, `nir2_protocol`, `nir2_extension_protocol`, `nir2_extension_data`, `nir3_protocol`, `snapshot`, `nir4_protocol`. Проверяется всегда этот проект; результат — `<root>/outputs/nir4/logs/checks/<id>.json`. Код выхода 1, если хоть одна проверка не прошла. `--job ID` — задача очереди (ставит страница «Целостность»).


### `doctor` — проверка окружения

```powershell
python scripts/nir4.py doctor
python scripts/nir4.py doctor --download-udpipe
```

Доработка комплекса, Задача 5 (`THIRD_REVIEW.md`, находка 2). Проверяет, ничего не меняя в проекте:
- Python — 3.12; пять `verify` и восемь проверок — только на 3.12.1;
- концы строк — файлы, которые в git хранятся с LF, а в рабочем дереве — с CRLF (`git ls-files --eol`; без git — по SHA-256 демонстрационного корпуса с заменой CRLF на LF);
- модель UDPipe — есть ли, совпадает ли SHA-256;
- пакеты демонстрации (`requirements-demo.txt`) и прогонов на GPU (torch с CUDA, transformers);
- свободное место против `min_free_disk_gb` (20 ГБ);
- карту и свободную видеопамять;
- модели NER (план NER, Задача 15): у `natasha` — пакет и веса пакета против записи `outputs/ner/models/natasha.json`, у трансформеров — torch и transformers (`requirements-qa.txt`; отдельный файл зависимостей NER не понадобился) и веса в `.cache/ner_models/` против записи. Это замечание: демонстрациям трансформеры не нужны.

На каждую проблему печатает готовую команду для PowerShell и для POSIX. Код выхода 0, если демонстрация (командная строка и интерфейс) запустится; GPU, torch и transformers ей не нужны, их отсутствие — замечание. `--download-udpipe` сначала скачивает модель UDPipe по `nir1/second_parser.py::MODEL_URL` средствами Python (без curl) в `.cache/udpipe/`: каталоги создаются, SHA-256 сверяется до того, как файл встаёт на место; файл с верным хешем не перекачивается.

С той же задачи прогон отказывает понятной строкой вместо traceback:
- корпус с концами строк CRLF — сообщение про концы строк и команда клонирования;
- этапу, который разбирает UDPipe (P-strict, стражи, `parser_check: subtree`), нет модели — до первого такого этапа, с командой `doctor --download-udpipe`; задача очереди получает то же сообщение.

С `--root` команды `run`, `resume` и `report` печатают полный путь отчёта.
## `python -m nir4.web` — веб-интерфейс

```powershell
python -m nir4.web
python -m nir4.web --port 8765
python -m nir4.web --port 8765 --root $env:TEMP\nir4-web
```

Слушает только `127.0.0.1` (по умолчанию порт 8000). `--root` — корень реестра задач и прогонов (по умолчанию — проект). На одном корне работает один сервер: он держит блокировку `<root>/outputs/nir4/jobs.lock`, и второй `python -m nir4.web` на том же корне — даже с другим `--port` — завершается с кодом 1 и сообщением о работающем сервере и его pid. Второй сервер рядом запускают только с другим `--root` (исправления по ревью, Задача 9).

## `scripts/ner_eval.py` — NER, вторая задача

```powershell
python scripts/ner_eval.py models --download --model wikineural_mbert
python scripts/ner_eval.py demo
python scripts/ner_eval.py complex
python scripts/ner_eval.py reference
```

План NER (`PLAN_NER.md`, `research/NER.md`). Подкоманды — по задачам плана; их список печатает справка скрипта (ключ `--help`). Для комплекса:
- `models --download` — веса трансформеров на закреплённых коммитах в `.cache/ner_models/` и записи моделей;
- `demo` — демонстрационный корпус NER `nir4/data/demo_ner.jsonl` (Задача 13);
- `complex` — этапы комплекса с Natasha на `ner_dev` из кэша эксперимента против записей эксперимента → `outputs/ner/complex_equivalence.json` (Задача 14);
- `reference` — эталон демонстрации NER `nir4/data/demo_ner_reference.json`: прогон `nir4/data/demo_ner_settings.json` командой `scripts/nir4.py run` во временном корне (Задача 15).

Прогон NER в комплексе — та же команда `run` с полем `"task": "ner"` в настройках:

```powershell
python scripts/nir4.py run nir4/data/demo_ner_settings.json
```

## `scripts/nir4_install_check.py` — новое окружение Python при сохранённых кэшах

```powershell
python scripts/nir4_install_check.py check
python scripts/nir4_install_check.py check --tests nir4 --keep
python scripts/nir4_install_check.py check --result outputs/nir4/handover/clean_install.json
python scripts/nir4_install_check.py reference
```

`check` — новое окружение Python при сохранённых кэшах: окружение создаётся заново во временном каталоге (`--workdir` — где), а веса моделей, выгрузка SberQuAD, кэш разборов и модель UDPipe остаются в `.cache/` проекта, и итог записывает, какие из них были (`caches`); на клоне без `.cache/` тесты, которым он нужен, пропускаются (исправления по ревью, Задача 17). Шаги: установка трёх файлов зависимостей, `pip check`, сверка `pip freeze` с закреплениями, тесты новым интерпретатором при скрытой карте (`--tests all|nir4|none`), демонстрационный прогон против эталона; итог — `outputs/nir4/clean_install.json` или файл `--result` (проверка Задачи 25 — `outputs/nir4/handover/clean_install.json`: файл Задачи 20 заморожен протоколом семестра 4); `--keep` оставляет окружение. `reference` — заново снять эталон демонстрационного прогона `nir4/data/demo_reference.json` (после правки кода этапов).

## `scripts/review_fixes.py` — исправления по ревью

```powershell
python scripts/review_fixes.py revise --path nir3/chain.py --task "Задача 2" --reason ПРИЧИНА
python scripts/review_fixes.py reference --task "Задача 2"
python scripts/review_fixes.py reference --task "Задача 4" --line-endings
python scripts/review_fixes.py scan-r1-case --register
python scripts/review_fixes.py cache-legacy --register
python scripts/review_fixes.py documents --task "Задача 13" --reason ЧТО_ИЗМЕНЕНО
python scripts/review_fixes.py definitions --task "Задача 14" --reason ПРИЧИНА
python scripts/review_fixes.py reading-recheck --register
python scripts/review_fixes.py c2-budget --register
python scripts/review_fixes.py equivalence-after-fixes --run --register --pre-review КАТАЛОГ
python scripts/review_fixes.py case-codes --register
python scripts/review_fixes.py c6-baseline --register
```

Команды плана исправлений по независимому ревью (`REVIEW.md`, `PLAN_REVIEW_FIXES.md`; решения и числа — `research/NIR4.md` §31). Печатают и пишут только пути, хеши и счётчики.
- `revise` — ревизия замороженного кода: запись `code_revision` во все манифесты, которые замораживают путь (НИР-2, дополнение, НИР-3, семестр 4; файлы `nir4/data/` — в манифест семестра 4). Пути ядра НИР-1 отвергаются.
- `reference` — до Задачи 3а доработки комплекса (13.10.2026): после правки кода этапов эталон демонстрационного прогона снимался заново; выходы этапов должны совпасть с прежними байт в байт (иначе прежний эталон возвращается), новый файл регистрируется `revise`. `--line-endings` — сверка выходов `search` и `minimize` построчно (Задача 4).
- `scan-r1-case` — скан записей на дефект окна хода R1 (Задача 3) → `outputs/nir4/review_fixes/r1_case_scan.json`.
- `cache-legacy` — каталоги кэша предсказаний прежней раскладки и их записи `cache_legacy`, без которых они не читаются (Задача 5).
- `documents` — одна запись `addenda` на задачу со всеми документами и тестами, изменёнными после снимка, и числом тестов (Задача 13). С Задачи 3а доработки комплекса не нужна: тест снимка документы и тесты не сверяет; последняя запись — «Доработка комплекса, Задача 3а».
- `definitions` — хеши `research/method.md` и `research/NIR2.md` (Задача 14); `scripts/nir4_protocol.py verify` сверяет их с последней записью.
- `reading-recheck` — вердикты В3–В5 НИР-2 и дополнения и Ц6 НИР-3 исправленным кодом против записанных, без перезаписи (Задача 18) → `outputs/nir4/review_fixes/reading_recheck.json`.
- `c2-budget` — S3 и S4 при бюджетах протокола по сохранённым поискам НИР-3 (Задача 19) → `outputs/nir4/review_fixes/c2_budget.json`.
- `equivalence-after-fixes` — прогон эквивалентности Задачи 6 исправленным кодом из кэша, загрузка модели запрещена (Задача 21); `--run` — сначала этапы `generate` … `minimize` в `outputs/nir4/review_fixes/equivalence_run/` (не в git); `--pre-review` — каталог того же прогона кода до ревью (клон на коммите `7e1d7d1`). Сверки с записями НИР-2 и НИР-3 и с прогоном до ревью → `outputs/nir4/review_fixes/equivalence_after_fixes.json`.
- `case-codes` — строгий разбор отличий генератора от НИР-2 в прогоне эквивалентности: только коды регистра, кандидат за кандидатом (Задача 24) → `outputs/nir4/review_fixes/equivalence_after_fixes_case_codes.json`.
- `c6-baseline` — число событий базовой стороны Ц6 и вердикт, заново прочитанный из него (Задача 24) → `outputs/nir4/review_fixes/reading_recheck_c6_baseline.json`.

`--register` пишет запись `addenda` с `files_sha256` файла результата; тест снимка сверяет файл с последней такой записью. С Задачи 3а доработки комплекса новый файл в `outputs/nir4/` записи не требует.

## `scripts/review2.py` — второе ревью

```powershell
python scripts/review2.py revise --path scripts/review2.py --task "Задача 1" --reason ПРИЧИНА
python scripts/review2.py reference --task "Задача 10"
python scripts/review2.py documents --task "Задача 1" --reason ЧТО_ИЗМЕНЕНО
python scripts/review2.py definitions --task "Задача 9" --reason ПРИЧИНА
python scripts/review2.py addendum --kind protocol_addendum --key second_review_definitions --task "Задача 1" --file research/second_review_definitions.md --reason ПРИЧИНА
python scripts/review2.py measure-nir2 --register
python scripts/review2.py verdicts-nir2 --register
python scripts/review2.py measure-nir3 --register
python scripts/review2.py c1-spend --register
python scripts/review2.py c6-controls --register
python scripts/review2.py c3-strata --register
python scripts/review2.py ht --register
python scripts/review2.py bootstrap-calibration --register
python scripts/review2.py power-p1
python scripts/review2.py mutations --register
python scripts/review2.py answer-relocation --register
python scripts/review2.py eda-baseline --build --run --packet
python scripts/review2.py eda-baseline --register
```

Команды плана по второму ревью (`SECOND_REVIEW.md`, `PLAN_SECOND_REVIEW.md`; решения и числа — `research/NIR4.md` §32). `revise`, `reference`, `documents` и `definitions` — команды `scripts/review_fixes.py` с задачей «Второе ревью, Задача N». `addendum` — запись `addenda` манифеста семестра 4 вида `correction`, `review_fix`, `protocol_addendum` или `llm_run` с `files_sha256` файлов `--file` (определения анализа до его счёта, файл результата задачи); запись того же вида и ключа с другим содержанием отвергается — изменённый файл регистрируется под новым ключом. Определения анализов второго ревью — `research/second_review_definitions.md`, новые результаты — `outputs/nir4/review2/`. Команды анализов (задачи 2–9: мера нарушения НИР-2 и НИР-3, вердикты НИР-2 при альтернативных определениях, Ц1, Ц6, Ц3, оценки Хорвица — Томпсона, калибровка бутстрепа и мощность П1, скан целостности слов) читают только сохранённые записи, сначала воспроизводят числа протокола и пишут счётчики в `outputs/nir4/review2/`; `--register` — запись `addenda` с `files_sha256` (`TESTING.md`, раздел «Второе ревью»). `mutations [--register]` (Задача 18) — каждая из 13 выживших мутаций `SECOND_REVIEW.md` §13 в копии модуля, подменённой через `sys.modules` в отдельном процессе; её тесты `tests/test_review2_mutants.py` должны упасть на мутанте и пройти на коде → `outputs/nir4/review2/mutations.json`. `answer-relocation [--register]` (Задача 19, определения (р)) — строка ответа исходника ищется заново в тексте каждого сохранённого экспорта ALLOW и состояния цепочки — первое точное вхождение и первое без учёта регистра — и сравнивается с позицией по свидетельству: «совпало», «другое вхождение», «не найдено»; тот же поиск на исходнике — контроль → `outputs/nir4/review2/answer_relocation.json` (только счётчики). `eda-baseline [--build] [--run] [--packet] [--register]` (Задача 20, протокол `research/eda_baseline_protocol.md`) — случайная перестановка двух слов на исходниках ALLOW-тестов S2: `--build` собирает экспорт и набор в формате НИР-2 и проверяет их обоими проверщиками, `--run` прогоняет допущенные модели через `scripts/nir2_run.py` с отдельным кэшем (ответы на исходниках — из записей S2), `--packet` один раз строит пакет разбора до 60 нарушенных тестов; без флагов — доли V0 и V1 против ALLOW и чтение меток `outputs/nir4/review2/eda_review/reviews.json` → `outputs/nir4/review2/eda_baseline.json`; набор, прогоны и кэш — `outputs/nir4/review2/eda/` (вне git). `word-integrity-equivalence [--run] [--no-spaces] [--register]` (Задача 10) — прогон эквивалентности семестра 4 кодом с проверкой целостности слов в конвейере (ответы только из кэша, загрузка модели запрещена) против того же прогона кода до правки и проверка всех состояний хранимых пространств НИР-3 → `outputs/nir4/review2/word_integrity_equivalence.json`.

### Доработка комплекса (`PLAN_NIR4_FINISH.md`)

```powershell
python scripts/review2.py revise --path nir4/detectors/case.py --task "Задача 1" --series "Доработка комплекса" --reason ПРИЧИНА
python scripts/review2.py definitions --task "Задача 1" --series "Доработка комплекса" --reason ПРИЧИНА
python scripts/review2.py case-scan --register
python scripts/review2.py case-scan --broad --register
python scripts/review2.py llm-equivalence --register
```

Те же команды регистрации с `--series "Доработка комплекса"` пишут записи «Доработка комплекса, Задача N»; без параметра серия — «Второе ревью». С Задачи 3а (правило 12 плана) нужны только `revise` — для замороженного кода — и `definitions` — для `research/method.md` и `research/NIR2.md`; `reference`, `documents` и записи с `files_sha256` новых результатов не нужны. `case-scan [--register]` (Задача 1, `research/method.md` §22) — страж регистра `case` на регрессионном наборе: 18 ошибок регистра, которые не исправил патч `recase_2026_10_05`, и 707 состояний без ошибки регистра. Шаги состояний выводятся заново текущим ядром, решение принимается по правилу §22.4. Там же замер на слое 1 R1 / P-strict хранимых пространств `sberquad_val_eval` и `xquad_ru` → `outputs/nir4/finish/case_scan.json` (только счётчики и id); `--register` — запись `correction` / `case_guard`. `case-scan --broad [--register]` — после замера, по просьбе пользователя: тот же набор при широком прочтении «вне словаря» (целое слово или хотя бы одна часть слова через дефис), блок `broad_reading` того же файла, запись `case_guard-2`; на решение не влияет. `llm-equivalence [--register]` (Задача 2) — LLM через код комплекса на `sberquad_val_eval` и `xquad_ru`, загрузка модели запрещена:
- этап `generate` комплекса (S2, весь корпус) во временном корне `.cache/nir4_finish_llm_equivalence/`;
- набор тестов этапа `test`, его ALLOW-тесты;
- раннер НИР-2 с читателем `llm` на тестах, чьи пары есть в кэше Задачи 15 второго ревью;
- записи сверяются с предсказаниями Задачи 15 (их SHA-256 — в `analysis.json`) и с числами `analysis.json`; каждый промах кэша сверяется с текстом теста набора S2 (отличие только в регистре).

Результат — `outputs/nir4/finish/llm_equivalence.json`; `--register` — запись `correction` / `llm_in_complex`. Решения и числа — `research/NIR4.md` §33.

## `scripts/llm_eval.py` — проверка на LLM (второе ревью)

```powershell
python scripts/llm_eval.py install-check --install
python scripts/llm_eval.py download
python scripts/llm_eval.py dev --rows 50 --passes 2
python scripts/llm_eval.py sources --budget-seconds 3600
python scripts/llm_eval.py tests
python scripts/llm_eval.py analysis
```

Протокол — `research/llm_protocol.md` (задачи 13–15 плана второго ревью, `research/NIR4.md` §32.13–32.15). `install-check` проверяет правило выбора модели: `requirements-llm.txt` (`bitsandbytes`, `accelerate`, `psutil`) ставится без смены закреплённых пакетов, `pip check` чист → `outputs/nir4/review2/llm/install.json`. `download` загружает модель выбранной ветки на закреплённой ревизии в `.cache/nir4_llm/` → `model.json` с SHA-256 файлов. `dev` проверяет формат ответа и повторяемость (два прохода без кэша, ответы байт в байт) на первых строках `sberquad_val_dev` → `dev.json`. `sources` и `tests` (`--ea` — и E_A по правилу 1,5 ч) пишут ответы в кэш `outputs/nir4/review2/llm/cache/` (вне git), по одному запросу на проход модели, частями по 32 ответа с продолжением после остановки; они работают только после записи `protocol_addendum` `llm_protocol` с текущим хешем протокола и при достаточной свободной видеопамяти. `analysis` считает Л1–Л4 и таблицу с энкодерами только из кэша → `analysis.json` (счётчики, доли, интервалы, хеши).

## Скрипты задач семестра (воспроизведение)

Они воспроизводят измерения семестра на своих данных; на оценочных корпусах — только по своим правилам (`research/NIR4.md`).

| Скрипт | Команды | Что делает |
|---|---|---|
| `scripts/nir4_equivalence.py` | `prepare`, `run`, `compare` | эквивалентность конвейера записям НИР-2 и НИР-3 (Задача 6, `NIR4.md` §10) |
| `scripts/nir4_patch.py` | `before`, `regression`, `register` | патч правила регистра ядра НИР-1: регрессия и регистрация в манифестах (задачи 7–8, §11–12) |
| `scripts/nir4_detectors.py` | `classes`, `dev`, `eval-frame`, `sample`, `reproduce`, `open-key`, `read` | детекторы риска: разработка, воспроизведение, выборка и чтение приёмки (задачи 9–13, §13–17) |
| `scripts/nir4_minimize.py` | `prepare`, `interaction` | повторный вывод подцепочек R2 на цепочках НИР-3 (Задача 14, §18) |
| `scripts/nir4_protocol.py` | `choice`, `model`, `baseline`, `settings`, `forecast`, `freeze`, `verify`, `revise`, `preflight`, `register`, `twin`, `equivalence`, `read` | протокол проверки комплекса: выбор и проверка новой модели, исходные числа НИР-3, файлы настроек прогонов, прогноз времени, заморозка и сверка (Задача 22, `research/nir4_protocol.md`, `NIR4.md` §26); до прогонов, регистрация прогонов, двойники и П4 (Задача 23, §27); чтение П1–П3 после разбора (Задача 24, §28) |
| `scripts/nir4_snapshot.py` | `write` | снимок проверки `research/verification.json`: полный набор тестов, восемь проверок, проверки протоколов с весами моделей, хеши документов, кода, данных и результатов `outputs/nir4/`; снимок НИР-3 уходит в историю (Задача 25, §30) |

Справка любой команды — `python scripts/<скрипт>.py <команда> --help`.
