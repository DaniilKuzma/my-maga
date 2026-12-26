# Архив: планы, промпты и ревью

Перенесено из корня проекта 26.12.2026 без единого изменения: хеши части файлов записаны в манифестах. Это история работы, а не действующие документы. Коммиты до переноса хранят их в корне.

В коде, тестах и документах эти файлы названы просто по имени, например `PLAN_NIR4.md, Задача 8`. Искать их здесь. Скрипты снимков `scripts/nir2_snapshot.py`, `nir3_snapshot.py`, `nir4_snapshot.py` ищут свои планы в корне, поэтому запускать их нужно на тегах `nir3-frozen` и `freeze-end`; сейчас снимки не переснимаются. Число «6004 допущенных теста» в них — это 6004 экспорта, а различных тестов 1586.

| Этап | План | Промпты исполнителя |
|---|---|---|
| НИР-1 | [PLAN.md](PLAN.md) | [EXECUTOR_PROMPT.md](EXECUTOR_PROMPT.md) |
| НИР-2 | [PLAN_NIR2.md](PLAN_NIR2.md) | [EXECUTOR_PROMPT_NIR2.md](EXECUTOR_PROMPT_NIR2.md) |
| НИР-3 | [PLAN_NIR3.md](PLAN_NIR3.md) | [EXECUTOR_PROMPT_NIR3.md](EXECUTOR_PROMPT_NIR3.md) |
| Семестр 4 | [PLAN_NIR4.md](PLAN_NIR4.md) | [EXECUTOR_PROMPT_NIR4.md](EXECUTOR_PROMPT_NIR4.md) |
| Доработка комплекса | [PLAN_NIR4_FINISH.md](PLAN_NIR4_FINISH.md) | [1](EXECUTOR_PROMPT_NIR4_FINISH.md), [2](EXECUTOR_PROMPT_NIR4_FINISH_2.md) |
| NER | [PLAN_NER.md](PLAN_NER.md) | [EXECUTOR_PROMPT_NER.md](EXECUTOR_PROMPT_NER.md) |
| Переразметка | [PLAN_RELABEL.md](PLAN_RELABEL.md) | [EXECUTOR_PROMPT_RELABEL.md](EXECUTOR_PROMPT_RELABEL.md) |
| Поиск аналогов | [PLAN_NOVELTY.md](PLAN_NOVELTY.md) | [EXECUTOR_PROMPT_NOVELTY.md](EXECUTOR_PROMPT_NOVELTY.md) |

| Ревью | Находки | План и сводка исправлений | Промпты |
|---|---|---|---|
| первое | [REVIEW.md](REVIEW.md) | [план](PLAN_REVIEW_FIXES.md), [сводка](REVIEW_FIXES.md) | [рецензент](REVIEW_PROMPT.md), [исполнитель 1](EXECUTOR_PROMPT_REVIEW.md), [2](EXECUTOR_PROMPT_REVIEW_2.md) |
| второе | [SECOND_REVIEW.md](SECOND_REVIEW.md) | [план](PLAN_SECOND_REVIEW.md), [сводка](SECOND_REVIEW_FIXES.md) | [1](EXECUTOR_PROMPT_SECOND_REVIEW.md), [2](EXECUTOR_PROMPT_SECOND_REVIEW_2.md), [3](EXECUTOR_PROMPT_SECOND_REVIEW_3.md), [4](EXECUTOR_PROMPT_SECOND_REVIEW_4.md) |
| третье | [THIRD_REVIEW.md](THIRD_REVIEW.md) | в плане доработки комплекса | — |
| четвёртое | [FOURTH_REVIEW.md](FOURTH_REVIEW.md) | `research/NIR4.md` §34 | — |
