# Слепая проверка: согласие оценок ChatGPT с оценками ассистента (Claude)

Форму заполнил: ChatGPT (OpenAI; model version not known), answers copied into the workbook by the author. Независимой или человеческой проверки здесь нет: это согласие двух языковых моделей, а не точность (`research/method.md` §23.6).

Заполнено полностью: 50 из 50 примеров.

| Поле | n | Совпадение, % | Каппа Коэна |
|---|---|---|---|
| Источник | 50 | 78,0 | 0,212 |
| Смысл | 50 | 74,0 | 0,438 |
| Ответ | 50 | 86,0 | 0,335 |
| Грамматика | 50 | 80,0 | 0,545 |
| Общий статус | 50 | 72,0 | 0,514 |
| Статус перестановки | 50 | 72,0 | 0,508 |
| Пригоден / нет | 50 | 78,0 | 0,56 |

| Слой | n | Пригодных (ChatGPT) | Пригодных (ассистент) | Совпадение статуса, % |
|---|---|---|---|---|
| allow argument_group_move | 10 | 0,4 | 0,8 | 40,0 |
| allow other | 10 | 0,7 | 0,8 | 90,0 |
| allow time_group_move | 10 | 0,7 | 0,7 | 80,0 |
| controls DEFER | 10 | 0,6 | 0,7 | 60,0 |
| controls REJECT | 10 | 0,1 | 0,2 | 90,0 |

Расхождений общего статуса: 14.

- B05: ChatGPT REJECT, ассистент PLAUSIBLE
- B08: ChatGPT REJECT, ассистент PLAUSIBLE
- B14: ChatGPT REVIEW, ассистент PLAUSIBLE
- B16: ChatGPT REJECT, ассистент REVIEW
- B17: ChatGPT PLAUSIBLE, ассистент REVIEW
- B19: ChatGPT REVIEW, ассистент REJECT
- B23: ChatGPT REVIEW, ассистент PLAUSIBLE
- B24: ChatGPT PLAUSIBLE, ассистент REJECT
- B26: ChatGPT REVIEW, ассистент PLAUSIBLE
- B32: ChatGPT REJECT, ассистент PLAUSIBLE
- B35: ChatGPT REVIEW, ассистент REJECT
- B37: ChatGPT REVIEW, ассистент PLAUSIBLE
- B41: ChatGPT REVIEW, ассистент PLAUSIBLE
- B44: ChatGPT REJECT, ассистент PLAUSIBLE
