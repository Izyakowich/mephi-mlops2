# Преемственность с предыдущим проектом

Источник: https://github.com/Izyakowich/mephi-mlops

Commit: `e6a8628296b06b822d9129fea9216176228ebf64` (Merge pull request #1 from Izyakowich/v2).

В исходном проекте: UCI Default of Credit Card Clients, 30 000 строк; цель `default.payment.next.month`, LogisticRegression с GridSearchCV и MLflow, DVC, feature engineering, API, 10 тестов. Сохранены исходники `src/*`, notebook, EDA, test fixtures, обработанные CSV и клиентский пример. Старые конфигурации и показатели в `legacy/` (исторический CI отключён как workflow, так как новый workflow расширяет его). Новый `Dockerfile` и `backend/Dockerfile` одинаковы. Предыдущий API остаётся в `src/api/app.py`; новая реализация — в `backend/app.py`.

## Новая модель

Используются `LIMIT_BAL`, PAY_0/PAY_2..PAY_6, BILL_AMT1..6, PAY_AMT1..6 (19 финансовых признаков); 6 дополнительных финансовых признаков из исходного `CreditFeatureEngineer`: AVG_BILL_AMT, AVG_PAY_AMT, MAX_DELAY, NUM_LATE_PAYMENTS, CREDIT_UTILIZATION, PAYMENT_TO_BILL_RATIO. Для отношения при неположительной сумме задолженности используем 0 вместо NaN + медиана. AGE_GROUP и остальные демографические признаки исключены сознательно. Все вычисления, scaler и clipping ±8 включены в ONNX-граф, поэтому инференс не требует pandas/sklearn; вход — 19 сырых финансовых столбцов в порядке metadata.json. Старый named JSON API поддерживается, новые ответы включают версию модели.

## Разделение данных

Не скачивали файлы за пределами предоставленного репозитория. Исходный raw CSV отсутствует (DVC pointer доступен, remote не настроен), поэтому вход нового DVC pipeline — уже обработанные данные из Git. В них нет ID клиентов. Сразу разделяем original train 24 000 на initial 19 200 и резерв 4 800; original test 6 000 на независимые reference 3 000, current pool 1 500 и fresh_test 1 500. `current.csv` — 615 реальных записей из current pool, отобранных по PAY_0>0 или кредитному лимиту ≤ 60 000: искусственный сдвиг когорты, метки не менялись. Fresh_train = initial train + 2 018 отобранных строк резерва. Fresh_test не участвует в обучении. Нет реального временного ряда, т.е. это воспроизводимая учебная имитация дрейфа, а не доказанный concept drift или результат эксплуатации банка.

Старая LogisticRegression имела ROC-AUC 0.761466 на исходных 6 000 тестовых строках (из `legacy/metrics.json`). В `reports/legacy_comparison.json` — дополнительная оценка новой MLP на тех же 6 000 исходных test rows, не считать отдельным независимым финальным тестом из-за использования разбиений для разработки. Новая сеть обучена на меньшем initial train; критерии и целевые признаки различаются, сравнение ориентировочное.

## Файлы и хэши
3513a714050a029d4a9f54a1e05ed2d149f3781a28ccf0aef4ea5209af48fa69  data/processed/train.csv
4ea59b655b4cf9e537c26b5f561779b95c4f305a55a489c2e7c451232a9aa053  data/processed/test.csv
