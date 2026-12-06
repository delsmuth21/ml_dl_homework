# MLOps: прогноз цены объявления о жилье

ДЗ1: чтение S3, обучение регрессии, sklearn Pipeline, batch-контейнер и FastAPI-контейнер с общим volume.

## Данные и задача

Источник: `s3://mlops26-course-bucket/prepared/listings.csv`.
Endpoint: `https://storage.yandexcloud.net`.
CSV читается напрямую через `boto3.get_object`; предварительно скачивать его не нужно.

Целевая переменная — `price`. В файле представлены районы Лондона и три снимка:
21 марта, 19 июня и 17 сентября 2026 года. Валюта отдельно не указана в CSV;
MAE и RMSE приводятся в исходных единицах `price`.

| Характеристика | Значение |
| --- | ---: |
| Исходные строки | 20 151 |
| Точные дубликаты | 960 |
| Строки после очистки | 19 191 |
| Уникальные объявления | 8 986 |
| Train: строки / объявления | 15 352 / 7 188 |
| Test: строки / объявления | 3 839 / 1 798 |
| Пересечение объявлений между train и test | 0 |

В модель входят 10 признаков:

- Числовые: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`.
- Категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`.

`listing_id` применяется только для группового разбиения. Все снимки одного
объявления остаются в одной выборке, чтобы не завышать качество за счёт повторных
наблюдений. `snapshot_date` не используется как признак. Проверяется перенос
на другие объявления из имеющихся снимков, а не прогноз будущего периода.

Использован `GroupShuffleSplit(test_size=0.2, random_state=42)`.
20% относится к уникальным объявлениям; доля строк может немного отличаться.
Удаляются точные дубликаты исходных строк и некорректные/неположительные цены.
Дорогие объекты сохраняются. Медианы и категории определяются только на train.

## Модель и результаты

Pipeline: `FrameSchema` → `ColumnTransformer` → `RandomForestRegressor`.
Числовые пропуски заменяются медианой train, категориальные — отдельной меткой.
Для категорий применяется OneHotEncoder с обработкой неизвестных значений.
Случайный лес: 150 деревьев, `max_depth=16`, `min_samples_leaf=2`, `random_state=42`.
Подбора параметров по test нет.

| Модель | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Медиана train | 149,55 | 426,09 | −0,0295 |
| Случайный лес / Pipeline | **107,04** | **392,51** | **0,1264** |

MAE снизилась на **28,42%** относительно baseline. Редкие дорогие объявления
по-прежнему дают крупные ошибки; модель объясняет ограниченную долю вариации цены.
Для будущих периодов нужна отдельная временная проверка.

Таблицы, графики и выводы сохранены в ноутбуках.
Метрики, параметры модели и версия исходных данных: `reports/metrics.json`.

## Структура

| Файл | Содержание |
| --- | --- |
| `01_training.ipynb` | Исследование данных, разбиение, baseline и обучение |
| `02_pipeline.ipynb` | Pipeline, pickle, проверка загрузки и инференс |
| `mlops_project/config.py` | Настройки из окружения и готовые параметры задачи |
| `mlops_project/data.py` | S3, очистка и групповое разбиение |
| `mlops_project/modeling.py` | Предобработка, модель, метрики, pickle |
| `mlops_project/train.py` | Batch-обучение из Python-скрипта |
| `mlops_project/api.py` | FastAPI: `/health`, `/schema`, `POST /predict` |
| `docker/Dockerfile.train` | Отдельный образ обучения |
| `docker/Dockerfile.api` | Отдельный образ API |
| `compose.yaml` | `train`, `api`, общий named volume, порядок запуска |
| `examples/request.json` | Готовый JSON с двумя вымышленными объектами |
| `reports/` | Метрики и описание выборки |
| `tests/test_core.py` | Тесты подготовки данных, Pipeline и API |

## Быстрый запуск Docker

Нужны Git, Docker с Compose v2 и учебные S3-ключи из чата курса.

```bash
git clone https://github.com/delsmuth21/ml_dl_homework.git
cd ml_dl_homework
```

**1. Создать `.env` из шаблона и заполнить только ключи.**

Linux/macOS:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

В `.env` заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.
Остальные параметры уже заданы для данных курса:

| Переменная | Значение |
| --- | --- |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `TARGET_COLUMN` | `price` |
| `GROUP_COLUMN` | `listing_id` |
| `FEATURE_COLUMNS` | 10 признаков, перечисленных выше |

Вместо bucket/key можно задать `S3_URI=s3://mlops26-course-bucket/prepared/listings.csv`.
`.env` исключён из Git и Docker-контекста. Ключи передаются только `train`.

**2. Запустить весь проект.**

```bash
docker compose up --build
```

`train` читает S3, обучает Pipeline, считает метрики, сохраняет `model.pkl`
в volume и завершается с кодом 0. Затем запускается API:
`depends_on.condition: service_completed_successfully`.
API загружает Pipeline один раз при старте и получает volume только для чтения.

**3. В другом терминале отправить запрос.**

Linux/macOS:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @examples/request.json
```

Windows PowerShell:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@examples/request.json"
```

Ожидаемый ответ для текущей модели, с округлением:

```json
{"predictions": [620.9479647879, 117.4431370108]}
```

Пример ответа сохранён в `reports/api_example_response.json`.
При обновлении данных в S3 прогнозы изменятся.

Дополнительный пример из тестовой выборки, созданный самим обучением:

```bash
docker compose exec -T api python -m mlops_project.smoke_request
```

Документация: <http://127.0.0.1:8000/docs>.
Схема признаков: <http://127.0.0.1:8000/schema>.
Тело `/predict` содержит массив `records`; ответ — массив `predictions`.
Пропуск можно передать как `null`; отсутствующее поле, лишнее поле и неверный тип дают HTTP 422.

Остановка: `docker compose down` (volume сохраняется).
Для повторного обучения выполните `docker compose down`, затем `docker compose up --build`.
Логи: `docker compose logs train` и `docker compose logs api`.

## Ноутбуки и локальный запуск

Нужен Python 3.12. Из корня репозитория:

```bash
python -m venv .venv
```

Активация в Linux/macOS: `source .venv/bin/activate`.
В PowerShell: `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements-notebooks.txt
python -m pip install --no-deps -e .
python -m jupyterlab
```

В каждом ноутбуке выберите Restart Kernel / Run All. Каждый самостоятельно
читает S3 и обучает модель; первый не требуется для запуска второго.
Альтернативный последовательный запуск с сохранением выводов:

```bash
python scripts/execute_notebooks.py
```

Batch и API без Docker:

```bash
python -m mlops_project.train
python -m uvicorn mlops_project.api:app --host 127.0.0.1 --port 8000
```

Артефакты создаются в `artifacts/`: `model.pkl`, `metrics.json`,
`test_predictions.csv`, `example_request.json`. Модель и исходный CSV
не хранятся в Git. Используйте только model.pkl, созданный этим проектом.

## Проверки

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Все 20 тестов проходят. Они проверяют чтение S3 через Stubber, очистку,
разбиение по объявлениям, предобработку, pickle и ответы API.
Для запуска тестов ключи S3 и Docker не нужны.

[Docker-проверка в GitHub Actions](https://github.com/delsmuth21/ml_dl_homework/actions/runs/47692215899)
собирает оба образа и запускает Compose на синтетическом CSV:

- `train` сохраняет модель в volume и завершается с кодом 0;
- API загружает модель из volume, подключённого только для чтения;
- `/health` и `POST /predict` возвращают HTTP 200;
- неполный запрос получает HTTP 422.

Обучение на данных курса и запрос к полученной модели проверены отдельно.
Результаты проверок: `reports/validation.json`.

## Работа с Git

Каждая часть добавлена отдельной веткой и Pull Request в `main`:

1. [Структура проекта](https://github.com/delsmuth21/ml_dl_homework/pull/1).
2. [Загрузка данных и обучение](https://github.com/delsmuth21/ml_dl_homework/pull/2).
3. [Pipeline и pickle](https://github.com/delsmuth21/ml_dl_homework/pull/3).
4. [Batch-контейнер](https://github.com/delsmuth21/ml_dl_homework/pull/4).
5. [API и Compose](https://github.com/delsmuth21/ml_dl_homework/pull/5).

Дополнительно: [проверка Docker](https://github.com/delsmuth21/ml_dl_homework/pull/6)
и [результаты обучения](https://github.com/delsmuth21/ml_dl_homework/pull/7).

## Документация

- [boto3 get_object](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3/client/get_object.html)
- [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
- [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
- [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)
- [Порядок запуска Docker Compose](https://docs.docker.com/compose/how-tos/startup-order/)
