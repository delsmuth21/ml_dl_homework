# MLOps: ДЗ1

Учебный проект: CSV из S3, модель регрессии, sklearn Pipeline,
batch-обучение в Docker и HTTP API для предсказаний.

> **Статус подготовки.** Код подготовлен для проверки на данных курса.
> Доступ к `prepared/listings.csv` пока не предоставлен, поэтому целевая
> переменная и признаки ещё не выбраны; реальные метрики и результаты
> ноутбуков отсутствуют. Это промежуточная версия, не готовая сдача ДЗ1.

## Данные и постановка задачи

Источник: `s3://mlops26-course-bucket/prepared/listings.csv`.
S3-совместимый endpoint: `https://storage.yandexcloud.net`.
Данные читаются напрямую через `boto3.client(...).get_object(...)`;
предварительно скачивать CSV вручную не требуется.

После получения CSV нужно зафиксировать числовую целевую переменную
`TARGET_COLUMN` и явный список `FEATURE_COLUMNS`. Такой список предотвращает
случайное включение идентификаторов, целевого признака и его производных.
Предметный смысл задачи, единицы измерения, проверка утечек и обоснование
признаков будут добавлены после просмотра настоящей схемы данных.

Базовая модель — `DummyRegressor(strategy="median")`.
Основная модель — `RandomForestRegressor`; метрики — MAE, RMSE и R².
Разделение по умолчанию: 80/20 с `random_state=42`.
При обнаружении повторных наблюдений одного объекта или временной структуры
способ разделения будет уточнён до оценки качества.

## Структура

| Файл | Назначение |
| --- | --- |
| `01_training.ipynb` | Чтение S3, исследование данных, обучение и сравнение с baseline |
| `02_pipeline.ipynb` | Единый Pipeline, сохранение и загрузка без дообучения |
| `mlops_project/config.py` | Настройки из окружения, без секретов в коде |
| `mlops_project/data.py` | S3, подготовка целевого признака, train/test |
| `mlops_project/modeling.py` | ColumnTransformer, Pipeline, метрики, pickle |
| `mlops_project/train.py` | Batch-обучение из обычного Python-скрипта |
| `mlops_project/api.py` | FastAPI: `/health`, `/schema`, `POST /predict` |
| `docker/Dockerfile.train` | Образ обучения |
| `docker/Dockerfile.api` | Отдельный образ API |
| `compose.yaml` | Сервисы `train`, `api` и общий named volume |

## Настройка

Нужны Docker с Compose v2 и доступ к бакету курса.
Для запуска ноутбуков отдельно нужен Python 3.12.

Создайте `.env` из `.env.example`:

```bash
cp .env.example .env
```

В Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Заполните в `.env`:

| Переменная | Значение |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | Идентификатор ключа учебного S3 |
| `AWS_SECRET_ACCESS_KEY` | Секретная часть ключа |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `S3_URI` | Необязательно; заменяет `S3_BUCKET` и `S3_KEY` |
| `TARGET_COLUMN` | Имя числового целевого столбца; ожидается схема CSV |
| `FEATURE_COLUMNS` | Имена входных признаков через запятую; ожидается схема CSV |

Секреты не добавляются в Git, Dockerfile или `compose.yaml`.
Файл `.env` исключён и из Git, и из контекста Docker-сборки.
Доступ к S3 передаётся только сервису `train`. API получает готовую модель.

## Запуск Docker Compose

После заполнения настроек:

```bash
docker compose up --build
```

Сначала `train` читает S3, обучает модель, рассчитывает метрики,
сохраняет `model.pkl` в volume и завершается с кодом 0.
После успешного завершения `train` стартует `api`:
это задано через `depends_on.condition: service_completed_successfully`.
API загружает Pipeline один раз при старте. Volume в API подключён только для чтения.

Документация API: <http://127.0.0.1:8000/docs>.
Схема признаков обученной модели: <http://127.0.0.1:8000/schema>.

В другом терминале отправьте пример HTTP-запроса:

```bash
docker compose exec -T api python -m mlops_project.smoke_request
```

Команда читает `example_request.json`, который обучение создаёт из двух
строк реальной тестовой выборки, и отправляет его на `POST /predict`.
Она выводит и отправленный JSON, и полученный ответ.
Формат тела: объект с массивом `records`; каждая запись содержит все
признаки модели. Формат ответа: `{"predictions": [число, ...]}`.

Отсутствующие/лишние поля или неверные типы дают HTTP 422.
Пропуск значения можно передать явно как `null`.
Новые категории обрабатываются обученным OneHotEncoder без ошибки.

Проверка контейнеров и журналов:

```bash
docker compose ps -a
docker compose logs train
docker compose logs api
```

Остановка: `docker compose down` (volume сохраняется).
Повторное обучение и перезапуск: `docker compose down`, затем
`docker compose up --build`. Не удаляйте volume, если нужна сохранённая модель.

## Ноутбуки и локальный запуск

Из корня репозитория:

```bash
python -m venv .venv
```

Активация в Linux/macOS: `source .venv/bin/activate`.
В Windows PowerShell: `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements-notebooks.txt
python -m pip install --no-deps -e .
python -m jupyterlab
```

Откройте `01_training.ipynb` и выполните Restart Kernel / Run All,
затем аналогично `02_pipeline.ipynb`. У каждого ноутбука самостоятельное
чтение S3 и обучение; запуск первого не нужен для выполнения второго.

Запуск batch без Docker:

```bash
python -m mlops_project.train
python -m uvicorn mlops_project.api:app --host 127.0.0.1 --port 8000
```

Результаты создаются в `artifacts/`: `model.pkl`, `metrics.json`,
`test_predictions.csv`, `example_request.json`. Они не обязаны храниться в Git.
Загружайте только созданный этим проектом `model.pkl`.

## Воспроизводимость

- Список признаков задан явно; target исключён из входа.
- Точные дубликаты удаляются до train/test-разбиения.
- Схема типов, медианы, словарь категорий и модель обучаются только на train.
- Предобработка и регрессор входят в один сериализованный sklearn Pipeline.
- При сохранении проверяется совпадение предсказаний загруженной модели.
- В отчёт записываются параметры, версии библиотек, ETag/VersionId объекта S3.
- Численные метрики появятся только после запуска на настоящих данных.

## Ветки и Pull Request

План последовательных частей: `feature/repository`, `feature/training`,
`feature/pipeline`, `feature/docker-batch`, `feature/docker-api`.
Каждая следующая ветка создаётся от актуального `main`; после проверки
предыдущая часть добавляется в `main` через Pull Request.
Начальный коммит нужен только для создания исходной ветки пустого репозитория.

## Что проверено в промежуточной версии

В рабочем окружении прошли 17 офлайн-проверок на синтетических данных:
чтение через boto3 с botocore Stubber, подготовка данных, отсутствие обучения
преобразований на test, сохранение/загрузка Pipeline, создание артефактов,
успешные и ошибочные запросы через FastAPI TestClient и структура Compose.
Python-ячейки обоих ноутбуков выполнены последовательно с подменённым S3;
эти тестовые результаты не записаны в сдаваемые ноутбуки.

Ограничения проверки: Jupyter-ядро не запустилось из-за запрета локальных
сокетов в рабочей среде, поэтому проверялся код ячеек обычным Python.
Docker Engine недоступен; сборка образов и контейнерный запуск ещё не выполнены.
Без учебного CSV не выполнены выбор target/признаков, анализ утечек,
обучение на настоящих данных и предметная интерпретация метрик.

## Документация используемых инструментов

- [boto3 get_object](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3/client/get_object.html)
- [sklearn ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
- [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)
- [Порядок запуска Docker Compose](https://docs.docker.com/compose/how-tos/startup-order/)
