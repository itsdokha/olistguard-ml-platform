# OlistGuard ML Platform

Воспроизводимый пример пайплайна скоринга заказов. DVC готовит Parquet, Feast хранит признаки покупателей в файле и Redis, Optuna подбирает параметры CatBoost, MLflow хранит запуски и модель с alias `Champion`.

## Данные

Исходный набор из задания отсутствует. `scripts/prepare_data.py` генерирует демонстрационные заказы, признаки покупателей и **синтетическую** метку `is_fraud`. Эта метка служит для проверки работы пайплайна и не является подтверждением мошенничества. Параметры генерации находятся в `dvc_pipeline/params.yaml`. `snapshot_date` задаёт дату записи признаков в Feast; перед запуском укажите недавнюю дату, если текущая дата сильно отличается от указанной.

## Требования

Python 3.11, [uv](https://docs.astral.sh/uv/getting-started/installation/) и Docker Compose. Порты 5000, 5432, 6379, 9000 и 9001 должны быть свободны.

## Запуск

Из корня репозитория:

```bash
uv sync
docker compose up -d --build
uv run dvc repro dvc_pipeline/dvc.yaml
uv run python scripts/materialize.py
uv run python training/train_optuna.py --trials 3
```

Последняя команда выводит `Run ID`. Используйте его при регистрации:

```bash
uv run python training/promote_model.py <RUN_ID>
uv run python scripts/score.py
```

Скрипт `score.py` берёт пример заказа из тестового Parquet, запрашивает признаки покупателя через `get_online_features` и передаёт полный набор признаков в зарегистрированную PyFunc модель. Можно передать идентификатор другого материализованного покупателя аргументом.

MLflow доступен по адресу `http://localhost:5000`; MinIO Console по адресу `http://localhost:9001` с локальными учётными данными `minio_admin` и `minio_password`. Данные MLflow хранятся в Postgres, артефакты в MinIO. При другом адресе MLflow задайте переменную `MLFLOW_TRACKING_URI` перед запуском Python-скриптов.

## Версионирование данных

`dvc_pipeline/dvc.yaml` описывает входной скрипт, параметры и три выходных Parquet-файла. Повторный запуск `uv run dvc repro dvc_pipeline/dvc.yaml` обновляет данные при изменении параметров или скрипта. После воспроизведения закоммитьте `dvc_pipeline/dvc.lock`, чтобы закрепить версию результатов. Локальное DVC-хранилище расположено в `.dvc-storage` и исключено из Git.

## Проверка

```bash
uv run pytest tests/ -v
```

Тесты проверяют подготовку данных, конфигурацию Feast, вложенный запуск MLflow с PR-AUC, загрузку PyFunc и alias `Champion`. Для тестов не нужны Redis и Docker: MLflow использует временную SQLite-базу.

## Структура

- `scripts/prepare_data.py`: генерация демонстрационных данных.
- `dvc_pipeline/`: параметры и DVC-пайплайн.
- `feature_store/`: определения Feast и файловый offline store.
- `scripts/materialize.py`: применение схемы и материализация в Redis.
- `training/train_optuna.py`: обучение, подбор параметров и запись PyFunc в MLflow.
- `training/promote_model.py`: регистрация модели и установка alias.
- `scripts/score.py`: пример скоринга с online-признаками.
