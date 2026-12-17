# MLOps-проект — прогноз цены объявления Inside Airbnb

## Задача

Проект предсказывает цену объявления (`price`) по местоположению,
характеристикам жилья и типу размещения. Обучение читает данные из S3,
а FastAPI принимает характеристики одного объявления и возвращает прогноз.

## Данные

Используется учебный срез Inside Airbnb из `s3://mlops26-course-bucket/prepared/train.csv`.
В проверенном CSV — 5 724 объявления и 13 столбцов. Все объявления уникальны
по `listing_id` и относятся к снимку от 21 марта 2026 года.

Для прогноза используются десять признаков. `listing_id` служит идентификатором,
а `snapshot_date` в этом срезе одинакова для всех строк. Оба столбца исключены
из признаков модели.

## Модель и качество

Данные разделены на обучение и тест в пропорции 80/20 с `random_state=42`:
4 579 строк для обучения и 1 145 для теста. В Pipeline числовые пропуски
заполняются медианами, категориальные признаки кодируются с помощью
`OneHotEncoder`. Завершающий шаг — `RandomForestRegressor`. Предобработка
обучается только на обучающей выборке.

| Модель | MAE | RMSE |
| --- | ---: | ---: |
| Медиана обучающих цен | 133,75 | 324,77 |
| Случайный лес | 105,95 | 330,73 |

Случайный лес выбран по MAE: средняя абсолютная ошибка снизилась на 20,8%.
RMSE при этом выросла. Результаты относятся к объявлениям из одного снимка.

## Структура проекта

| Файл | Назначение |
| --- | --- |
| `01_training.ipynb` | Загрузка данных, анализ признаков, обучение и сравнение с медианой |
| `02_pipeline.ipynb` | Сборка Pipeline, сохранение и проверка предсказаний после загрузки |
| `train.py`, `Dockerfile.train` | Обучение и сохранение модели в контейнере |
| `api.py`, `Dockerfile.api` | Загрузка обученной модели и выдача прогноза через FastAPI |
| `requirements.txt`, `requirements-api.txt` | Зависимости обучения и API |
| `compose.yaml` | Конфигурация сервисов и общего Docker volume |
| `.env.example` | Шаблон настроек для доступа к S3 |
| `.gitignore`, `.dockerignore` | Исключения для локальных файлов и контекста сборки |

## Настройка S3

Для запуска нужны Docker Desktop с Docker Compose и действующие ключи доступа
к учебному бакету. В терминале из корня проекта создайте `.env`, если его ещё нет:

```powershell
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env'
}
```

В `.env` заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.
Имя бакета, ключ объекта, адрес Yandex Object Storage и регион уже указаны
в шаблоне. Compose передаёт настройки сервису `train` при запуске.
Файл `.env` исключён из Git и из контекста сборки Docker.

## Запуск через Docker Compose

Откройте Docker Desktop и выполните из корня проекта:

```powershell
docker compose up --build
```

1. Сервис `train` читает CSV из S3, обучает Pipeline, выводит MAE и RMSE
   и сохраняет `/artifacts/model.pkl` в volume `model_data`.
2. После завершения `train` с кодом `0` запускается `api`. При старте он
   загружает модель из того же volume, подключённого в режиме чтения.
3. FastAPI принимает запросы на `http://127.0.0.1:8001`. В контейнере сервер
   слушает порт `8000`.

Проверить состояние можно из второго терминала:

```powershell
docker compose ps -a
```

После успешного запуска ожидаются `Exited (0)` у `train` и `Up` у `api`.
`model.pkl` создаётся при запуске и не хранится в Git.

## Запрос к API

Откройте [Swagger UI](http://127.0.0.1:8001/docs) или отправьте запрос
`POST /predict` из PowerShell. Поля `bathrooms`, `bedrooms`, `beds` и
`minimum_nights` можно опустить или передать как `null`. Pipeline заполнит
пропуски обученными медианами.

```powershell
$body = @'
{
  "latitude": 51.653,
  "longitude": -0.200,
  "accommodates": 2,
  "bathrooms": null,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Barnet",
  "property_type": "Entire bungalow",
  "room_type": "Entire home/apt"
}
'@

Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8001/predict' -ContentType 'application/json' -Body $body
```

При успехе API возвращает HTTP `200` и JSON с ценой. Пример ответа:

```json
{"price": 190.7064}
```

## Локальный запуск ноутбуков

Для запуска ноутбуков в VS Code нужны Python 3.12, расширение Jupyter и настроенный `.env`.
Для нового окружения выполните из корня проекта:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
.\.venv\Scripts\python.exe -m ipykernel install --user --name mlops-hse --display-name "Python (MLOps HSE)"
```

Откройте нужный ноутбук, выберите ядро `Python (MLOps HSE)` и запустите ячейки
сверху вниз. Для запуска проекта через Docker отдельная настройка ядра не нужна.

## Остановка

```powershell
docker compose down
```

Команда останавливает сервисы. Модель остаётся в именованном volume `model_data`.

## Streamlit

Приложение сравнивает прогнозы цен для двух выборок объявлений Inside Airbnb.

**Сводная статистика и распределение прогнозов**

![Таблица статистик и распределение прогнозов для базовой и новой выборок](docs/images/streamlit-distribution.png)

**Сравнение процентилей**

![График процентилей прогнозируемых цен для двух выборок](docs/images/streamlit-percentiles.png)
