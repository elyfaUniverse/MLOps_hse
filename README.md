# MLOps-проект

Учебный проект по MLOps: обучение модели машинного обучения
на данных из S3 и получение предсказаний через API.

## Задача

Проект предсказывает цену объявления Inside Airbnb по местоположению,
характеристикам жилья и типу размещения. Целевая переменная — `price`.

## Данные

Данные проекта Inside Airbnb загружаются из s3://mlops26-course-bucket/prepared/train.csv через boto3

## План проекта

1. Загрузить данные из S3 и обучить модель.
2. Объединить предобработку и модель в sklearn Pipeline.
3. Настроить обучение в Docker-контейнере.
4. Создать API для получения предсказаний.
5. Объединить обучение и API с помощью Docker Compose.

## Структура проекта

- `01_training.ipynb` — загрузка данных, обучение и оценка модели.
- `02_pipeline.ipynb` — сборка Pipeline и проверка его после сохранения.
- `train.py` и `Dockerfile.train` — обучение в контейнере.
- `api.py` и `Dockerfile.api` — сервис FastAPI для предсказаний.
- `requirements.txt` и `requirements-api.txt` — зависимости обучения и API.
- `compose.yaml` — порядок запуска сервисов и общий Docker volume.
- `.env.example` — шаблон настроек S3.

## Настройка S3 и запуск

Скопируйте `.env.example` в `.env` и заполните `AWS_ACCESS_KEY_ID`
и `AWS_SECRET_ACCESS_KEY`. Запустите Docker Desktop, затем из корня проекта
выполните:

```powershell
docker compose up --build
```

Сервис `train` загрузит CSV из S3, обучит модель и сохранит `model.pkl`
в volume `model_data`. После успешного окончания обучения сервис `api`
загрузит модель из этого volume. Документация API доступна по адресу
[http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs).

## Пример запроса

Пока Compose работает, откройте второй терминал PowerShell:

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

API возвращает прогноз в поле `price`.

## Остановка

```powershell
docker compose down
```
