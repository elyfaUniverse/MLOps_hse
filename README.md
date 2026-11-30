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

## Запуск обучения

Скопируйте `.env.example` в `.env` и заполните `AWS_ACCESS_KEY_ID`
и `AWS_SECRET_ACCESS_KEY`. Запустите Docker Desktop и выполните
в корне проекта:

```powershell
docker compose up --build --exit-code-from train train
```

Сервис `train` загружает данные из S3, обучает модель, выводит MAE и RMSE
и сохраняет `model.pkl` в Docker volume `model_data`.

После завершения обучения проверьте файл:

```powershell
docker compose run --rm --no-deps train ls -lh /artifacts/model.pkl
```
