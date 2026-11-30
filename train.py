import os
import pickle
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_COLS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_COLS = [
    "neighbourhood_cleansed", "property_type", "room_type",
]


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"],
        config=Config(s3={"addressing_style": "virtual"}),
    )
    response = s3.get_object(Bucket=bucket, Key=key)

    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def build_pipeline():
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLS),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL_COLS,
        ),
    ])

    return Pipeline([
        ("preprocess", preprocessor),
        (
            "model",
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        ),
    ])


def main():
    load_dotenv(".env")
    df = read_s3_csv(os.environ["S3_BUCKET"], os.environ["S3_KEY"])
    print("Размер данных:", df.shape)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print(f"MAE:  {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = model_path.with_suffix(".pkl.tmp")
    with temp_path.open("wb") as file:
        pickle.dump(pipeline, file)
    temp_path.replace(model_path)

    print("Модель сохранена:", model_path.resolve())


if __name__ == "__main__":
    main()