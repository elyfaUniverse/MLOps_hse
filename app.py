import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file):
    df = pd.read_csv(file)

    if "prediction" not in df:
        raise ValueError("В CSV нужен столбец prediction.")

    values = pd.to_numeric(df["prediction"], errors="coerce")
    values = values.to_numpy(dtype=float, na_value=np.nan)

    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Столбец prediction должен содержать конечные числа.")

    return pd.Series(values)


st.title("Цены объявлений Inside Airbnb")
st.write("Сравнение предсказаний на базовой и новой выборках.")

left, right = st.columns(2)
baseline_file = left.file_uploader("Базовая выборка", type="csv", key="baseline")
current_file = right.file_uploader("Новая выборка", type="csv", key="current")

if baseline_file is None or current_file is None:
    st.info("Загрузите два CSV со столбцом prediction.")
    st.stop()

try:
    baseline = read_predictions(baseline_file)
    current = read_predictions(current_file)
except ValueError as error:
    st.error(str(error))
    st.stop()

samples = {"Базовая": baseline, "Новая": current}

summary = pd.DataFrame({
    label: {
        "Число объектов": len(values),
        "Среднее": values.mean(),
        "Медиана": values.median(),
        "Минимум": values.min(),
        "Максимум": values.max(),
    }
    for label, values in samples.items()
}).T

st.dataframe(summary.round(2))

st.subheader("Распределение цен")
bins = np.histogram_bin_edges(pd.concat([baseline, current]), bins=15)

histogram = pd.DataFrame({
    "Верхняя граница интервала": bins[1:],
    **{
        label: 100 * np.histogram(values, bins=bins)[0] / len(values)
        for label, values in samples.items()
    },
})

st.bar_chart(
    histogram,
    x="Верхняя граница интервала",
    y=list(samples),
    y_label="Доля объектов, %",
    stack=False,
)

st.subheader("Сравнение процентилей")
q = np.linspace(0, 1, 21)

quantiles = pd.DataFrame({
    "Процентиль": q * 100,
    **{label: values.quantile(q).to_numpy() for label, values in samples.items()},
})

st.line_chart(quantiles, x="Процентиль", y=list(samples), y_label="Цена")