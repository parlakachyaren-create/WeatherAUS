"""Загрузка WeatherAUS для ноутбуков и приложения."""

from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "weatherAUS.csv"
COLUMNS = {
    "Date", "Location", "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustDir", "WindGustSpeed", "WindDir9am", "WindDir3pm", "WindSpeed9am",
    "WindSpeed3pm", "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm", "RainToday", "RainTomorrow",
}


def load_weather(path: Path = DATA_PATH) -> pd.DataFrame:
    """Читает данные без заполнения пропусков и проверяет формат наблюдений."""
    if not path.is_file():
        raise FileNotFoundError(f"Помести weatherAUS.csv в папку {path.parent}")

    data = pd.read_csv(path, encoding="utf-8")
    if data.empty:
        raise ValueError("В weatherAUS.csv нет наблюдений.")
    if set(data.columns) != COLUMNS:
        missing = sorted(COLUMNS - set(data.columns))
        extra = sorted(set(data.columns) - COLUMNS)
        raise ValueError(f"Отсутствуют столбцы: {missing}. Лишние столбцы: {extra}.")

    data["Date"] = pd.to_datetime(data["Date"], format="%Y-%m-%d")
    if data[["Date", "Location"]].isna().any().any():
        raise ValueError("У части наблюдений отсутствует дата или станция.")
    if data.duplicated(["Date", "Location"]).any():
        raise ValueError("Для одной даты и станции найдено несколько наблюдений.")
    if set(data["RainTomorrow"].dropna()) != {"Yes", "No"}:
        raise ValueError("Проверь метки RainTomorrow. Ожидаются Yes, No и пропуски.")
    return data
