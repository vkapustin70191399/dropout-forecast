import os

import pandas as pd


def find_file(*candidates):
    """отдаём первый существующий путь из списка или none."""
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def prepare(df):
    """чистим column и добавляем бинарную цель dropout (если есть target)."""
    df = df.copy()
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip()
    if "Target" in df.columns:
        df["dropout"] = (df["Target"] == "Dropout").astype(int)
    return df


def read_csv_any(source):
    """вычитываем CSV (путь, ссылку или приложенный файл). разделитель: сначала ';', затем ','."""
    for sep in (";", ","):
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, sep=sep, encoding="utf-8-sig")
        if df.shape[1] > 1:
            return prepare(df)
    raise ValueError("Не удалось определить разделитель в CSV-файле.")

URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
RANDOM_STATE = 42


def load_dataset():
    """Датасет UCI: по ссылке, при неудаче - локальный файл data.csv."""
    try:
        return read_csv_any(URL)
    except Exception:
        local = find_file("data.csv", os.path.join("data", "data.csv"))
        if local is None:
            raise
        return read_csv_any(local)