import os

import pandas as pd

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV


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

# названия направлений по описанию датасета UCI
COURSE_NAMES = {
    33: "Технологии производства биотоплива", 171: "Анимация и мультимедийный дизайн",
    8014: "Социальная работа (вечернее)", 9003: "Агрономия",
    9070: "Коммуникационный дизайн", 9085: "Ветеринарное сестринское дело",
    9119: "Информатика (инженерия)", 9130: "Коневодство",
    9147: "Менеджмент", 9238: "Социальная работа",
    9254: "Туризм", 9500: "Сестринское дело",
    9556: "Гигиена полости рта", 9670: "Реклама и маркетинг",
    9773: "Журналистика и коммуникации", 9853: "Базовое образование",
    9991: "Менеджмент (вечернее)",
}


def course_label(code):
    return COURSE_NAMES.get(code, str(code))

def feature_sets(df):
    """Набор А - только данные при зачислении, набор Б - все признаки."""
    all_features = [c for c in df.columns if c not in ("Target", "dropout")]
    features_a = [c for c in all_features if not c.startswith("Curricular units")]
    return {"А: данные при зачислении": features_a, "Б: все признаки": all_features}

def train_model(df, features, n_estimators=300, learning_rate=0.05, max_depth=3,
                calibrate=True, threshold=0.5, test_size=0.2):
    """Обучает градиентный бустинг с опциональной калибровкой вероятностей."""
    train_idx, test_idx = train_test_split(
        df.index, test_size=test_size, stratify=df["dropout"], random_state=RANDOM_STATE)
    base = GradientBoostingClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate,
        max_depth=max_depth, random_state=RANDOM_STATE)
    model = CalibratedClassifierCV(base, method="isotonic", cv=5) if calibrate else base
    model.fit(df.loc[train_idx, features], df.loc[train_idx, "dropout"])
    test_df = df.loc[test_idx]
    proba = model.predict_proba(test_df[features])[:, 1]
    bundle = {"model": model, "features": features, "threshold": float(threshold)}
    return bundle, test_df, proba

def predict_proba(bundle, df):
    """Вероятность отчисления для каждого студента. Проверяет наличие столбцов."""
    def clean(name):
        return str(name).replace("\ufeff", "").strip()

    available = {clean(c): c for c in df.columns}
    missing = [f for f in bundle["features"] if clean(f) not in available]
    if missing:
        names = [clean(m) for m in missing]
        raise ValueError("В файле не хватает столбцов: " + ", ".join(names[:8])
                         + (" и др." if len(names) > 8 else ""))
    X = df[[available[clean(f)] for f in bundle["features"]]].copy()
    X.columns = bundle["features"]
    return bundle["model"].predict_proba(X)[:, 1]


def forecast_table(df, proba):
    """Таблица по направлениям: число студентов, прогноз и (если есть) факт."""
    t = pd.DataFrame({"Course": df["Course"].values, "Прогноз": np.asarray(proba)})
    if "dropout" in df.columns:
        t["Факт"] = df["dropout"].values
    out = t.groupby("Course").sum()
    out["Студентов"] = t.groupby("Course").size()
    out.index = [course_label(c) for c in out.index]
    out.index.name = "Направление"
    cols = ["Студентов"] + (["Факт"] if "Факт" in out.columns else []) + ["Прогноз"]
    return out[cols].round(1)