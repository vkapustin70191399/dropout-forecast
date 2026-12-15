# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Модуль с логикой интеллектуального сервиса (без интерфейса):
# загрузка данных, подготовка, прогноз, обучение и оценка модели.
# Интерфейс находится в main.py.
# =============================================================================

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
RANDOM_STATE = 42

# Названия направлений на русском (по описанию датасета UCI)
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


def find_file(*candidates):
    """Возвращает первый существующий путь из списка или None."""
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def prepare(df):
    """Чистит названия столбцов и добавляет бинарную цель dropout (если есть Target)."""
    df = df.copy()
    # Убираем невидимый символ BOM (\ufeff) и пробелы в названиях столбцов
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip()
    if "Target" in df.columns:
        df["dropout"] = (df["Target"] == "Dropout").astype(int)
    return df


def read_csv_any(source):
    """Читает CSV (путь, ссылка или загруженный файл). Разделитель: сначала ';', затем ','."""
    for sep in (";", ","):
        if hasattr(source, "seek"):
            source.seek(0)  # возвращаемся в начало загруженного файла
        df = pd.read_csv(source, sep=sep, encoding="utf-8-sig")
        if df.shape[1] > 1:
            return prepare(df)
    raise ValueError("Не удалось определить разделитель в CSV-файле.")


def load_dataset():
    """Датасет UCI: по ссылке, при неудаче - локальный файл data.csv."""
    try:
        return read_csv_any(URL)
    except Exception:
        local = find_file("data.csv", os.path.join("data", "data.csv"))
        if local is None:
            raise
        return read_csv_any(local)


def feature_sets(df):
    """Набор А - только данные при зачислении, набор Б - все признаки."""
    all_features = [c for c in df.columns if c not in ("Target", "dropout")]
    features_a = [c for c in all_features if not c.startswith("Curricular units")]
    return {"А: данные при зачислении": features_a, "Б: все признаки": all_features}


def course_label(code):
    return COURSE_NAMES.get(code, str(code))


def load_bundle(path):
    """Загружает сохраненную модель: словарь {model, features, threshold}."""
    return joblib.load(path)


def predict_proba(bundle, df):
    """Вероятность отчисления для каждого студента. Проверяет наличие столбцов."""
    # Сопоставляем столбцы по «очищенным» названиям (без BOM и лишних пробелов),
    # потому что модель могла быть обучена на названиях с невидимыми символами
    def clean(name):
        return str(name).replace("\ufeff", "").strip()

    available = {clean(c): c for c in df.columns}
    missing = [f for f in bundle["features"] if clean(f) not in available]
    if missing:
        names = [clean(m) for m in missing]
        raise ValueError("В файле не хватает столбцов: " + ", ".join(names[:8])
                         + (" и др." if len(names) > 8 else ""))
    X = df[[available[clean(f)] for f in bundle["features"]]].copy()
    X.columns = bundle["features"]  # имена как при обучении модели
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


def evaluate(df, proba, threshold):
    """Метрики качества (только если в данных есть фактический статус Target)."""
    if "dropout" not in df.columns:
        return None
    y = df["dropout"].values
    pred = (np.asarray(proba) >= threshold).astype(int)
    table = forecast_table(df, proba)
    return {"Accuracy": accuracy_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, proba),
            "Факт, чел.": int(y.sum()), "Прогноз, чел.": float(np.sum(proba)),
            "MAE по направлениям, чел.": mean_absolute_error(table["Факт"], table["Прогноз"])}


def risk_list(df, proba, top=20):
    """Студенты с наибольшей вероятностью отчисления."""
    r = pd.DataFrame({"Направление": df["Course"].map(course_label).values,
                      "Вероятность отчисления, %": (np.asarray(proba) * 100).round(1)},
                     index=df.index)
    if "dropout" in df.columns:
        r["Фактически отчислен"] = np.where(df["dropout"] == 1, "да", "нет")
    return r.sort_values("Вероятность отчисления, %", ascending=False).head(top)


def train_model(df, features, n_estimators=300, learning_rate=0.05, max_depth=3,
                calibrate=True, threshold=0.5, test_size=0.2):
    """Обучает градиентный бустинг; возвращает (bundle, метрики, тестовая часть, прогноз)."""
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
    return bundle, evaluate(test_df, proba, threshold), test_df, proba


def save_bundle(bundle, path):
    joblib.dump(bundle, path)
