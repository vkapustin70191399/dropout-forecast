import os
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, mean_absolute_error,
                             roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")  # рисуем только в файлы, окна не открываются
warnings.filterwarnings("ignore")

# ------------------------------- Настройки ------------------------------------
URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
LOCAL_COPY = "data.csv"
OUT_DIR = "results"
RANDOM_STATE = 42
N_ITER = int(os.environ.get("N_ITER", 15))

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

GB_A_PARAMS = {"learning_rate": 0.012184, "max_depth": 5,
               "n_estimators": 472, "subsample": 0.8404}
RF_A_PARAMS = {"max_depth": 10, "max_features": 0.20796,
               "min_samples_leaf": 9, "n_estimators": 515}


def load_data():
    """Загрузка данных: сначала по ссылке, при неудаче - локальный файл data.csv."""
    try:
        data = pd.read_csv(URL, sep=None, engine="python")
        print("Данные загружены по ссылке.")
    except Exception as err:
        print("Не удалось скачать по ссылке (", err, ")\nПробую файл", LOCAL_COPY)
        data = pd.read_csv(LOCAL_COPY, sep=None, engine="python")
    data.columns = data.columns.str.strip()
    return data


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Версии библиотек (для requirements.txt):")
    print("  pandas", pd.__version__, "| numpy", np.__version__,
          "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__,
          "| joblib", joblib.__version__)


if __name__ == "__main__":
    main()