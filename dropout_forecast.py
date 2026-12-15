# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Что делает скрипт (запускать целиком, одним файлом):
#   1. Загружает датасет UCI (id 697) по прямой ссылке
#   2. Первичный анализ и график доли отчисленных по направлениям
#   3. Разбиение 80/20, baseline, базовые модели (наборы признаков А и Б)
#   4. Кросс-валидация базовых моделей
#   5. Подбор гиперпараметров (набор Б) + подобранные ранее параметры набора А
#   6. Улучшение модели: калибровка вероятностей и подбор порога
#   7. Прогноз количества отчисленных по направлениям
#   8. Сохранение модели, данных, таблиц и рисунков в папку results
#
# Все рисунки сохраняются в файлы, окна не открываются.
# =============================================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # рисуем только в файлы, чтобы окна не блокировали программу
import matplotlib.pyplot as plt
import joblib
import sklearn
from scipy.stats import randint, uniform, loguniform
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

warnings.filterwarnings("ignore")

# ------------------------------- Настройки ------------------------------------
URL = "https://archive.ics.uci.edu/static/public/697/data.csv"  # прямая ссылка
LOCAL_COPY = "data.csv"          # запасной вариант: файл рядом со скриптом
OUT_DIR = "results"              # сюда сохраняются все результаты
RANDOM_STATE = 42                # фиксируем случайность для воспроизводимости
N_ITER = int(os.environ.get("N_ITER", 15))  # число вариантов в случайном поиске

# Названия направлений на русском (по описанию датасета)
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
    data.columns = data.columns.str.strip()  # убираем пробелы и табуляции в названиях
    return data


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    path = lambda name: os.path.join(OUT_DIR, name)  # путь к файлу результатов

    print("Версии библиотек (для requirements.txt):")
    print("  pandas", pd.__version__, "| numpy", np.__version__,
          "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__,
          "| joblib", joblib.__version__)

    # ------------------------- 1. Загрузка и анализ -----------------------------
    print("\n[1/8] Загрузка данных и первичный анализ")
    df = load_data()
    print("Размер таблицы:", df.shape)
    print(df["Target"].value_counts())
    print(df.isna().sum().sum(), "пропусков;", df.duplicated().sum(), "дубликатов")

    # Бинарная цель: 1 - отчислен (Dropout), 0 - не отчислен (Graduate/Enrolled)
    df["dropout"] = (df["Target"] == "Dropout").astype(int)

    # Доля и число отчисленных по направлениям
    share = df.groupby("Course")["dropout"].agg(["mean", "count"])
    share.index = share.index.map(lambda c: COURSE_NAMES.get(c, str(c)))
    share = share.rename(columns={"mean": "Доля отчисленных", "count": "Число студентов"})
    print(share.sort_values("Доля отчисленных", ascending=False).round(3))
    share.sort_values("Доля отчисленных", ascending=False).round(3).to_csv(
        path("share_by_course.csv"), encoding="utf-8-sig")

    ax = share["Доля отчисленных"].sort_values().plot(kind="barh", figsize=(9, 6))
    ax.set_xlabel("Доля отчисленных")
    ax.set_ylabel("Направление обучения")
    ax.set_title("Доля отчисленных по направлениям")
    plt.tight_layout()
    plt.savefig(path("fig_dropout_by_course.png"), dpi=200)
    plt.close()

    # Наборы признаков: А - только данные при зачислении, Б - все признаки
    all_features = [c for c in df.columns if c not in ("Target", "dropout")]
    features_a = [c for c in all_features if not c.startswith("Curricular units")]
    features_b = all_features
    print("Признаков в наборе А:", len(features_a), "| в наборе Б:", len(features_b))
    sets = {"А": features_a, "Б": features_b}

    # ------------------------- 2. Разбиение 80/20 -------------------------------
    print("\n[2/8] Разбиение на обучающую и тестовую выборки")
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.2, stratify=df["dropout"], random_state=RANDOM_STATE)
    y_train, y_test = df.loc[train_idx, "dropout"], df.loc[test_idx, "dropout"]
    test_df = df.loc[test_idx]
    df.loc[train_idx].drop(columns=["dropout"]).to_csv(
        path("train_data.csv"), index=False, encoding="utf-8-sig")
    df.loc[test_idx].drop(columns=["dropout"]).to_csv(
        path("test_data.csv"), index=False, encoding="utf-8-sig")
    print("Обучающая:", len(train_idx), "| тестовая:", len(test_idx))

    def course_mae(proba):
        """MAE прогноза количества отчисленных по направлениям (в людях)."""
        t = pd.DataFrame({"course": test_df["Course"].values,
                          "fact": y_test.values,
                          "prognoz": np.asarray(proba)}).groupby("course").sum()
        return mean_absolute_error(t["fact"], t["prognoz"])

    def test_metrics(proba, thr=0.5):
        """Набор метрик на тестовой выборке."""
        pred = (np.asarray(proba) >= thr).astype(int)
        return {"Accuracy": accuracy_score(y_test, pred), "F1": f1_score(y_test, pred),
                "ROC-AUC": roc_auc_score(y_test, proba),
                "Факт, чел.": int(y_test.sum()),
                "Прогноз, чел.": round(float(np.sum(proba)), 1),
                "MAE по направлениям": course_mae(proba)}

    # ------------------------- 3. Baseline и базовые модели ---------------------
    print("\n[3/8] Baseline и базовые модели")
    # Baseline: средняя доля отчисленных по направлению (из обучающей выборки)
    rate_by_course = df.loc[train_idx].groupby("Course")["dropout"].mean()
    base_proba = test_df["Course"].map(rate_by_course).fillna(y_train.mean())
    base_row = {"Набор признаков": "-", "Модель": "Baseline (доля по направлению)"}
    base_row.update(test_metrics(base_proba.values))
    print("Baseline: MAE по направлениям =", round(course_mae(base_proba), 3),
          "| прогноз всего =", round(base_proba.sum(), 1), "| факт =", int(y_test.sum()))

    models = {
        "Логистическая регрессия": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)),
        "Случайный лес": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE),
        "Градиентный бустинг": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows = [base_row]
    for set_name, feats in sets.items():
        for name, model in models.items():
            m = clone(model).fit(df.loc[train_idx, feats], y_train)
            proba = m.predict_proba(df.loc[test_idx, feats])[:, 1]
            row = {"Набор признаков": set_name, "Модель": name}
            row.update(test_metrics(proba))
            rows.append(row)
    res_base = pd.DataFrame(rows).round(3)
    print(res_base.to_string(index=False))
    res_base.to_csv(path("results_baseline_models.csv"), index=False, encoding="utf-8-sig")

    # ------------------------- 4. Кросс-валидация -------------------------------
    print("\n[4/8] Кросс-валидация базовых моделей (5 блоков)")
    cv_rows = []
    for set_name, feats in sets.items():
        for name, model in models.items():
            r = cross_validate(clone(model), df.loc[train_idx, feats], y_train, cv=cv,
                               scoring=["accuracy", "f1", "roc_auc"])
            cv_rows.append({
                "Набор": set_name, "Модель": name,
                "Accuracy": f"{r['test_accuracy'].mean():.3f} ± {r['test_accuracy'].std():.3f}",
                "F1": f"{r['test_f1'].mean():.3f} ± {r['test_f1'].std():.3f}",
                "ROC-AUC": f"{r['test_roc_auc'].mean():.3f} ± {r['test_roc_auc'].std():.3f}"})
    res_cv = pd.DataFrame(cv_rows)
    print(res_cv.to_string(index=False))
    res_cv.to_csv(path("results_cross_validation.csv"), index=False, encoding="utf-8-sig")

    # ------------------------- 5. Подбор гиперпараметров ------------------------
    print("\n[5/8] Подбор гиперпараметров (набор Б, градиентный бустинг), это самый долгий этап")
    rs = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": randint(100, 500), "learning_rate": loguniform(0.01, 0.3),
         "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4)},
        n_iter=N_ITER, cv=cv, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1)
    rs.fit(df.loc[train_idx, features_b], y_train)
    best_params_b = {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else int(v))
                     for k, v in rs.best_params_.items()}  # приводим к обычным числам
    print("Лучшие параметры (набор Б):", best_params_b)
    print("ROC-AUC в кросс-валидации:", round(rs.best_score_, 3))
    with open(path("hyperparams.txt"), "w", encoding="utf-8") as f:
        f.write("Набор Б, градиентный бустинг: " + str(best_params_b) + "\n")
        f.write("Набор А, градиентный бустинг: " + str(GB_A_PARAMS) + "\n")
        f.write("Набор А, случайный лес: " + str(RF_A_PARAMS) + "\n")

    tuned = {
        ("А", "Градиентный бустинг (подобр.)"): GradientBoostingClassifier(
            random_state=RANDOM_STATE, **GB_A_PARAMS),
        ("А", "Случайный лес (подобр.)"): RandomForestClassifier(
            random_state=RANDOM_STATE, **RF_A_PARAMS),
        ("Б", "Градиентный бустинг (подобр.)"): clone(rs.best_estimator_),
    }
    tuned_rows = []
    for (set_name, name), model in tuned.items():
        feats = sets[set_name]
        r = cross_validate(clone(model), df.loc[train_idx, feats], y_train, cv=cv,
                           scoring=["accuracy", "f1", "roc_auc"])
        m = clone(model).fit(df.loc[train_idx, feats], y_train)
        proba = m.predict_proba(df.loc[test_idx, feats])[:, 1]
        row = {"Набор": set_name, "Модель": name,
               "CV ROC-AUC": f"{r['test_roc_auc'].mean():.3f} ± {r['test_roc_auc'].std():.3f}"}
        row.update(test_metrics(proba))
        tuned_rows.append(row)
    res_tuned = pd.DataFrame(tuned_rows).round(3)
    print(res_tuned.to_string(index=False))
    res_tuned.to_csv(path("results_tuned_models.csv"), index=False, encoding="utf-8-sig")

    # ------------------------- 6. Улучшение модели ------------------------------
    print("\n[6/8] Улучшение: калибровка вероятностей и подбор порога")
    best_model = clone(tuned[("Б", "Градиентный бустинг (подобр.)")])
    Xtr, Xte = df.loc[train_idx, features_b], df.loc[test_idx, features_b]
    best_model.fit(Xtr, y_train)

    # Калибровка (изотоническая регрессия) приближает вероятности к реальным частотам
    cal_model = CalibratedClassifierCV(clone(best_model), method="isotonic", cv=5)
    cal_model.fit(Xtr, y_train)

    # Порог по F1 подбираем на внеблочных предсказаниях обучающей выборки
    oof = cross_val_predict(clone(cal_model), Xtr, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    thresholds = np.arange(0.2, 0.71, 0.01)
    best_thr = float(thresholds[np.argmax([f1_score(y_train, oof >= t) for t in thresholds])])
    print("Оптимальный порог:", round(best_thr, 2))

    improve_rows = []
    for label, m, thr in (("До улучшения", best_model, 0.5),
                          ("После калибровки", cal_model, 0.5),
                          ("Калибровка + порог", cal_model, best_thr)):
        p = m.predict_proba(Xte)[:, 1]
        row = {"Вариант": label, "Порог": round(thr, 2)}
        row.update(test_metrics(p, thr))
        improve_rows.append(row)
    res_improve = pd.DataFrame(improve_rows).round(3)
    print(res_improve.to_string(index=False))
    res_improve.to_csv(path("results_improvement.csv"), index=False, encoding="utf-8-sig")

    # ------------------------- 7. Прогноз по направлениям -----------------------
    print("\n[7/8] Прогноз количества отчисленных по направлениям (тестовая выборка)")
    final_proba = cal_model.predict_proba(Xte)[:, 1]
    final_pred = (final_proba >= best_thr).astype(int)
    by_course = pd.DataFrame({"course": test_df["Course"].values,
                              "Факт": y_test.values,
                              "Прогноз": final_proba,
                              "Baseline": base_proba.values}).groupby("course").sum()
    by_course["Студентов в тесте"] = test_df.groupby("Course").size()
    by_course.index = by_course.index.map(lambda c: COURSE_NAMES.get(c, str(c)))
    by_course = by_course.round(1)
    print(by_course.to_string())
    by_course.to_csv(path("forecast_by_course.csv"), encoding="utf-8-sig")

    ax = by_course[["Факт", "Прогноз"]].plot(kind="bar", figsize=(11, 6))
    ax.set_ylabel("Число отчисленных, чел.")
    ax.set_xlabel("Направление обучения")
    ax.set_title("Факт и прогноз количества отчисленных по направлениям (тест)")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    plt.savefig(path("fig_forecast_by_course.png"), dpi=200)
    plt.close()

    # ------------------------- 8. Рисунки и сохранение --------------------------
    print("\n[8/8] Рисунки и сохранение модели")
    ConfusionMatrixDisplay.from_predictions(
        y_test, final_pred, display_labels=["Не отчислен", "Отчислен"])
    plt.title("Матрица ошибок на тестовой выборке")
    plt.savefig(path("fig_confusion_matrix.png"), dpi=200)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, final_proba)
    plt.title("ROC-кривая на тестовой выборке")
    plt.savefig(path("fig_roc.png"), dpi=200)
    plt.close()

    imp = pd.Series(best_model.feature_importances_, index=features_b).sort_values().tail(15)
    imp.plot(kind="barh", figsize=(9, 6))
    plt.xlabel("Важность признака")
    plt.title("Важность признаков (топ-15)")
    plt.tight_layout()
    plt.savefig(path("fig_feature_importance.png"), dpi=200)
    plt.close()

    # Модель сохраняется вместе со списком признаков и порогом
    joblib.dump({"model": cal_model, "features": features_b, "threshold": best_thr},
                path("model.joblib"))
    print("Модель сохранена:", path("model.joblib"))
    print("\nГОТОВО. Все файлы лежат в папке:", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
