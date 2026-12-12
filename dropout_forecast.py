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


def analyze(df, path):
    """Первичный анализ: доля отчисленных по направлениям + график и csv."""
    print("Размер таблицы:", df.shape)
    print(df["Target"].value_counts())
    print(df.isna().sum().sum(), "пропусков;", df.duplicated().sum(), "дубликатов")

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


def split_and_helpers(df, path):
    """Разбиение 80/20, сохранение выборок и вспомогательные метрики."""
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

    return train_idx, test_idx, y_train, y_test, test_df, course_mae, test_metrics


def compare_baseline_models(df, train_idx, test_idx, y_train, y_test, test_df,
                            course_mae, test_metrics, path):
    """Baseline (доля по направлению) + три базовые модели на наборах А и Б."""
    print("\n[3/8] Baseline и базовые модели")
    all_features = [c for c in df.columns if c not in ("Target", "dropout")]
    features_a = [c for c in all_features if not c.startswith("Curricular units")]
    features_b = all_features
    print("Признаков в наборе А:", len(features_a), "| в наборе Б:", len(features_b))
    sets = {"А": features_a, "Б": features_b}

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
    return sets, models, base_proba


def cross_validation(df, train_idx, y_train, sets, models, path):
    """Кросс-валидация базовых моделей (5 блоков)."""
    print("\n[4/8] Кросс-валидация базовых моделей (5 блоков)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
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
    return cv


def tune_hyperparameters(df, train_idx, y_train, test_idx, sets, cv, test_metrics, path):
    """RandomizedSearchCV для набора Б + оценка подобранных моделей."""
    print("\n[5/8] Подбор гиперпараметров (набор Б, градиентный бустинг), это самый долгий этап")
    features_b = sets["Б"]
    rs = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": randint(100, 500), "learning_rate": loguniform(0.01, 0.3),
         "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4)},
        n_iter=N_ITER, cv=cv, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1)
    rs.fit(df.loc[train_idx, features_b], y_train)
    best_params_b = {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else int(v))
                     for k, v in rs.best_params_.items()}
    print("Лучшие параметры (набор Б):", best_params_b)
    print("ROC-AUC в кросс-валидации:", round(rs.best_score_, 3))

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
    return tuned, best_params_b


def improve_model(df, train_idx, y_train, test_idx, sets, tuned, cv, test_metrics, path):
    """Калибровка вероятностей + подбор порога по F1 на out-of-fold."""
    print("\n[6/8] Улучшение: калибровка вероятностей и подбор порога")
    features_b = sets["Б"]
    best_model = clone(tuned[("Б", "Градиентный бустинг (подобр.)")])
    Xtr, Xte = df.loc[train_idx, features_b], df.loc[test_idx, features_b]
    best_model.fit(Xtr, y_train)

    cal_model = CalibratedClassifierCV(clone(best_model), method="isotonic", cv=5)
    cal_model.fit(Xtr, y_train)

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
    return best_model, cal_model, best_thr


def forecast_by_course(test_df, y_test, cal_model, best_thr, base_proba, path):
    """Таблица и график «факт vs прогноз» по направлениям."""
    print("\n[7/8] Прогноз количества отчисленных по направлениям (тестовая выборка)")
    final_proba = cal_model.predict_proba(
        test_df[[c for c in test_df.columns if c not in ("Target", "dropout")]])[:, 1]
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
    return final_proba, final_pred


def plot_confusion_matrix(y_test, final_pred, path):
    """Матрица ошибок на тестовой выборке."""
    print("\n[8/8] Рисунки и сохранение модели")
    ConfusionMatrixDisplay.from_predictions(
        y_test, final_pred, display_labels=["Не отчислен", "Отчислен"])
    plt.title("Матрица ошибок на тестовой выборке")
    plt.savefig(path("fig_confusion_matrix.png"), dpi=200)
    plt.close()


def plot_roc_curve(y_test, final_proba, path):
    """ROC-кривая на тестовой выборке."""
    RocCurveDisplay.from_predictions(y_test, final_proba)
    plt.title("ROC-кривая на тестовой выборке")
    plt.savefig(path("fig_roc.png"), dpi=200)
    plt.close()


def plot_feature_importance(best_model, features_b, path):
    """Топ-15 важных признаков."""
    imp = pd.Series(best_model.feature_importances_,
                    index=features_b).sort_values().tail(15)
    imp.plot(kind="barh", figsize=(9, 6))
    plt.xlabel("Важность признака")
    plt.title("Важность признаков (топ-15)")
    plt.tight_layout()
    plt.savefig(path("fig_feature_importance.png"), dpi=200)
    plt.close()


def save_model(cal_model, features_b, best_thr, path):
    """Сохраняет модель с признаками и порогом в results/model.joblib."""
    joblib.dump({"model": cal_model, "features": features_b, "threshold": best_thr},
                path("model.joblib"))
    print("Модель сохранена:", path("model.joblib"))
    print("\nГОТОВО. Все файлы лежат в папке:", os.path.abspath(OUT_DIR))


def save_hyperparameters(best_params_b, path):
    """Текстовый отчёт с параметрами всех подобранных моделей."""
    with open(path("hyperparams.txt"), "w", encoding="utf-8") as f:
        f.write("Набор Б, градиентный бустинг: " + str(best_params_b) + "\n")
        f.write("Набор А, градиентный бустинг: " + str(GB_A_PARAMS) + "\n")
        f.write("Набор А, случайный лес: " + str(RF_A_PARAMS) + "\n")


def main():
    """Полный конвейер: загрузка, анализ, модели, улучшение, прогноз, сохранение."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = lambda name: os.path.join(OUT_DIR, name)

    print("Версии библиотек (для requirements.txt):")
    print("  pandas", pd.__version__, "| numpy", np.__version__,
          "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__,
          "| joblib", joblib.__version__)

    print("\n[1/8] Загрузка данных и первичный анализ")
    df = load_data()
    df["dropout"] = (df["Target"] == "Dropout").astype(int)
    analyze(df, path)

    print("\n[2/8] Разбиение на обучающую и тестовую выборки")
    (train_idx, test_idx, y_train, y_test,
     test_df, course_mae, test_metrics) = split_and_helpers(df, path)

    sets, models, base_proba = compare_baseline_models(
        df, train_idx, test_idx, y_train, y_test, test_df, course_mae, test_metrics, path)

    cv = cross_validation(df, train_idx, y_train, sets, models, path)

    tuned, best_params_b = tune_hyperparameters(
        df, train_idx, y_train, test_idx, sets, cv, test_metrics, path)

    save_hyperparameters(best_params_b, path)

    best_model, cal_model, best_thr = improve_model(
        df, train_idx, y_train, test_idx, sets, tuned, cv, test_metrics, path)

    final_proba, final_pred = forecast_by_course(
        test_df, y_test, cal_model, best_thr, base_proba, path)

    plot_confusion_matrix(y_test, final_pred, path)
    plot_roc_curve(y_test, final_proba, path)
    plot_feature_importance(best_model, sets["Б"], path)
    save_model(cal_model, sets["Б"], best_thr, path)


if __name__ == "__main__":
    main()


# -----------------------------------------------------------------------------
# Что сохраняется в results/:
#   share_by_course.csv            — доля отчисленных по направлениям
#   fig_dropout_by_course.png      — график доли отчисленных
#   train_data.csv, test_data.csv  — обучающая и тестовая выборки
#   results_baseline_models.csv    — сравнение базовых моделей
#   results_cross_validation.csv   — кросс-валидация
#   results_tuned_models.csv       — модели с подобранными параметрами
#   results_improvement.csv        — эффект калибровки и порога
#   forecast_by_course.csv         — прогноз по направлениям
#   fig_forecast_by_course.png     — график «факт vs прогноз»
#   fig_confusion_matrix.png       — матрица ошибок
#   fig_roc.png                    — ROC-кривая
#   fig_feature_importance.png     — важность признаков
#   hyperparams.txt                — параметры подобранных моделей
#   model.joblib                   — обученная модель (model + features + threshold)
# -----------------------------------------------------------------------------