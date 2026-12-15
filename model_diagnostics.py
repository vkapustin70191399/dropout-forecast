# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Модуль расширенной диагностики моделей машинного обучения.
# Содержит функции расчёта дополнительных метрик (precision, recall, PR-AUC),
# анализа ошибок модели по направлениям и построения learning curves.
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, precision_recall_curve,
                             confusion_matrix, classification_report)
from typing import Dict, List, Tuple, Optional


def extended_metrics(y_true: np.ndarray, y_proba: np.ndarray,
                     threshold: float = 0.5) -> Dict:
    """Расширенный набор метрик бинарного классификатора.

    Возвращает словарь с метриками:
      - Accuracy, Precision, Recall, F1
      - ROC-AUC, PR-AUC (average precision)
      - Количество TP, FP, TN, FN
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "Accuracy": float(np.mean(y_pred == y_true)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_safe(y_true, y_proba)),
        "PR-AUC": float(average_precision_score(y_true, y_proba)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Порог": float(threshold),
    }


def roc_auc_safe(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Безопасный расчёт ROC-AUC с обработкой вырожденных случаев."""
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_proba))


def classification_report_dict(y_true: np.ndarray, y_proba: np.ndarray,
                                threshold: float = 0.5) -> Dict:
    """Возвращает classification_report в виде словаря."""
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    report = classification_report(y_true, y_pred, output_dict=True,
                                   zero_division=0)
    return report


def errors_by_course(df: pd.DataFrame, y_true: np.ndarray,
                     y_proba: np.ndarray, threshold: float = 0.5,
                     course_names: Optional[Dict] = None) -> pd.DataFrame:
    """Анализ ошибок модели по направлениям подготовки.

    Для каждого направления считает:
      - число студентов;
      - число отчисленных фактически;
      - число правильно предсказанных отчислений (TP);
      - число ложных тревог (FP);
      - число пропущенных отчислений (FN);
      - долю правильных прогнозов.
    """
    df = df.copy()
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    df = df.assign(
        fact=y_true,
        pred=y_pred,
        proba=y_proba,
        tp=((y_true == 1) & (y_pred == 1)).astype(int),
        fp=((y_true == 0) & (y_pred == 1)).astype(int),
        fn=((y_true == 1) & (y_pred == 0)).astype(int),
        tn=((y_true == 0) & (y_pred == 0)).astype(int),
    )

    agg = df.groupby("Course").agg(
        Студентов=("fact", "count"),
        Факт_отчисленных=("fact", "sum"),
        TP=("tp", "sum"),
        FP=("fp", "sum"),
        FN=("fn", "sum"),
        TN=("tn", "sum"),
        Средняя_вероятность=("proba", "mean"),
    ).reset_index()

    agg["Точность"] = ((agg["TP"] + agg["TN"]) /
                       agg["Студентов"].replace(0, np.nan)).round(3)
    agg["Полнота"] = (agg["TP"] /
                      agg["Факт_отчисленных"].replace(0, np.nan)).round(3)

    if course_names:
        agg["Направление"] = agg["Course"].map(
            lambda c: course_names.get(c, str(c)))
    else:
        agg["Направление"] = agg["Course"].astype(str)

    return agg.sort_values("Факт_отчисленных", ascending=False)


def precision_recall_at_thresholds(y_true: np.ndarray, y_proba: np.ndarray,
                                    thresholds: Optional[np.ndarray] = None
                                    ) -> pd.DataFrame:
    """Таблица precision/recall/F1 для разных порогов классификации."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if thresholds is None:
        thresholds = np.arange(0.1, 0.91, 0.05)

    rows = []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        rows.append({
            "Порог": round(float(thr), 2),
            "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "F1": float(f1_score(y_true, y_pred, zero_division=0)),
            "Отнесено к риску": int(y_pred.sum()),
        })
    return pd.DataFrame(rows)


def best_threshold_by_f1(y_true: np.ndarray, y_proba: np.ndarray,
                         thresholds: Optional[np.ndarray] = None) -> float:
    """Подбирает порог классификации, максимизирующий F1."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if thresholds is None:
        thresholds = np.arange(0.1, 0.91, 0.01)

    f1_scores = [f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
                 for t in thresholds]
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def learning_curve_summary(train_scores: List[float],
                            val_scores: List[float]) -> pd.DataFrame:
    """Сводная таблица learning curve: среднее и std по эпохам/итерациям."""
    df = pd.DataFrame({
        "Итерация": range(1, len(train_scores) + 1),
        "Train среднее": np.mean(train_scores, axis=0) if len(np.shape(train_scores)) > 1 else train_scores,
        "Val среднее": np.mean(val_scores, axis=0) if len(np.shape(val_scores)) > 1 else val_scores,
    })
    if len(np.shape(train_scores)) > 1:
        df["Train std"] = np.std(train_scores, axis=0)
        df["Val std"] = np.std(val_scores, axis=0)
    return df


def calibration_check(y_true: np.ndarray, y_proba: np.ndarray,
                      n_bins: int = 10) -> pd.DataFrame:
    """Проверка калибровки вероятностей: доля фактических отчислений
    в каждой корзине предсказанных вероятностей.

    Если модель хорошо откалибрована, то в корзине [0.4, 0.5)
    доля фактических отчислений должна быть около 0.45.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_proba >= lo) & (y_proba < hi)
        if i == n_bins - 1:
            mask = (y_proba >= lo) & (y_proba <= hi)
        n_in_bin = int(mask.sum())
        if n_in_bin == 0:
            continue
        frac_pos = float(y_true[mask].mean())
        mean_pred = float(y_proba[mask].mean())
        rows.append({
            "Диапазон вероятности": f"[{lo:.2f}, {hi:.2f}]",
            "Число студентов": n_in_bin,
            "Доля фактических отчислений": round(frac_pos, 3),
            "Средняя предсказанная вероятность": round(mean_pred, 3),
            "Разница (предсказание − факт)": round(mean_pred - frac_pos, 3),
        })
    return pd.DataFrame(rows)


def model_comparison_table(results: List[Dict]) -> pd.DataFrame:
    """Собирает список словарей с результатами моделей в единую таблицу
    для сравнения."""
    df = pd.DataFrame(results)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].round(3)
    return df