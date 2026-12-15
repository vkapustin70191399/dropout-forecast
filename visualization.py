# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Модуль унифицированных функций для построения графиков и визуализации
# результатов машинного обучения. Вызывается из eda.ipynb и training.ipynb.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             precision_recall_curve, average_precision_score)
from typing import Optional, List, Dict


# Настройки графики по умолчанию
def setup_plot_style():
    """Устанавливает единый стиль для всех графиков проекта."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12


def save_figure(fig, filename: str, out_dir: str = "results", dpi: int = 200):
    """Сохраняет фигуру в файл и закрывает её.

    Создаёт папку out_dir, если она не существует.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray,
                   title: str = "ROC-кривая",
                   save_path: Optional[str] = None) -> plt.Figure:
    """Построение ROC-кривой с площадью под кривой."""
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, name="Модель")
    ax.plot([0, 1], [0, 1], "k--", label="Случайный классификатор")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          labels: Optional[List[str]] = None,
                          title: str = "Матрица ошибок",
                          save_path: Optional[str] = None) -> plt.Figure:
    """Построение матрицы ошибок (confusion matrix)."""
    if labels is None:
        labels = ["Не отчислен", "Отчислен"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, ax=ax, cmap="Blues")
    ax.set_title(title)
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_feature_importance(importances: np.ndarray, feature_names: List[str],
                            top_n: int = 15,
                            title: str = "Важность признаков",
                            save_path: Optional[str] = None) -> plt.Figure:
    """Построение графика важности признаков (топ-N)."""
    imp = pd.Series(importances, index=feature_names).sort_values().tail(top_n)
    fig, ax = plt.subplots(figsize=(9, 6))
    imp.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Важность признака")
    ax.set_title(title)
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_forecast_by_course(fact: pd.Series, prognoz: pd.Series,
                            course_names: Optional[Dict] = None,
                            title: str = "Факт и прогноз по направлениям",
                            save_path: Optional[str] = None) -> plt.Figure:
    """Построение столбчатой диаграммы факта и прогноза по направлениям."""
    df = pd.DataFrame({"Факт": fact, "Прогноз": prognoz})
    if course_names:
        df.index = df.index.map(lambda c: course_names.get(c, str(c)))
    df = df.round(1)
    fig, ax = plt.subplots(figsize=(11, 6))
    df.plot(kind="bar", ax=ax)
    ax.set_ylabel("Число отчисленных, чел.")
    ax.set_xlabel("Направление обучения")
    ax.set_title(title)
    plt.xticks(rotation=60, ha="right")
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_dropout_by_course(share: pd.Series,
                           course_names: Optional[Dict] = None,
                           title: str = "Доля отчисленных по направлениям",
                           save_path: Optional[str] = None) -> plt.Figure:
    """Построение горизонтальной столбчатой диаграммы доли отчисленных."""
    if course_names:
        share.index = share.index.map(lambda c: course_names.get(c, str(c)))
    share = share.sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    share.plot(kind="barh", ax=ax, color="coral")
    ax.set_xlabel("Доля отчисленных")
    ax.set_ylabel("Направление обучения")
    ax.set_title(title)
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray,
                                title: str = "Precision-Recall кривая",
                                save_path: Optional[str] = None) -> plt.Figure:
    """Построение Precision-Recall кривой."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, linewidth=2, label=f"AP = {ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_probability_distribution(y_true: np.ndarray, y_proba: np.ndarray,
                                  title: str = "Распределение вероятностей",
                                  save_path: Optional[str] = None) -> plt.Figure:
    """Построение распределения предсказанных вероятностей по классам."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(y_proba[y_true == 0], bins=30, alpha=0.6, label="Не отчислен", color="green")
    ax.hist(y_proba[y_true == 1], bins=30, alpha=0.6, label="Отчислен", color="red")
    ax.set_xlabel("Предсказанная вероятность отчисления")
    ax.set_ylabel("Число студентов")
    ax.set_title(title)
    ax.legend()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_calibration_check(calibration_df: pd.DataFrame,
                           title: str = "Проверка калибровки вероятностей",
                           save_path: Optional[str] = None) -> plt.Figure:
    """Построение графика калибровки: предсказание vs факт."""
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(calibration_df))
    width = 0.35
    ax.bar(x - width/2, calibration_df["Средняя предсказанная вероятность"],
           width, label="Предсказание", color="steelblue")
    ax.bar(x + width/2, calibration_df["Доля фактических отчислений"],
           width, label="Факт", color="coral")
    ax.set_xlabel("Диапазон вероятности")
    ax.set_ylabel("Доля отчисленных")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(calibration_df["Диапазон вероятности"], rotation=45, ha="right")
    ax.legend()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_learning_curve(train_sizes: np.ndarray, train_scores: np.ndarray,
                        val_scores: np.ndarray,
                        title: str = "Learning curve",
                        save_path: Optional[str] = None) -> plt.Figure:
    """Построение learning curve: train vs validation."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train", color="steelblue")
    ax.fill_between(train_sizes,
                    train_scores.mean(axis=1) - train_scores.std(axis=1),
                    train_scores.mean(axis=1) + train_scores.std(axis=1),
                    alpha=0.2, color="steelblue")
    ax.plot(train_sizes, val_scores.mean(axis=1), "o-", label="Validation", color="coral")
    ax.fill_between(train_sizes,
                    val_scores.mean(axis=1) - val_scores.std(axis=1),
                    val_scores.mean(axis=1) + val_scores.std(axis=1),
                    alpha=0.2, color="coral")
    ax.set_xlabel("Размер обучающей выборки")
    ax.set_ylabel("Метрика качества")
    ax.set_title(title)