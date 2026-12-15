# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Модуль проверки качества данных (data validation).
# Вызывается из eda.ipynb и training.ipynb для верификации структуры
# и целостности данных перед обучением модели.
# =============================================================================

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


# Ожидаемые столбцы датасета UCI id 697
EXPECTED_COLUMNS = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance", "Previous qualification", "Previous qualification (grade)",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation", "Admission grade",
    "Displaced", "Educational special needs", "Debtor", "Tuition fees up to date",
    "Gender", "Scholarship holder", "Age at enrollment", "International",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
    "GDP", "Unemployment rate", "Inflation rate", "Target",
]

# Минимально допустимые и максимальные значения для числовых признаков
NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Application order": (1, 9),
    "Previous qualification (grade)": (0, 200),
    "Admission grade": (0, 200),
    "Age at enrollment": (17, 70),
    "Curricular units 1st sem (enrolled)": (0, 20),
    "Curricular units 1st sem (approved)": (0, 20),
    "Curricular units 1st sem (grade)": (0, 20),
    "Curricular units 2nd sem (enrolled)": (0, 20),
    "Curricular units 2nd sem (approved)": (0, 20),
    "Curricular units 2nd sem (grade)": (0, 20),
}


def check_required_columns(df: pd.DataFrame,
                           required: Optional[List[str]] = None) -> Dict:
    """Проверяет наличие всех обязательных столбцов в DataFrame.

    Возвращает словарь с ключами:
      - missing: список отсутствующих столбцов
      - extra: список лишних столбцов
      - is_valid: True, если все обязательные столбцы присутствуют
    """
    required = required or EXPECTED_COLUMNS
    actual = set(df.columns)
    expected = set(required)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    return {
        "missing": missing,
        "extra": extra,
        "is_valid": len(missing) == 0,
    }


def check_missing_values(df: pd.DataFrame) -> Dict:
    """Подсчитывает пропуски по каждому столбцу и общее их число."""
    missing_per_col = df.isna().sum()
    total = int(missing_per_col.sum())
    cols_with_missing = missing_per_col[missing_per_col > 0].to_dict()
    return {
        "total_missing": total,
        "columns_with_missing": cols_with_missing,
        "is_valid": total == 0,
    }


def check_duplicates(df: pd.DataFrame) -> Dict:
    """Подсчитывает полные дубликаты строк."""
    n_dup = int(df.duplicated().sum())
    return {
        "duplicates": n_dup,
        "is_valid": n_dup == 0,
    }


def check_numeric_bounds(df: pd.DataFrame,
                         bounds: Optional[Dict] = None) -> Dict:
    """Проверяет, что числовые признаки находятся в допустимых диапазонах.

    Возвращает словарь с нарушениями по каждому признаку.
    """
    bounds = bounds or NUMERIC_BOUNDS
    violations = {}
    for col, (lo, hi) in bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        below = int((series < lo).sum())
        above = int((series > hi).sum())
        if below + above > 0:
            violations[col] = {"below_min": below, "above_max": above,
                               "min": lo, "max": hi}
    return {
        "violations": violations,
        "is_valid": len(violations) == 0,
    }


def check_target_column(df: pd.DataFrame) -> Dict:
    """Проверяет столбец Target: допустимые значения и баланс классов."""
    if "Target" not in df.columns:
        return {"is_valid": False, "reason": "Столбец Target отсутствует"}
    allowed = {"Graduate", "Dropout", "Enrolled"}
    actual = set(df["Target"].dropna().unique())
    unknown = actual - allowed
    counts = df["Target"].value_counts().to_dict()
    return {
        "is_valid": len(unknown) == 0,
        "unknown_values": sorted(unknown),
        "counts": counts,
        "total": int(df.shape[0]),
    }


def check_types(df: pd.DataFrame) -> Dict:
    """Проверяет, что все числовые столбцы имеют числовой тип."""
    numeric_expected = [c for c in EXPECTED_COLUMNS
                        if c not in ("Target",)]
    wrong_types = []
    for col in numeric_expected:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            wrong_types.append(col)
    return {
        "wrong_types": wrong_types,
        "is_valid": len(wrong_types) == 0,
    }


def full_validation(df: pd.DataFrame) -> Dict:
    """Полная проверка качества данных.

    Возвращает сводный отчёт по всем проверкам.
    """
    report = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "required_columns": check_required_columns(df),
        "missing_values": check_missing_values(df),
        "duplicates": check_duplicates(df),
        "numeric_bounds": check_numeric_bounds(df),
        "target": check_target_column(df),
        "types": check_types(df),
    }
    all_checks = [
        report["required_columns"]["is_valid"],
        report["missing_values"]["is_valid"],
        report["duplicates"]["is_valid"],
        report["numeric_bounds"]["is_valid"],
        report["target"]["is_valid"],
        report["types"]["is_valid"],
    ]
    report["is_valid_overall"] = all(all_checks)
    report["checks_passed"] = int(sum(all_checks))
    report["checks_total"] = len(all_checks)
    return report


def format_report(report: Dict) -> str:
    """Форматирует отчёт валидации в читаемый текстовый вид."""
    lines = []
    lines.append("=" * 60)
    lines.append("ОТЧЁТ О КАЧЕСТВЕ ДАННЫХ")
    lines.append("=" * 60)
    lines.append(f"Строк: {report['n_rows']}, столбцов: {report['n_columns']}")
    lines.append(f"Общая валидность: {'ДА' if report['is_valid_overall'] else 'НЕТ'}")
    lines.append(f"Пройдено проверок: {report['checks_passed']} из {report['checks_total']}")
    lines.append("-" * 60)

    rc = report["required_columns"]
    lines.append(f"[{'OK' if rc['is_valid'] else 'FAIL'}] Обязательные столбцы: "
                 f"отсутствует {len(rc['missing'])}, лишних {len(rc['extra'])}")

    mv = report["missing_values"]
    lines.append(f"[{'OK' if mv['is_valid'] else 'FAIL'}] Пропуски: {mv['total_missing']}")

    dup = report["duplicates"]
    lines.append(f"[{'OK' if dup['is_valid'] else 'FAIL'}] Дубликаты: {dup['duplicates']}")

    nb = report["numeric_bounds"]
    lines.append(f"[{'OK' if nb['is_valid'] else 'FAIL'}] Диапазоны числовых признаков: "
                 f"нарушений {len(nb['violations'])}")

    tg = report["target"]
    lines.append(f"[{'OK' if tg['is_valid'] else 'FAIL'}] Столбец Target: "
                 f"распределение {tg.get('counts', {})}")

    tp = report["types"]
    lines.append(f"[{'OK' if tp['is_valid'] else 'FAIL'}] Типы данных: "
                 f"ошибок {len(tp['wrong_types'])}")

    lines.append("=" * 60)
    return "\n".join(lines)