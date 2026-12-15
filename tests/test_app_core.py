# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Модуль автоматизированного тестирования функций ядра сервиса (app_core.py).
# Запуск: pytest tests/ -v
# =============================================================================

import os
import io
import numpy as np
import pandas as pd
import pytest
import sys

# Добавляем корень проекта в путь, чтобы импортировать app_core
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import app_core as core


# =============================================================================
# Фикстуры pytest — общие тестовые данные
# =============================================================================

@pytest.fixture
def sample_df():
    """Минимальный DataFrame для тестирования, имитирующий датасет UCI."""
    data = {
        "Marital status": [1, 2, 1, 2, 1],
        "Application mode": [1, 2, 3, 4, 5],
        "Application order": [1, 2, 1, 3, 2],
        "Course": [9119, 9147, 9119, 9238, 9147],
        "Daytime/evening attendance": [1, 1, 0, 1, 1],
        "Previous qualification": [1, 2, 1, 3, 2],
        "Previous qualification (grade)": [140, 150, 130, 160, 145],
        "Nacionality": [1, 1, 2, 1, 1],
        "Mother's qualification": [1, 2, 3, 4, 5],
        "Father's qualification": [1, 2, 3, 4, 5],
        "Mother's occupation": [1, 2, 3, 4, 5],
        "Father's occupation": [1, 2, 3, 4, 5],
        "Admission grade": [150, 160, 140, 170, 155],
        "Displaced": [0, 1, 0, 0, 1],
        "Educational special needs": [0, 0, 1, 0, 0],
        "Debtor": [0, 0, 0, 1, 0],
        "Tuition fees up to date": [1, 1, 0, 1, 1],
        "Gender": [1, 0, 1, 0, 1],
        "Scholarship holder": [0, 1, 0, 1, 0],
        "Age at enrollment": [20, 22, 19, 25, 21],
        "International": [0, 0, 1, 0, 0],
        "Curricular units 1st sem (credited)": [0, 0, 0, 0, 0],
        "Curricular units 1st sem (enrolled)": [6, 5, 7, 6, 5],
        "Curricular units 1st sem (evaluations)": [6, 5, 7, 6, 5],
        "Curricular units 1st sem (approved)": [5, 4, 6, 5, 4],
        "Curricular units 1st sem (grade)": [14, 13, 15, 14, 12],
        "Curricular units 1st sem (without evaluations)": [0, 0, 0, 0, 0],
        "Curricular units 2nd sem (credited)": [0, 0, 0, 0, 0],
        "Curricular units 2nd sem (enrolled)": [6, 5, 7, 6, 5],
        "Curricular units 2nd sem (evaluations)": [6, 5, 7, 6, 5],
        "Curricular units 2nd sem (approved)": [4, 3, 5, 4, 3],
        "Curricular units 2nd sem (grade)": [13, 12, 14, 13, 11],
        "Curricular units 2nd sem (without evaluations)": [0, 0, 0, 0, 0],
        "GDP": [1.5, 1.6, 1.4, 1.7, 1.5],
        "Unemployment rate": [6.0, 6.5, 5.8, 7.0, 6.2],
        "Inflation rate": [1.0, 1.2, 0.9, 1.3, 1.1],
        "Target": ["Graduate", "Dropout", "Graduate", "Dropout", "Enrolled"],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_proba():
    """Вероятности отчисления для 5 студентов."""
    return np.array([0.1, 0.8, 0.2, 0.7, 0.5])


# =============================================================================
# Тесты функции prepare()
# =============================================================================

class TestPrepare:
    """Тестирование функции prepare (очистка столбцов и формирование dropout)."""

    def test_prepare_adds_dropout_column(self, sample_df):
        """Позитивный тест: после prepare появляется столбец dropout."""
        result = core.prepare(sample_df)
        assert "dropout" in result.columns

    def test_prepare_dropout_values(self, sample_df):
        """Позитивный тест: dropout равен 1 только для Dropout."""
        result = core.prepare(sample_df)
        expected = np.array([0, 1, 0, 1, 0])
        np.testing.assert_array_equal(result["dropout"].values, expected)

    def test_prepare_strips_whitespace(self):
        """Позитивный тест: пробелы в названиях столбцов удаляются."""
        df = pd.DataFrame({" Target ": ["Graduate"], " Course ": [1]})
        result = core.prepare(df)
        assert "Target" in result.columns
        assert "Course" in result.columns

    def test_prepare_without_target(self):
        """Негативный тест: если нет столбца Target, dropout не добавляется."""
        df = pd.DataFrame({"Course": [1, 2, 3]})
        result = core.prepare(df)
        assert "dropout" not in result.columns
        assert "Course" in result.columns


# =============================================================================
# Тесты функции read_csv_any()
# =============================================================================

class TestReadCsvAny:
    """Тестирование функции read_csv_any (чтение CSV из разных источников)."""

    def test_read_csv_from_string_semicolon(self):
        """Позитивный тест: чтение CSV с разделителем ';'."""
        csv_data = "Course;Target\n9119;Graduate\n9147;Dropout\n"
        buf = io.StringIO(csv_data)
        result = core.read_csv_any(buf)
        assert result.shape == (2, 2)
        assert "Target" in result.columns

    def test_read_csv_from_string_comma(self):
        """Позитивный тест: чтение CSV с разделителем ','."""
        csv_data = "Course,Target\n9119,Graduate\n9147,Dropout\n"
        buf = io.StringIO(csv_data)
        result = core.read_csv_any(buf)
        assert result.shape == (2, 2)

    def test_read_csv_invalid_raises(self):
        """Негативный тест: некорректные данные вызывают ValueError."""
        buf = io.StringIO("one_column_only\n1\n2\n3\n")
        with pytest.raises(ValueError):
            core.read_csv_any(buf)


# =============================================================================
# Тесты функции feature_sets()
# =============================================================================

class TestFeatureSets:
    """Тестирование функции feature_sets (формирование наборов признаков)."""

    def test_feature_sets_returns_dict(self, sample_df):
        """Позитивный тест: возвращается словарь с двумя ключами."""
        result = core.feature_sets(sample_df)
        assert isinstance(result, dict)
        assert len(result) == 2

    def test_feature_sets_a_excludes_curricular(self, sample_df):
        """Позитивный тест: набор А не содержит 'Curricular units'."""
        result = core.feature_sets(sample_df)
        key_a = [k for k in result.keys() if "А" in k][0]
        for feat in result[key_a]:
            assert not feat.startswith("Curricular units")

    def test_feature_sets_b_includes_curricular(self, sample_df):
        """Позитивный тест: набор Б содержит 'Curricular units'."""
        result = core.feature_sets(sample_df)
        key_b = [k for k in result.keys() if "Б" in k][0]
        curricular = [f for f in result[key_b] if f.startswith("Curricular units")]
        assert len(curricular) > 0

    def test_feature_sets_excludes_target_and_dropout(self, sample_df):
        """Позитивный тест: Target и dropout не входят в наборы."""
        result = core.feature_sets(sample_df)
        for key, feats in result.items():
            assert "Target" not in feats
            assert "dropout" not in feats


# =============================================================================
# Тесты функции forecast_table()
# =============================================================================

class TestForecastTable:
    """Тестирование функции forecast_table (агрегация по направлениям)."""

    def test_forecast_table_columns(self, sample_df, sample_proba):
        """Позитивный тест: в таблице есть нужные столбцы."""
        df = core.prepare(sample_df)
        result = core.forecast_table(df, sample_proba)
        assert "Студентов" in result.columns
        assert "Прогноз" in result.columns
        assert "Факт" in result.columns

    def test_forecast_table_row_count(self, sample_df, sample_proba):
        """Позитивный тест: число строк равно числу уникальных направлений."""
        df = core.prepare(sample_df)
        result = core.forecast_table(df, sample_proba)
        n_courses = df["Course"].nunique()
        assert len(result) == n_courses

    def test_forecast_table_sum_matches(self, sample_df, sample_proba):
        """Позитивный тест: сумма прогноза равна сумме вероятностей."""
        df = core.prepare(sample_df)
        result = core.forecast_table(df, sample_proba)
        assert abs(result["Прогноз"].sum() - sample_proba.sum()) < 1e-6

    def test_forecast_table_without_dropout(self, sample_proba):
        """Негативный тест: если нет dropout, столбца Факт нет."""
        df = pd.DataFrame({"Course": [9119, 9147, 9119]})
        result = core.forecast_table(df, sample_proba[:3])
        assert "Факт" not in result.columns
        assert "Студентов" in result.columns


# =============================================================================
# Тесты функции evaluate()
# =============================================================================

class TestEvaluate:
    """Тестирование функции evaluate (расчёт метрик)."""

    def test_evaluate_returns_dict(self, sample_df, sample_proba):
        """Позитивный тест: возвращается словарь с метриками."""
        df = core.prepare(sample_df)
        result = core.evaluate(df, sample_proba, threshold=0.5)
        assert isinstance(result, dict)
        assert "Accuracy" in result
        assert "F1" in result
        assert "ROC-AUC" in result

    def test_evaluate_metrics_range(self, sample_df, sample_proba):
        """Позитивный тест: метрики в диапазоне [0, 1]."""
        df = core.prepare(sample_df)
        result = core.evaluate(df, sample_proba, threshold=0.5)
        for key in ["Accuracy", "F1", "ROC-AUC"]:
            assert 0 <= result[key] <= 1

    def test_evaluate_without_dropout_returns_none(self, sample_proba):
        """Негативный тест: без столбца dropout возвращается None."""
        df = pd.DataFrame({"Course": [9119, 9147, 9119]})
        result = core.evaluate(df, sample_proba[:3], threshold=0.5)
        assert result is None


# =============================================================================
# Тесты функции risk_list()
# =============================================================================

class TestRiskList:
    """Тестирование функции risk_list (список студентов группы риска)."""

    def test_risk_list_returns_dataframe(self, sample_df, sample_proba):
        """Позитивный тест: возвращается DataFrame."""
        df = core.prepare(sample_df)
        result = core.risk_list(df, sample_proba, top=3)
        assert isinstance(result, pd.DataFrame)

    def test_risk_list_sorted_descending(self, sample_df, sample_proba):
        """Позитивный тест: список отсортирован по убыванию вероятности."""
        df = core.prepare(sample_df)
        result = core.risk_list(df, sample_proba, top=3)
        probs = result["Вероятность отчисления, %"].values
        assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))

    def test_risk_list_top_limit(self, sample_df, sample_proba):
        """Позитивный тест: возвращается не более top строк."""
        df = core.prepare(sample_df)
        result = core.risk_list(df, sample_proba, top=2)
        assert len(result) == 2

    def test_risk_list_without_dropout(self, sample_proba):
        """Негативный тест: без dropout нет столбца 'Фактически отчислен'."""
        df = pd.DataFrame({"Course": [9119, 9147, 9119]})
        result = core.risk_list(df, sample_proba[:3], top=2)
        assert "Фактически отчислен" not in result.columns


# =============================================================================
# Тесты функции course_label()
# =============================================================================

class TestCourseLabel:
    """Тестирование функции course_label (название направления)."""

    def test_course_label_known(self):
        """Позитивный тест: известный код возвращает русское название."""
        result = core.course_label(9119)
        assert "Информатика" in result

    def test_course_label_unknown(self):
        """Негативный тест: неизвестный код возвращается как строка."""
        result = core.course_label(999999)
        assert result == "999999"


# =============================================================================
# Тесты функции find_file()
# =============================================================================

class TestFindFile:
    """Тестирование функции find_file (поиск файла)."""

    def test_find_file_existing(self, tmp_path):
        """Позитивный тест: существующий файл находится."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")
        result = core.find_file(str(test_file))
        assert result == str(test_file)

    def test_find_file_missing(self):
        """Негативный тест: несуществующий файл возвращает None."""
        result = core.find_file("/nonexistent/path/file.txt")
        assert result is None

    def test_find_file_first_match(self, tmp_path):
        """Позитивный тест: возвращается первый существующий путь."""
        file1 = tmp_path / "first.txt"
        file2 = tmp_path / "second.txt"
        file1.write_text("first")
        file2.write_text("second")
        result = core.find_file(str(file1), str(file2))
        assert result == str(file1)