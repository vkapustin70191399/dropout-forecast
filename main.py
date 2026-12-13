# -*- coding: utf-8 -*-
# =============================================================================
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Интеллектуальный сервис: веб-интерфейс на Streamlit.
# Запуск:  python main.py      (или: streamlit run main.py)
# =============================================================================

import os
import subprocess
import sys

import pandas as pd

import app_core as core


def _in_streamlit():
    """True, если файл исполняется движком Streamlit (а не обычным Python)."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def run_app():
    import streamlit as st

    st.set_page_config(page_title="Прогноз отчислений студентов", layout="wide")

    # ---------- Вспомогательные функции с кэшированием ----------
    @st.cache_data(show_spinner=False)
    def get_dataset():
        return core.load_dataset()

    @st.cache_resource(show_spinner=False)
    def get_bundle(path):
        return core.load_bundle(path)

    def to_csv_bytes(frame):
        return frame.to_csv(encoding="utf-8-sig").encode("utf-8-sig")

    model_path = core.find_file("model.joblib", os.path.join("results", "model.joblib"))
    results_dir = "results" if os.path.isdir("results") else "."

    # ---------- Боковая панель ----------
    st.sidebar.title("О сервисе")
    st.sidebar.write("Прогноз количества отчисленных студентов "
                     "методами машинного обучения.")
    if model_path:
        st.sidebar.success("Модель найдена: " + model_path)
    else:
        st.sidebar.error("Файл model.joblib не найден. Обучите модель на вкладке "
                         "«Обучение модели» или положите файл рядом с main.py.")

    st.title("Прогнозирование количества отчисленных студентов")
    tab_pred, tab_train, tab_data, tab_cmp, tab_about = st.tabs(
        ["Прогноз", "Обучение модели", "Данные", "Сравнение моделей", "О системе"])

    with tab_pred:
        st.header("Прогноз количества отчисленных")

    with tab_train:
        st.header("Обучение модели градиентного бустинга")

    with tab_data:
        st.header("Исходные данные")

    with tab_cmp:
        st.header("Сравнение моделей")

    with tab_about:
        st.header("О системе")


if _in_streamlit():
    run_app()
elif __name__ == "__main__":
    # Запуск командой «python main.py»: открываем приложение через Streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)])