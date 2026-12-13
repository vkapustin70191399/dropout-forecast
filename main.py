# -*- coding: utf-8 -*-
# =============================================================================
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Интеллектуальный сервис: веб-интерфейс на Streamlit .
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

    st.title("Прогнозирование количества отчисленных студентов")


if _in_streamlit():
    run_app()
elif __name__ == "__main__":
    # Запуск командой «python main.py»: открываем приложение через Streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)])