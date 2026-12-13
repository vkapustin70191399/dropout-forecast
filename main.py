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

    # =====================================================================
    # Вкладка 1. Прогноз
    # =====================================================================
    with tab_pred:
        st.header("Прогноз количества отчисленных")
        source = st.radio("Источник данных",
                          ["Тестовая выборка из репозитория", "Загрузить CSV-файл"])
        uploaded = None
        if source == "Загрузить CSV-файл":
            uploaded = st.file_uploader("CSV-файл со студентами", type=["csv"])
            st.caption("Нужны те же столбцы, что в датасете UCI. Если есть столбец "
                       "Target, дополнительно будут рассчитаны метрики качества.")

        options = ["Итоговая модель (model.joblib)"]
        if "bundle" in st.session_state:
            options.append("Модель, обученная в этой сессии")
        which = st.radio("Модель", options)

        if st.button("Сделать прогноз"):
            try:
                if which.startswith("Модель, обученная"):
                    bundle = st.session_state["bundle"]
                elif model_path:
                    bundle = get_bundle(model_path)
                else:
                    raise ValueError("Модель не найдена. Сначала обучите ее.")

                if source == "Загрузить CSV-файл":
                    if uploaded is None:
                        raise ValueError("Загрузите CSV-файл.")
                    data = core.read_csv_any(uploaded)
                else:
                    path = core.find_file(os.path.join("results", "test_data.csv"),
                                          os.path.join("data", "test_data.csv"),
                                          "test_data.csv")
                    if path is None:
                        raise ValueError("Файл test_data.csv не найден. Запустите "
                                         "dropout_forecast.py, чтобы создать его.")
                    data = core.read_csv_any(path)

                proba = core.predict_proba(bundle, data)
                thr = bundle["threshold"]
                table = core.forecast_table(data, proba)

                c1, c2, c3 = st.columns(3)
                c1.metric("Студентов в выборке", len(data))
                c2.metric("Прогноз числа отчисленных", round(float(proba.sum()), 1))
                c3.metric("В группе риска (вероятность ≥ %.2f)" % thr,
                          int((proba >= thr).sum()))

                st.subheader("Прогноз по направлениям")
                st.dataframe(table)
                chart_cols = [c for c in ("Факт", "Прогноз") if c in table.columns]
                st.bar_chart(table[chart_cols])

                scores = core.evaluate(data, proba, thr)
                if scores:
                    st.subheader("Качество прогноза (по фактическим данным)")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", round(scores["Accuracy"], 3))
                    m2.metric("F1", round(scores["F1"], 3))
                    m3.metric("ROC-AUC", round(scores["ROC-AUC"], 3))
                    m4.metric("MAE по направлениям, чел.",
                              round(scores["MAE по направлениям, чел."], 2))

                st.subheader("Студенты с наибольшим риском отчисления")
                risk = core.risk_list(data, proba)
                st.dataframe(risk)

                st.download_button("Скачать прогноз по направлениям (CSV)",
                                   to_csv_bytes(table), file_name="prognoz_po_napravleniyam.csv")
                st.download_button("Скачать список студентов с риском (CSV)",
                                   to_csv_bytes(risk), file_name="spisok_riska.csv")
            except Exception as err:
                st.error("Ошибка: " + str(err))

    # =====================================================================
    # Вкладка 2. Обучение модели
    # =====================================================================
    with tab_train:
        st.header("Обучение модели градиентного бустинга")
        src = st.radio("Данные для обучения",
                       ["Датасет UCI (загрузка по ссылке)", "Свой CSV-файл (с столбцом Target)"])
        train_file = None
        if src.startswith("Свой"):
            train_file = st.file_uploader("CSV для обучения", type=["csv"], key="train_file")

        try:
            if train_file is not None:
                train_df = core.read_csv_any(train_file)
            elif src.startswith("Датасет"):
                train_df = get_dataset()
            else:
                train_df = None
        except Exception as err:
            train_df = None
            st.error("Не удалось прочитать данные: " + str(err))

        sets = core.feature_sets(train_df) if train_df is not None and "Target" in train_df.columns else None
        set_name = st.selectbox("Набор признаков",
                                list(sets.keys()) if sets else ["Б: все признаки"])
        n_est = st.slider("Число деревьев (n_estimators)", 50, 600, 300)
        lr = st.slider("Скорость обучения (learning_rate)", 0.01, 0.30, 0.05)
        depth = st.slider("Глубина деревьев (max_depth)", 2, 6, 3)
        calibrate = st.checkbox("Калибровать вероятности", value=True)
        thr = st.slider("Порог классификации", 0.20, 0.70, 0.50)
        test_size = st.slider("Доля тестовой выборки", 0.10, 0.40, 0.20)

        if st.button("Обучить модель"):
            if train_df is None or "dropout" not in train_df.columns:
                st.error("Нужны данные со столбцом Target.")
            else:
                try:
                    with st.spinner("Идет обучение, подождите..."):
                        bundle, scores, test_df, proba = core.train_model(
                            train_df, sets[set_name], n_est, lr, depth,
                            calibrate, thr, test_size)
                    st.session_state["bundle"] = bundle
                    st.success("Модель обучена и доступна на вкладке «Прогноз».")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", round(scores["Accuracy"], 3))
                    m2.metric("F1", round(scores["F1"], 3))
                    m3.metric("ROC-AUC", round(scores["ROC-AUC"], 3))
                    m4.metric("MAE по направлениям, чел.",
                              round(scores["MAE по направлениям, чел."], 2))
                    st.write("Факт: %d чел., прогноз: %.1f чел." %
                             (scores["Факт, чел."], scores["Прогноз, чел."]))
                    st.dataframe(core.forecast_table(test_df, proba))
                except Exception as err:
                    st.error("Ошибка обучения: " + str(err))

        if "bundle" in st.session_state:
            fname = st.text_input("Имя файла для сохранения", "model_new.joblib")
            if st.button("Сохранить обученную модель"):
                try:
                    core.save_bundle(st.session_state["bundle"], fname)
                    st.success("Модель сохранена в файл " + fname)
                except Exception as err:
                    st.error("Не удалось сохранить: " + str(err))

    # =====================================================================
    # Вкладка 3. Данные
    # =====================================================================
    with tab_data:
        st.header("Исходные данные")
        try:
            data = get_dataset()
            c1, c2 = st.columns(2)
            c1.metric("Студентов в датасете", len(data))
            c2.metric("Признаков", data.shape[1] - 2)
            st.subheader("Распределение статусов")
            st.dataframe(data["Target"].value_counts().rename("Число студентов").to_frame())
            st.subheader("Доля отчисленных по направлениям")
            share = data.groupby("Course")["dropout"].agg(["mean", "count"])
            share.index = [core.course_label(c) for c in share.index]
            share.columns = ["Доля отчисленных", "Число студентов"]
            share = share.sort_values("Доля отчисленных", ascending=False).round(3)
            st.dataframe(share)
            st.bar_chart(share["Доля отчисленных"])
        except Exception as err:
            st.error("Не удалось загрузить данные: " + str(err))

    # =====================================================================
    # Вкладка 4. Сравнение моделей
    # =====================================================================
    with tab_cmp:
        st.header("Сравнение моделей")
        shown = False
        for title, name in (("Базовые модели (тестовая выборка)", "results_baseline_models.csv"),
                            ("Кросс-валидация (5 блоков)", "results_cross_validation.csv"),
                            ("Модели с подобранными параметрами", "results_tuned_models.csv"),
                            ("Улучшение: калибровка и порог", "results_improvement.csv")):
            path = os.path.join(results_dir, name)
            if os.path.exists(path):
                st.subheader(title)
                st.dataframe(pd.read_csv(path))
                shown = True
        for title, name in (("Факт и прогноз по направлениям", "fig_forecast_by_course.png"),
                            ("Матрица ошибок", "fig_confusion_matrix.png"),
                            ("ROC-кривая", "fig_roc.png"),
                            ("Важность признаков", "fig_feature_importance.png")):
            path = os.path.join(results_dir, name)
            if os.path.exists(path):
                st.subheader(title)
                st.image(path)
                shown = True
        if not shown:
            st.info("Файлы с результатами не найдены. Запустите dropout_forecast.py, "
                    "он создаст папку results.")

    # =====================================================================
    # Вкладка 5. О системе
    # =====================================================================
    with tab_about:
        st.header("О системе")
        st.write("Сервис оценивает вероятность отчисления каждого студента и "
                 "суммирует вероятности по направлениям, получая прогноз "
                 "количества отчисленных.")
        st.write("Данные: датасет UCI Machine Learning Repository «Predict Students' "
                 "Dropout and Academic Success» (4424 студента, лицензия CC BY 4.0).")
        st.write("Модель: градиентный бустинг с калибровкой вероятностей. "
                 "Модель с признаками за два семестра дает прогноз после "
                 "второго семестра обучения.")
        st.warning("Ограничение: модель обучена на данных одного вуза и "
                   "оценивает ожидаемое число отчисленных в группе студентов, "
                   "а не решение по конкретному человеку.")


if _in_streamlit():
    run_app()
elif __name__ == "__main__":
    # Запуск командой «python main.py»: открываем приложение через Streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)])