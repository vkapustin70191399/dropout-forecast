# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Капустин Владимир Игоревич
# Тема ВКР: Прогнозирование количества отчисленных студентов
#           с помощью методов машинного обучения
#
# Модуль экспорта результатов в форматы Excel и CSV.
# Вызывается из ноутбуков и основного скрипта для формирования отчётов.
# =============================================================================

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime


def export_forecast_to_csv(forecast_df: pd.DataFrame, 
                           output_path: str = "results/forecast_report.csv",
                           encoding: str = "utf-8-sig") -> str:
    """Экспортирует таблицу прогноза по направлениям в CSV.
    
    Args:
        forecast_df: DataFrame с прогнозом (Студентов, Факт, Прогноз)
        output_path: путь для сохранения файла
        encoding: кодировка файла
    
    Returns:
        Путь к сохранённому файлу
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    forecast_df.to_csv(output_path, encoding=encoding, index=True)
    return output_path


def export_metrics_to_csv(metrics_dict: Dict, 
                          output_path: str = "results/metrics_report.csv",
                          encoding: str = "utf-8-sig") -> str:
    """Экспортирует метрики качества модели в CSV.
    
    Args:
        metrics_dict: словарь с метриками (Accuracy, F1, ROC-AUC, MAE)
        output_path: путь для сохранения файла
        encoding: кодировка файла
    
    Returns:
        Путь к сохранённому файлу
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame([metrics_dict])
    df.to_csv(output_path, encoding=encoding, index=False)
    return output_path


def export_risk_list_to_csv(risk_df: pd.DataFrame,
                            output_path: str = "results/risk_list.csv",
                            encoding: str = "utf-8-sig") -> str:
    """Экспортирует список студентов группы риска в CSV.
    
    Args:
        risk_df: DataFrame со списком риска (Направление, Вероятность)
        output_path: путь для сохранения файла
        encoding: кодировка файла
    
    Returns:
        Путь к сохранённому файлу
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    risk_df.to_csv(output_path, encoding=encoding, index=False)
    return output_path


def export_to_excel(forecast_df: pd.DataFrame,
                    metrics_dict: Dict,
                    risk_df: Optional[pd.DataFrame] = None,
                    output_path: str = "results/full_report.xlsx") -> str:
    """Экспортирует полный отчёт в Excel с несколькими листами.
    
    Args:
        forecast_df: таблица прогноза по направлениям
        metrics_dict: словарь с метриками качества
        risk_df: список студентов группы риска (опционально)
        output_path: путь для сохранения файла
    
    Returns:
        Путь к сохранённому файлу
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Лист 1: Прогноз по направлениям
        forecast_df.to_excel(writer, sheet_name='Прогноз по направлениям')
        
        # Лист 2: Метрики качества
        metrics_df = pd.DataFrame([metrics_dict])
        metrics_df.to_excel(writer, sheet_name='Метрики качества', index=False)
        
        # Лист 3: Список риска (если есть)
        if risk_df is not None:
            risk_df.to_excel(writer, sheet_name='Группа риска', index=False)
        
        # Лист 4: Информация об отчёте
        info_df = pd.DataFrame({
            'Параметр': ['Дата формирования', 'Версия модели', 'Источник данных'],
            'Значение': [
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                '1.0',
                'UCI Dataset id 697'
            ]
        })
        info_df.to_excel(writer, sheet_name='Информация', index=False)
    
    return output_path


def generate_summary_report(forecast_df: pd.DataFrame,
                            metrics_dict: Dict,
                            output_path: str = "results/summary_report.txt") -> str:
    """Генерирует текстовый сводный отчёт.
    
    Args:
        forecast_df: таблица прогноза по направлениям
        metrics_dict: словарь с метриками качества
        output_path: путь для сохранения файла
    
    Returns:
        Путь к сохранённому файлу
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    lines = []
    lines.append("=" * 70)
    lines.append("СВОДНЫЙ ОТЧЁТ ПО ПРОГНОЗИРОВАНИЮ ОТЧИСЛЕНИЙ СТУДЕНТОВ")
    lines.append("=" * 70)
    lines.append(f"Дата формирования: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    lines.append("МЕТРИКИ КАЧЕСТВА МОДЕЛИ:")
    lines.append("-" * 70)
    for key, value in metrics_dict.items():
        if isinstance(value, float):
            lines.append(f"  {key}: {value:.3f}")
        else:
            lines.append(f"  {key}: {value}")
    lines.append("")
    
    lines.append("ПРОГНОЗ ПО НАПРАВЛЕНИЯМ:")
    lines.append("-" * 70)
    lines.append(f"{'Направление':<40} {'Студентов':>10} {'Факт':>10} {'Прогноз':>10}")
    lines.append("-" * 70)
    for idx, row in forecast_df.iterrows():
        direction = str(idx)[:40]
        students = int(row.get('Студентов', 0))
        fact = int(row.get('Факт', 0)) if 'Факт' in row else '-'
        forecast = float(row.get('Прогноз', 0))
        lines.append(f"{direction:<40} {students:>10} {fact:>10} {forecast:>10.1f}")


    lines.append("-" * 70)
    total_students = int(forecast_df["Студентов"].sum())
    total_forecast = float(forecast_df["Прогноз"].sum())
    if "Факт" in forecast_df.columns:
        total_fact = int(forecast_df["Факт"].sum())
        lines.append(f"{'ИТОГО':<40} {total_students:>10} {total_fact:>10} {total_forecast:>10.1f}")
    else:
        lines.append(f"{'ИТОГО':<40} {total_students:>10} {'-':>10} {total_forecast:>10.1f}")
    lines.append("")


    
    lines.append("=" * 70)
    lines.append("Конец отчёта")
    lines.append("=" * 70)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    return output_path


def export_all_reports(forecast_df: pd.DataFrame,
                       metrics_dict: Dict,
                       risk_df: Optional[pd.DataFrame] = None,
                       output_dir: str = "results") -> Dict[str, str]:
    """Экспортирует все отчёты сразу (CSV, Excel, TXT).
    
    Args:
        forecast_df: таблица прогноза по направлениям
        metrics_dict: словарь с метриками качества
        risk_df: список студентов группы риска (опционально)
        output_dir: директория для сохранения файлов
    
    Returns:
        Словарь с путями ко всем сохранённым файлам
    """
    os.makedirs(output_dir, exist_ok=True)
    
    paths = {}
    
    # CSV отчёты
    paths['forecast_csv'] = export_forecast_to_csv(
        forecast_df, os.path.join(output_dir, "forecast_report.csv"))
    paths['metrics_csv'] = export_metrics_to_csv(
        metrics_dict, os.path.join(output_dir, "metrics_report.csv"))
    
    if risk_df is not None:
        paths['risk_csv'] = export_risk_list_to_csv(
            risk_df, os.path.join(output_dir, "risk_list.csv"))
    
    # Excel отчёт
    paths['excel'] = export_to_excel(
        forecast_df, metrics_dict, risk_df,
        os.path.join(output_dir, "full_report.xlsx"))
    
    # Текстовый отчёт
    paths['summary'] = generate_summary_report(
        forecast_df, metrics_dict,
        os.path.join(output_dir, "summary_report.txt"))
    
    return paths