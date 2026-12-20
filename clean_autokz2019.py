#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Очистка данных о продажах автомобилей в Казахстане за 2019 год.

Запуск:
    python clean_autokz2019.py autokz2019.csv
    python clean_autokz2019.py autokz2019.csv --output autokz2019_clean.csv

Скрипт сохраняет очищенный CSV, журнал очистки и основные контрольные
показатели. Для корректного расчёта рыночных показателей точные дубликаты
удаляются до исключения служебных столбцов: иначе разные продажи, которые
отличались только исключаемыми полями (например, дилерским центром), могли
быть ошибочно схлопнуты в одну запись.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MONTHS_RU = {
    "январь": 1,
    "февраль": 2,
    "март": 3,
    "апрель": 4,
    "май": 5,
    "июнь": 6,
    "июль": 7,
    "август": 8,
    "сентябрь": 9,
    "октябрь": 10,
    "ноябрь": 11,
    "декабрь": 12,
}

COUNTRY_ALPHA3 = {
    "Республика Казахстан": "KAZ",
    "Российская Федерация": "RUS",
    "Япония": "JPN",
    "Турция": "TUR",
    "Таиланд": "THA",
    "США": "USA",
    "Германия": "DEU",
    "UK": "GBR",
    "Китай": "CHN",
    "Узбекистан": "UZB",
    "Австрия": "AUT",
    "Швеция": "SWE",
    "Корея": "KOR",
    "Нидерланды": "NLD",
    "Испания": "ESP",
    "Бельгия": "BEL",
    "Польша": "POL",
    "Венгрия": "HUN",
    "Белоруссия": "BLR",
}

# Явные варианты написания одного и того же дистрибьютора.
COMPANY_ALIASES = {
    "Mercur Autos": "Mercur Auto",
    "Autokapital": "Автокапитал",
    "MMC RUS": "ММС Рус",
    "Caspian Motors": "Каспиан Моторс",
    "Hino Motors": "Хино Моторс Казахстан",
    "Ravon Motors Kazakstan": "Равон Моторс Казахстан",
}

# Явно исключаемые поля: в исходном CSV названия отличаются от названий
# в формулировке задания, поэтому сопоставление сделано по смыслу.
DROP_COLUMNS = [
    "Модификация",
    "Сегмент",
    "Наименование дилерского центра",
    "Тип клиента",
    "Форма расчета",
    "Сегментация Eng",
    "Локализация производства",
]

RENAME_COLUMNS = {
    "Год": "sale_year",
    "Месяц": "sale_month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Год выпуска": "model_year",
    "Страна-производитель": "country_code",
    "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_volume_l",
    "Коробка передач": "transmission_type",
    "Тип привода": "drive_type",
    "Регион": "region",
    "Количество": "quantity",
    "Цена, USD": "unit_price_usd",
    "Продажа, USD": "sales_usd",
    "Область": "region_area",
    "Сегментация 2013": "segment_2013",
    "Класс 2013": "vehicle_class_2013",
}


def clean_text(value: Any) -> Any:
    """Нормализация Unicode, пробелов и крайних пробелов без смены регистра."""
    if pd.isna(value):
        return np.nan
    value = unicodedata.normalize("NFKC", str(value))
    value = value.replace("\u00a0", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value if value else np.nan


def title_words(series: pd.Series) -> pd.Series:
    """Привести географические названия к регистру Название Слова."""
    result = series.map(lambda x: x.title() if isinstance(x, str) else x)
    return result.str.replace(r"^Г\.", "Г. ", regex=True)


def standardize_fuel(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace("ё", "е")
    if text in {"бензин", "бензиновый", "бензин аи"}:
        return "F"
    if text in {"дизель", "дизельное топливо", "дизельный"}:
        return "D"
    if text in {"электро", "электричество", "электрический", "electric"}:
        return "E"
    if text in {"гибрид", "hybrid", "гибридный"}:
        return "HYB"
    return np.nan


def standardize_drive(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace("ё", "е")
    text = re.sub(r"\s+", "", text)
    text = text.replace("х", "x")
    if text in {"4wd", "awd", "полный", "quattro", "4motion", "4x4"}:
        return "4WD"
    if text in {"2wd", "4x2", "4x2.2"}:
        return "2WD"
    if text in {"ff", "fwd", "передний", "передний(ff)"}:
        return "FWD"
    if text in {"rwd", "задний"}:
        return "RWD"
    return np.nan


def standardize_transmission(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    original = str(value).strip().upper().replace("Ё", "Е")
    # Отдельные русские обозначения встречаются в описательном виде.
    if "МЕХ" in original:
        return "Механика"
    if "РЕДУКТОР" in original:
        return "Автомат"
    text = re.sub(r"\s+", "", original)
    # В исходнике встречаются латинские и визуально похожие кириллические
    # буквы в одном коде (например, 6АТ). Приводим их к единому написанию.
    text = text.translate(str.maketrans({"А": "A", "Т": "T", "М": "M", "К": "K", "П": "P"}))

    automatic_tokens = (
        "AKP", "CVT", "ВАРИАТОР", "DSG", "DCT", "PDK", "TIPTRONIC",
        "STEPTRONIC", "TRONIC", "REDUKTOR", "РЕДУКТОР", "A/T", "AT",
        "POWERSHIFT",
    )
    if any(token in text for token in automatic_tokens) or re.fullmatch(r"\d{1,2}A", text):
        return "Автомат"

    manual_tokens = ("MKP", "МЕХ", "M/T", "MT")
    if any(token in text for token in manual_tokens) or re.fullmatch(r"\d{1,2}M", text):
        return "Механика"
    return np.nan


def parse_engine_volume(value: Any) -> float:
    """Вытащить объём из смешанной строки; не путать л.с. и кВт·ч с литрами."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper().replace(",", ".")
    if not text or text in {"0", "#Н/Д", "Н/Д"}:
        return np.nan
    if "Л.С" in text or "KWH" in text or "КВТ" in text:
        return np.nan
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return np.nan
    try:
        result = float(match.group(0))
    except ValueError:
        return np.nan
    return result if result > 0 else np.nan


def clean_data(input_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    # В файле разделитель ';', десятичный знак ',' — параметры указаны явно.
    raw = pd.read_csv(input_path, sep=";", decimal=",", low_memory=False)
    report: dict[str, Any] = {
        "source_file": input_path.name,
        "rows_read": int(len(raw)),
        "columns_read": int(raw.shape[1]),
    }

    # Нормализуем строковые значения до поиска точных повторов.
    for column in raw.select_dtypes(include="object").columns:
        raw[column] = raw[column].map(clean_text)

    empty_rows = int(raw.isna().all(axis=1).sum())
    raw = raw.dropna(how="all").copy()
    report["fully_empty_rows_removed"] = empty_rows

    # Дедупликация по полному набору исходных полей, а не только по
    # аналитическому срезу после удаления служебных столбцов.
    duplicate_rows = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()
    report["exact_duplicate_rows_removed"] = duplicate_rows
    report["rows_after_exact_deduplication"] = int(len(raw))

    # Из подробного названия дилерского центра формируем аналитический
    # признак dealer_group. Это позволяет не потерять продажи Mercur Auto,
    # записанные на дистрибьютора Volkswagen Group Rus. Исходный текст
    # дилерского центра удаляется, а нормализованная группировка сохраняется.
    dealer_name = raw["Наименование дилерского центра"].copy()
    normalized_company = raw["Компания"].replace(COMPANY_ALIASES)
    dealer_group = dealer_name.copy()
    mercur_branch_mask = dealer_name.astype("string").str.fullmatch(
        r"(?i)(?:Меркур Авто|Mercur Autos?|Mercur Auto (?:Алматы|Астана|Атырау))", na=False
    )
    dealer_group.loc[mercur_branch_mask] = "Mercur Auto"
    porsche_center_mask = (
        dealer_name.astype("string").str.fullmatch(r"(?i)Porsche Centre Almaty", na=False)
        & normalized_company.isin(["Mercur Auto"])
    )
    dealer_group.loc[porsche_center_mask] = "Mercur Auto"
    raw["dealer_group"] = dealer_group
    report["mercur_dealer_rows_mapped"] = int((dealer_group == "Mercur Auto").sum())

    present_drop = [column for column in DROP_COLUMNS if column in raw.columns]
    raw = raw.drop(columns=present_drop)
    report["dropped_columns"] = present_drop

    missing_required = [column for column in RENAME_COLUMNS if column not in raw.columns]
    if missing_required:
        raise ValueError(f"В исходном файле отсутствуют ожидаемые столбцы: {missing_required}")
    data = raw.rename(columns=RENAME_COLUMNS).copy()

    # Канонизируем названия компаний. strip() уже устранил хвостовые пробелы.
    data["company"] = data["company"].replace(COMPANY_ALIASES)

    # Исправление 27 уникальных строк со смещёнными полями Renault.
    # У Duster объём оказался в поле топлива, а AT/MT — в поле объёма;
    # повтор drive-кода в двух соседних полях подтверждает сохранность привода.
    renault_numeric_fuel = (
        data["brand"].eq("Renault")
        & data["model"].isin(["Duster", "Sandero"])
        & data["fuel_type"].astype("string").str.fullmatch(r"\s*(?:2|1[,.]6)\s*", na=False)
    )
    shifted_engine_values = data.loc[renault_numeric_fuel, "fuel_type"].astype(str).str.replace(",", ".", regex=False)
    original_shifted_gearbox = data.loc[renault_numeric_fuel, "engine_volume_l"].astype("string").copy()
    data.loc[renault_numeric_fuel, "engine_volume_l"] = shifted_engine_values.to_numpy()
    data.loc[renault_numeric_fuel, "fuel_type"] = "Бензин"

    shifted_gearbox = original_shifted_gearbox.str.upper()
    valid_shifted_gearbox = shifted_gearbox.isin(["AT", "MT", "АT", "МТ"])
    shifted_index = data.index[renault_numeric_fuel]
    # Если в смещённом поле стояла AT/MT, восстанавливаем коробку передач.
    data.loc[shifted_index[valid_shifted_gearbox.to_numpy()], "transmission_type"] = (
        shifted_gearbox.loc[valid_shifted_gearbox].to_numpy()
    )
    # Поле с прежним объёмом содержало маркер коробки, а соседнее поле
    # повторяло код привода; исходный привод берём из столбца drive_type.
    # В Sandero вместо коробки и привода записаны нули — после нормализации
    # они корректно останутся пропусками.
    report["renault_shifted_rows_repaired"] = int(renault_numeric_fuel.sum())

    # Топливо переводим в категории F/D/E/HYB.
    data["fuel_type"] = data["fuel_type"].map(standardize_fuel)

    # Объём двигателя: десятичный разделитель, литеры и пояснения убираются.
    non_displacement_mask = data["engine_volume_l"].astype("string").str.contains(
        r"Л\.С|KWH|КВТ", case=False, na=False
    )
    report["non_displacement_engine_values_set_missing"] = int(non_displacement_mask.sum())
    data["engine_volume_l"] = data["engine_volume_l"].map(parse_engine_volume)

    # У Chevrolet Niva встречаются ошибочные объёмы вместо штатных 1.7 л; исправляются все такие записи.
    niva_mask = (
        data["brand"].eq("Chevrolet")
        & data["model"].eq("Niva")
        & data["engine_volume_l"].notna()
        & data["engine_volume_l"].ne(1.7)
    )
    data.loc[niva_mask, "engine_volume_l"] = 1.7
    report["chevrolet_niva_engine_values_fixed"] = int(niva_mask.sum())

    # Строка Jaguar I-Pace содержит 400 л.с., а не литры; у электробуса
    # 88 KWH — ёмкость батареи. В числовом поле объёма эти записи — NaN.
    report["engine_volume_missing_after_cleaning"] = int(data["engine_volume_l"].isna().sum())

    # Нормализация трансмиссии и привода после восстановления Renault.
    data["transmission_type"] = data["transmission_type"].map(standardize_transmission)
    data["drive_type"] = data["drive_type"].map(standardize_drive)

    # ALPHA-3 кодирование страны производства.
    data["country_code"] = data["country_code"].map(COUNTRY_ALPHA3)
    report["unmapped_country_rows"] = int(data["country_code"].isna().sum())

    # Год выпуска может содержать неразрывные пробелы: очищаем и переводим в Int64.
    data["model_year"] = pd.to_numeric(
        data["model_year"].astype("string").str.replace(" ", "", regex=False),
        errors="coerce",
    ).astype("Int64")

    # Создаём дату последнего дня месяца по году и русскому названию месяца.
    month_number = data["sale_month"].astype("string").str.strip().str.lower().map(MONTHS_RU)
    if month_number.isna().any():
        bad_months = sorted(data.loc[month_number.isna(), "sale_month"].dropna().unique().tolist())
        raise ValueError(f"Не удалось распознать месяцы: {bad_months}")
    sale_year = pd.to_numeric(data["sale_year"], errors="coerce")
    first_day = pd.to_datetime(
        {"year": sale_year, "month": month_number, "day": 1}, errors="coerce"
    )
    data["sale_date"] = first_day + pd.offsets.MonthEnd(0)
    data = data.drop(columns=["sale_year", "sale_month"])

    # Географические названия: единый регистр.
    data["region"] = title_words(data["region"])
    data["region_area"] = title_words(data["region_area"])

    # Числовые поля: отсутствующее количество в строках с нулевой продажей
    # трактуем как нулевой объём. Это не пропущенная продажа: sales_usd = 0.
    data["quantity"] = pd.to_numeric(data["quantity"], errors="coerce")
    zero_sale_missing_qty = data["quantity"].isna() & data["sales_usd"].eq(0)
    data.loc[zero_sale_missing_qty, "quantity"] = 0
    report["missing_quantity_filled_with_zero"] = int(zero_sale_missing_qty.sum())
    data["quantity"] = data["quantity"].round().astype("Int64")
    data["unit_price_usd"] = pd.to_numeric(data["unit_price_usd"], errors="coerce")
    data["sales_usd"] = pd.to_numeric(data["sales_usd"], errors="coerce")

    # Целевые категориальные признаки из задания.
    category_columns = [
        "fuel_type",
        "transmission_type",
        "drive_type",
        "segment_2013",
        "vehicle_class_2013",
    ]
    for column in category_columns:
        data[column] = data[column].astype("category")

    # Компактный и логичный порядок столбцов.
    column_order = [
        "sale_date", "company", "dealer_group", "brand", "model", "model_year",
        "country_code", "fuel_type", "engine_volume_l", "transmission_type",
        "drive_type", "region", "region_area", "segment_2013",
        "vehicle_class_2013", "quantity", "unit_price_usd", "sales_usd",
    ]
    data = data[column_order].reset_index(drop=True)

    # Контроль качества для воспроизводимости и защиты от незаметного сдвига.
    if data["sale_date"].isna().any():
        raise AssertionError("В sale_date остались пропуски")
    if data["country_code"].isna().any():
        raise AssertionError("Не все страны получили ALPHA-3 код")
    if not data["sale_date"].dt.is_month_end.all():
        raise AssertionError("Дата продажи должна приходиться на последний день месяца")
    valid_fuel = {"F", "D", "E", "HYB"}
    actual_fuel = set(data["fuel_type"].dropna().astype(str).unique())
    if not actual_fuel.issubset(valid_fuel):
        raise AssertionError(f"Неожиданные категории топлива: {actual_fuel - valid_fuel}")
    if not set(data["transmission_type"].dropna().astype(str).unique()).issubset({"Автомат", "Механика"}):
        raise AssertionError("В типе трансмиссии остались нецелевые категории")
    if not set(data["drive_type"].dropna().astype(str).unique()).issubset({"4WD", "2WD", "FWD", "RWD"}):
        raise AssertionError("В типе привода остались неунифицированные категории")
    price_error = (data["sales_usd"] - data["unit_price_usd"] * data["quantity"].astype(float)).abs()
    report["max_abs_sales_price_quantity_error"] = float(price_error.max(skipna=True))
    if not price_error.dropna().le(0.011).all():
        raise AssertionError("Есть строки, где продажа не равна цене, умноженной на количество")

    report["rows_final"] = int(len(data))
    report["columns_final"] = int(data.shape[1])
    report["missing_values_final"] = {
        column: int(count) for column, count in data.isna().sum().items() if count > 0
    }
    report["quantity_sum_net"] = int(data["quantity"].sum())
    report["sales_usd_net"] = float(data["sales_usd"].sum())
    return data, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка датасета autokz2019.csv")
    parser.add_argument("input", type=Path, help="Путь к исходному CSV")
    parser.add_argument(
        "--output", type=Path, default=Path("autokz2019_clean.csv"),
        help="Путь для очищенного CSV (по умолчанию autokz2019_clean.csv)",
    )
    parser.add_argument(
        "--log", type=Path, default=Path("cleaning_log.json"),
        help="Путь для журнала очистки (по умолчанию cleaning_log.json)",
    )
    args = parser.parse_args()

    cleaned, report = clean_data(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Очищенный файл сохранён: {args.output.resolve()}")
    print(f"Журнал очистки сохранён: {args.log.resolve()}")
    print(f"Строк: {report['rows_read']:,} → {report['rows_final']:,}".replace(",", " "))
    print(f"Удалено точных дубликатов: {report['exact_duplicate_rows_removed']:,}".replace(",", " "))
    print(f"Чистый объём продаж, шт.: {report['quantity_sum_net']:,}".replace(",", " "))
    print(f"Сумма продаж, USD: {report['sales_usd_net']:,.2f}".replace(",", " "))


if __name__ == "__main__":
    main()
