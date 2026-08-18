"""Собирает понятный учебный ноутбук и сохраняет его в analysis.ipynb."""

import nbformat as nbf


nb = nbf.v4.new_notebook()
nb["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb["metadata"]["language_info"] = {"name": "python", "version": "3"}

nb["cells"] = [
    nbf.v4.new_markdown_cell(
        """# Промежуточная аттестация 2: анализ RFSD

В работе используется **Pandas**, а графики строятся с помощью **Seaborn** и **Matplotlib**.

Источник: [The Russian Financial Statements Database (RFSD)](https://github.com/irlcode/RFSD).

Перед анализом данные сокращены до **1000 строк и 20 колонок**. Полный набор не загружается: скрипт `extract_sample.py` читает из удалённого Parquet только 20 выбранных колонок и 12 случайных групп строк. Для воспроизводимости используется `random_state=42`."""
    ),
    nbf.v4.new_markdown_cell(
        """## 1. Подготовка

Выбраны простые и содержательные признаки:

- возраст организации и четыре служебных флага;
- долгота и широта;
- основные статьи баланса: активы, капитал, обязательства, запасы и дебиторская задолженность;
- выручка, себестоимость, прибыль от продаж и чистая прибыль.

Финансовые показатели оставлены в единицах исходного датасета RFSD."""
    ),
    nbf.v4.new_code_cell(
        """from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 25)
pd.set_option("display.float_format", lambda value: f"{value:,.2f}")

DATA_PATH = Path("data/rfsd_2023_sample_1000x20.csv")

# Если локальной выборки нет, создаём её выборочным чтением удалённого Parquet.
if not DATA_PATH.exists():
    from extract_sample import main
    main()

df = pd.read_csv(DATA_PATH)

assert df.shape == (1000, 20), "Ожидалась таблица размером 1000 x 20"
print(f"Размер датасета: {df.shape[0]} строк x {df.shape[1]} колонок")"""
    ),
    nbf.v4.new_code_cell(
        """# Первые пять строк
df.head()"""
    ),
    nbf.v4.new_code_cell(
        """# Типы данных и доля пропусков
quality = pd.DataFrame({
    "тип": df.dtypes.astype(str),
    "пропусков": df.isna().sum(),
    "пропусков, %": (df.isna().mean() * 100).round(1),
})
quality"""
    ),
    nbf.v4.new_markdown_cell(
        """## 2. Описательная статистика

`count` показывает число непустых значений, `mean` — среднее, `50%` — медиану. Большой разрыв между средним и медианой часто указывает на асимметрию и выбросы."""
    ),
    nbf.v4.new_code_cell(
        """statistics = df.describe().T
statistics"""
    ),
    nbf.v4.new_code_cell(
        """negative_equity_share = (df["B_total_equity"] < 0).mean() * 100

print(f"Средняя выручка: {df['PL_revenue'].mean():,.1f}")
print(f"Медианная выручка: {df['PL_revenue'].median():,.1f}")
print(f"Компании на упрощённой форме отчётности: {df['simplified'].mean() * 100:.1f}%")
print(f"Компании с отрицательным капиталом: {negative_equity_share:.1f}%")
print(f"Пропуски в долгосрочных обязательствах: {df['B_longterm_liab'].isna().mean() * 100:.1f}%")"""
    ),
    nbf.v4.new_markdown_cell(
        """### Деталь 1 — финансовые показатели сильно скошены

Средняя выручка во много раз больше медианной. Значит, большинство компаний относительно небольшие, но в выборке есть несколько очень крупных организаций. Также заметны пропуски: например, долгосрочные обязательства указаны не у всех компаний. Это не обязательно ошибка — у части компаний их действительно может не быть."""
    ),
    nbf.v4.new_markdown_cell(
        """## 3. Гистограммы и выбросы

Рассмотрим выручку, активы и чистую прибыль. Для читаемости на графиках крайние 1% значений прижаты к границам 1-го и 99-го процентилей. Сами строки не удаляются и при расчётах используются полностью."""
    ),
    nbf.v4.new_code_cell(
        """hist_columns = {
    "PL_revenue": "Выручка",
    "B_assets": "Активы",
    "PL_net_profit": "Чистая прибыль",
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (column, title) in zip(axes, hist_columns.items()):
    values = df[column].dropna()
    lower = values.quantile(0.01)
    upper = values.quantile(0.99)
    values_for_plot = values.clip(lower=lower, upper=upper)

    sns.histplot(values_for_plot, bins=35, ax=ax, color="#4472C4")
    ax.set_title(f"{title}\\n(границы 1–99 процентилей)")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Количество компаний")

plt.tight_layout()
plt.show()"""
    ),
    nbf.v4.new_code_cell(
        """# Число выбросов по правилу 1.5 * IQR
outlier_rows = []

for column, title in hist_columns.items():
    values = df[column].dropna()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = (values < lower) | (values > upper)

    outlier_rows.append({
        "колонка": title,
        "Q1": q1,
        "медиана": values.median(),
        "Q3": q3,
        "минимум": values.min(),
        "максимум": values.max(),
        "выбросов": int(outliers.sum()),
        "выбросов, %": outliers.mean() * 100,
    })

outlier_table = pd.DataFrame(outlier_rows).set_index("колонка")
outlier_table"""
    ),
    nbf.v4.new_code_cell(
        """revenue_ratio = df["PL_revenue"].max() / df["PL_revenue"].median()
assets_ratio = df["B_assets"].max() / df["B_assets"].median()

print(f"Максимальная выручка больше медианной примерно в {revenue_ratio:,.0f} раз.")
print(f"Максимальные активы больше медианных примерно в {assets_ratio:,.0f} раз.")
print(f"Отрицательная чистая прибыль встречается у {(df['PL_net_profit'] < 0).sum()} компаний.")"""
    ),
    nbf.v4.new_markdown_cell(
        """### Деталь 2 — выбросов много, но они не обязательно ошибочны

По правилу IQR выбросами становятся 13–19% наблюдений в трёх рассмотренных колонках. Для финансовых данных это ожидаемо: размеры компаний различаются на порядки. Отрицательная чистая прибыль тоже имеет экономический смысл — это убыток, а не некорректное значение. Поэтому выбросы отмечаем, но автоматически не удаляем."""
    ),
    nbf.v4.new_markdown_cell(
        """## 4. Матрица корреляции всех 20 колонок

Используется корреляция Пирсона. Значение близкое к `1` означает сильную прямую связь, близкое к `-1` — сильную обратную связь."""
    ),
    nbf.v4.new_code_cell(
        """corr = df.corr(numeric_only=True)

plt.figure(figsize=(17, 13))
sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 6},
    square=True,
)
plt.title("Матрица корреляции 20 признаков RFSD")
plt.tight_layout()
plt.show()"""
    ),
    nbf.v4.new_code_cell(
        """# Пары с высокой корреляцией: |r| >= 0.80
strong_pairs = []

for i, first in enumerate(corr.columns):
    for second in corr.columns[i + 1:]:
        value = corr.loc[first, second]
        if abs(value) >= 0.80:
            strong_pairs.append({
                "колонка 1": first,
                "колонка 2": second,
                "корреляция": value,
            })

strong_corr = pd.DataFrame(strong_pairs)
strong_corr["модуль корреляции"] = strong_corr["корреляция"].abs()
strong_corr = strong_corr.sort_values("модуль корреляции", ascending=False)
strong_corr.head(15)"""
    ),
    nbf.v4.new_code_cell(
        """# Проверим три главные связи также ранговой корреляцией Спирмена
pairs_to_check = [
    ("B_assets", "B_liab"),
    ("PL_revenue", "PL_cost_of_sales"),
    ("B_current_assets", "B_receivables"),
]

comparison = []
for first, second in pairs_to_check:
    comparison.append({
        "пара": f"{first} — {second}",
        "Пирсон": df[[first, second]].corr(method="pearson").iloc[0, 1],
        "Спирмен": df[[first, second]].corr(method="spearman").iloc[0, 1],
    })

pd.DataFrame(comparison).set_index("пара")"""
    ),
    nbf.v4.new_markdown_cell(
        """### Деталь 3 — сильные связи объясняются бухгалтерской логикой

1. **Активы и пассивы (`B_assets` и `B_liab`)** имеют корреляцию почти `1`. Баланс строится по равенству «активы = капитал + обязательства», поэтому итог актива должен совпадать с итогом пассива.
2. **Выручка и себестоимость (`PL_revenue` и `PL_cost_of_sales`)** имеют сильную отрицательную корреляцию. Более крупная выручка обычно требует больших затрат, а себестоимость в RFSD записана со знаком минус.
3. **Оборотные активы и дебиторская задолженность** сильно положительно связаны, поскольку дебиторская задолженность входит в состав оборотных активов. Корреляция Пирсона здесь немного усиливается из-за крупнейших компаний, но высокая корреляция Спирмена подтверждает общую закономерность."""
    ),
    nbf.v4.new_markdown_cell(
        """## 5. Диаграммы рассеивания"""
    ),
    nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Для логарифмических осей оставляем положительные значения.
balance_plot = df[(df["B_assets"] > 0) & (df["B_liab"] > 0)]
sns.scatterplot(
    data=balance_plot,
    x="B_assets",
    y="B_liab",
    alpha=0.55,
    s=35,
    ax=axes[0],
)
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[0].set_title("Активы и пассивы")
axes[0].set_xlabel("Активы")
axes[0].set_ylabel("Пассивы")

# Себестоимость в RFSD отрицательная, поэтому на графике берём её модуль.
revenue_cost_plot = df[(df["PL_revenue"] > 0) & (df["PL_cost_of_sales"] < 0)].copy()
revenue_cost_plot["cost_abs"] = -revenue_cost_plot["PL_cost_of_sales"]
sns.scatterplot(
    data=revenue_cost_plot,
    x="PL_revenue",
    y="cost_abs",
    alpha=0.55,
    s=35,
    color="#C44E52",
    ax=axes[1],
)
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_title("Выручка и модуль себестоимости")
axes[1].set_xlabel("Выручка")
axes[1].set_ylabel("Себестоимость по модулю")

plt.tight_layout()
plt.show()"""
    ),
    nbf.v4.new_code_cell(
        """balance_difference = df["B_assets"] - df["B_liab"]

print("ИТОГОВЫЕ ВЫВОДЫ")
print(f"1. У {(balance_difference == 0).sum()} из 1000 компаний активы и пассивы совпадают точно.")
print(f"2. Корреляция выручки и себестоимости: {corr.loc['PL_revenue', 'PL_cost_of_sales']:.3f}.")
print(f"3. Медианная выручка ({df['PL_revenue'].median():,.1f}) намного ниже средней "
      f"({df['PL_revenue'].mean():,.1f}), поэтому распределение сильно скошено вправо.")
print(f"4. У {(df['B_total_equity'] < 0).sum()} компаний отрицательный капитал — это потенциальный признак финансовых проблем.")"""
    ),
    nbf.v4.new_markdown_cell(
        """## Общий вывод

Выборка неоднородна: рядом с множеством небольших компаний присутствуют очень крупные, поэтому средние значения и корреляции чувствительны к выбросам. При этом самые сильные связи не случайны — они отражают устройство бухгалтерской отчётности. Особенно наглядны практически точное равенство активов и пассивов и обратная связь выручки с себестоимостью."""
    ),
]

nbf.write(nb, "analysis.ipynb")
print("Создан analysis.ipynb")
