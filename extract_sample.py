"""Создание компактной выборки RFSD: 1000 строк и 20 колонок."""

from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


DATA_URL = (
    "https://huggingface.co/datasets/irlspbru/RFSD/resolve/main/"
    "RFSD/year%3D2023/part-0.parquet"
)

SOURCE_COLUMNS = [
    "age",
    "imputed",
    "simplified",
    "articulated",
    "totals_adjustment",
    "lon",
    "lat",
    "line_1100",
    "line_1200",
    "line_1210",
    "line_1230",
    "line_1300",
    "line_1400",
    "line_1500",
    "line_1600",
    "line_1700",
    "line_2110",
    "line_2120",
    "line_2200",
    "line_2400",
]

RENAME_COLUMNS = {
    "line_1100": "B_noncurrent_assets",
    "line_1200": "B_current_assets",
    "line_1210": "B_inventories",
    "line_1230": "B_receivables",
    "line_1300": "B_total_equity",
    "line_1400": "B_longterm_liab",
    "line_1500": "B_shortterm_liab",
    "line_1600": "B_assets",
    "line_1700": "B_liab",
    "line_2110": "PL_revenue",
    "line_2120": "PL_cost_of_sales",
    "line_2200": "PL_profit_from_sales",
    "line_2400": "PL_net_profit",
}


def main() -> None:
    rng = np.random.default_rng(42)

    # fsspec и PyArrow запрашивают только метаданные и нужные куски Parquet-файла.
    with fsspec.open(DATA_URL, "rb", block_size=5 * 1024 * 1024) as remote_file:
        parquet = pq.ParquetFile(remote_file)
        row_groups = rng.choice(parquet.num_row_groups, size=12, replace=False)
        table = parquet.read_row_groups(row_groups.tolist(), columns=SOURCE_COLUMNS)

    candidates = table.to_pandas()
    candidates = candidates[
        candidates["line_1600"].notna()
        & candidates["line_2110"].notna()
    ]

    if len(candidates) < 1000:
        raise RuntimeError(f"После фильтра осталось только {len(candidates)} строк")

    sample = candidates.sample(n=1000, random_state=42)
    sample = sample.rename(columns=RENAME_COLUMNS).reset_index(drop=True)

    output = Path("data/rfsd_2023_sample_1000x20.csv")
    output.parent.mkdir(exist_ok=True)
    sample.to_csv(output, index=False)

    print(f"Сохранено: {output}")
    print(f"Размер: {sample.shape[0]} строк x {sample.shape[1]} колонок")


if __name__ == "__main__":
    main()
