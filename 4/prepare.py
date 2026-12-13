import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
GROUPS = ["Редкие", "Нерегулярные", "Регулярные"]


def load_config():
    return json.loads((FOLDER / "config.json").read_text())


def prepare_panel(config):
    source = FOLDER.parent / "1/data/Online Retail.xlsx"
    if not source.exists():
        with urlopen(config["source_url"], timeout=120) as response:
            archive = ZipFile(BytesIO(response.read()))
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(archive.read("Online Retail.xlsx"))
    raw = pd.read_excel(source, dtype={"InvoiceNo": str, "StockCode": str})
    unique = raw.drop_duplicates()
    valid = (
        ~unique["InvoiceNo"].str.upper().str.startswith("C", na=True)
        & unique["Quantity"].gt(0)
        & unique["UnitPrice"].gt(0)
        & unique["StockCode"].str.fullmatch(r"\d{5}[A-Za-z]*", na=False)
    )
    sales = unique.loc[valid].copy()
    sales["date"] = sales["InvoiceDate"].dt.normalize()
    last_complete = raw["InvoiceDate"].max().normalize() - pd.Timedelta(days=1)
    end = min(last_complete, pd.Timestamp(config["test_end"]))
    sales = sales.loc[sales["date"].le(end)]
    dates = pd.date_range(raw["InvoiceDate"].min().normalize(), end, name="date")
    daily = sales.groupby(["date", "StockCode"])["Quantity"].sum().unstack(fill_value=0)
    panel = daily.reindex(dates, fill_value=0).astype("int32")
    train = panel.loc[: config["train_end"]]
    first_sale = train.gt(0).idxmax()
    eligible = (train.gt(0).sum() >= config["min_active_days"]) & first_sale.le(
        pd.Timestamp(config["train_end"]) - pd.Timedelta(days=config["context"] + config["horizon"] - 1)
    )
    panel = panel.loc[:, eligible].sort_index(axis=1)
    train = panel.loc[: config["train_end"]]
    first_sale = first_sale.loc[panel.columns]
    observed_days = (train.index[-1] - first_sale).dt.days + 1
    items = pd.DataFrame(
        {
            "first_sale": first_sale,
            "train_days": observed_days,
            "active_days": train.gt(0).sum(),
            "train_mean": train.sum() / observed_days,
        }
    )
    items["active_share"] = items["active_days"] / items["train_days"]
    low, high = config["activity_thresholds"]
    items["group"] = np.select(
        [items["active_share"] < low, items["active_share"] < high], GROUPS[:2], default=GROUPS[2]
    )
    items["scale"] = items["train_mean"].clip(lower=1)
    train_sales = sales.loc[sales["date"].le(config["train_end"])]
    names = train_sales.groupby("StockCode")["Description"].agg(
        lambda x: x.dropna().iloc[-1] if x.notna().any() else ""
    )
    items["description"] = names.reindex(items.index)
    items.index.name = "StockCode"
    report = {
        "raw_rows": len(raw),
        "duplicate_rows": len(raw) - len(unique),
        "clean_rows": len(sales),
        "products_before_selection": panel.shape[1] + int((~eligible).sum()),
        "products": panel.shape[1],
        "days": len(panel),
        "start": str(dates[0].date()),
        "end": str(dates[-1].date()),
    }
    output = FOLDER / "data"
    output.mkdir(exist_ok=True)
    panel.to_csv(output / "daily.csv.gz", compression={"method": "gzip", "mtime": 0})
    items.to_csv(output / "items.csv")
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    return panel, items, report


def load_panel():
    panel = pd.read_csv(FOLDER / "data/daily.csv.gz", index_col="date", parse_dates=["date"])
    items = pd.read_csv(
        FOLDER / "data/items.csv", dtype={"StockCode": str}, index_col="StockCode", parse_dates=["first_sale"]
    )
    report = json.loads((FOLDER / "data/preparation.json").read_text())
    return panel, items, report


if __name__ == "__main__":
    _, items, report = prepare_panel(load_config())
    print(report)
    print(items.groupby("group").size())
