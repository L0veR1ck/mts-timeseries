import sys
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent / "1"))
from analysis import load_data, select_product  # noqa: E402


def daily_sales(data):
    dates = pd.date_range(
        data["InvoiceDate"].min().normalize(),
        data["InvoiceDate"].max().normalize() - pd.Timedelta(days=1),
        freq="D",
        name="date",
    )
    parts = {}
    for code in ("20725", "20726"):
        _, sales, _ = select_product(data, code)
        assert sales["Country"].notna().all()
        market = sales["Country"].eq("United Kingdom").map({True: "UK", False: "export"})
        by_market = sales.groupby([sales["InvoiceDate"].dt.normalize(), market])["Quantity"].sum().unstack(fill_value=0)
        for name in ("UK", "export"):
            parts[f"{code}_{name}"] = by_market[name].reindex(dates, fill_value=0)
    return pd.DataFrame(parts, index=dates)


if __name__ == "__main__":
    raw = load_data(FOLDER.parent / "1/data/Online Retail.xlsx")
    output = FOLDER / "data/daily.csv"
    output.parent.mkdir(exist_ok=True)
    daily_sales(raw).to_csv(output)
