import pandas as pd
from typing import Tuple


def load_table(file_bytes, filename: str) -> Tuple[pd.DataFrame, str]:
    """Load CSV/Excel/JSON/Parquet from uploaded file bytes and return (df, detected_type).

    filename should be used to guess format from extension.
    """
    name = filename.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(file_bytes)
        fmt = "csv"
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(file_bytes)
        fmt = "excel"
    elif name.endswith(".json"):
        df = pd.read_json(file_bytes)
        fmt = "json"
    elif name.endswith(".parquet"):
        df = pd.read_parquet(file_bytes)
        fmt = "parquet"
    else:
        # Try CSV then JSON as fallback
        try:
            df = pd.read_csv(file_bytes)
            fmt = "csv"
        except Exception:
            df = pd.read_json(file_bytes)
            fmt = "json"
    return df, fmt


def summarize_dataframe(df, n=5):
    return df.head(n)
