import pandas as pd
from typing import Tuple
import os
from io import BytesIO


def load_table(file_bytes_or_path, filename: str = None) -> Tuple[pd.DataFrame, str]:
    """Load CSV/Excel/JSON/Parquet from bytes or file path and return (df, detected_type).

    file_bytes_or_path: either a bytes-like object / file-like object or a filesystem path (str/Path).
    filename: optional, used to guess format if file_bytes_or_path is bytes-like.
    """
    # Helper to guess format
    name = None
    if isinstance(file_bytes_or_path, (str, os.PathLike)):
        # file path
        path = str(file_bytes_or_path)
        name = os.path.basename(path).lower()
        if name.endswith('.csv'):
            df = pd.read_csv(path)
            fmt = 'csv'
        elif name.endswith('.xlsx') or name.endswith('.xls'):
            df = pd.read_excel(path)
            fmt = 'excel'
        elif name.endswith('.json'):
            df = pd.read_json(path)
            fmt = 'json'
        elif name.endswith('.parquet'):
            df = pd.read_parquet(path)
            fmt = 'parquet'
        else:
            # fallback to csv then json
            try:
                df = pd.read_csv(path)
                fmt = 'csv'
            except Exception:
                df = pd.read_json(path)
                fmt = 'json'
        return df, fmt

    # Else assume bytes or file-like
    if filename:
        name = filename.lower()

    # Normalize to BytesIO
    if hasattr(file_bytes_or_path, 'read'):
        bio = file_bytes_or_path
    else:
        bio = BytesIO(file_bytes_or_path)

    if name and name.endswith('.csv'):
        df = pd.read_csv(bio)
        fmt = 'csv'
    elif name and (name.endswith('.xlsx') or name.endswith('.xls')):
        bio.seek(0)
        df = pd.read_excel(bio)
        fmt = 'excel'
    elif name and name.endswith('.json'):
        bio.seek(0)
        df = pd.read_json(bio)
        fmt = 'json'
    elif name and name.endswith('.parquet'):
        bio.seek(0)
        df = pd.read_parquet(bio)
        fmt = 'parquet'
    else:
        # Try CSV then JSON as fallback
        bio.seek(0)
        try:
            df = pd.read_csv(bio)
            fmt = 'csv'
        except Exception:
            bio.seek(0)
            df = pd.read_json(bio)
            fmt = 'json'
    return df, fmt


def summarize_dataframe(df, n=5):
    return df.head(n)
