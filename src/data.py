import numpy as np
import pandas as pd

from src.config import CSV_NAME, DATA, EXPECTED_COLUMNS, TARGET, TIME


def load_data(path=DATA):
    """Read the UCI CSV straight from the archive and check its shape and timeline."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/download_data.py")
    data = pd.read_csv(path, compression={"method": "zip", "archive_name": CSV_NAME})
    if list(data.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Expected columns {EXPECTED_COLUMNS}. Found {list(data.columns)}.")

    data[TIME] = pd.to_datetime(data[TIME], format="%Y-%m-%d %H:%M:%S")
    numeric = data.drop(columns=TIME).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("The dataset contains missing or non-finite values.")
    if not data[TIME].is_monotonic_increasing or data[TIME].duplicated().any():
        raise ValueError("Timestamps must be unique and in order.")
    if not data[TIME].diff().dropna().eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("Expected one reading every 10 minutes with no gaps.")
    if (data[TARGET] <= 0).any():
        raise ValueError("Appliance energy must be positive.")
    return data.reset_index(drop=True)
