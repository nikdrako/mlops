"""Generate synthetic house_rent.csv for CI environment.

This script creates a small synthetic dataset matching the schema of
the real house_rent.csv so that the ML pipeline can run in CI where
DVC remote storage is not available.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def main():
    np.random.seed(42)
    n = 2000  # small dataset for CI speed

    cities = ["Mumbai", "Delhi", "Bangalore", "Kolkata", "Chennai", "Hyderabad"]
    area_types = ["Super Area", "Carpet Area", "Built Area"]
    furnishing = ["Unfurnished", "Semi-Furnished", "Furnished"]
    tenant = ["Bachelors/Family", "Bachelors", "Family"]
    poc = ["Contact Owner", "Contact Agent", "Contact Builder"]

    bhk = np.random.choice([1, 2, 3, 4], size=n, p=[0.2, 0.4, 0.3, 0.1])
    size = (bhk * 400 + np.random.randint(-100, 300, size=n)).clip(200)
    bathroom = (bhk + np.random.choice([-1, 0, 0, 1], size=n)).clip(1)
    year_built = np.random.randint(1990, 2022, size=n)

    floors = []
    for _ in range(n):
        total = np.random.randint(1, 20)
        fl = np.random.randint(0, total + 1)
        fl_str = "Ground" if fl == 0 else str(fl)
        floors.append(f"{fl_str} out of {total}")

    base_rent = bhk * 8000 + size * 10 + bathroom * 2000
    noise = np.random.normal(0, 3000, size=n)
    rent = (base_rent + noise).clip(2000).astype(int)

    df = pd.DataFrame(
        {
            "Property ID": [f"PID-{i}" for i in range(n)],
            "Posted On": pd.date_range("2022-01-01", periods=n, freq="h").strftime("%Y-%m-%d"),
            "BHK": bhk,
            "Rent": rent,
            "Size": size,
            "Floor": floors,
            "Area Type": np.random.choice(area_types, size=n),
            "Area Locality": [f"Locality_{i % 100}" for i in range(n)],
            "City": np.random.choice(cities, size=n),
            "Furnishing Status": np.random.choice(furnishing, size=n),
            "Tenant Preferred": np.random.choice(tenant, size=n),
            "Bathroom": bathroom,
            "Point of Contact": np.random.choice(poc, size=n),
            "Year Built": year_built,
        }
    )

    output_path = Path("data/raw/house_rent.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic dataset: {output_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
