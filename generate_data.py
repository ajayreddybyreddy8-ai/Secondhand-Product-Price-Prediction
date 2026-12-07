"""Generate a clearly labelled synthetic second-hand marketplace dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_ROWS = 1200

def main():
    rng = np.random.default_rng(RANDOM_STATE)
    categories = ["Phone", "Laptop", "Camera", "Headphones", "Gaming"]
    brands = {
        "Phone": ["Apple", "Samsung", "Google"],
        "Laptop": ["Apple", "Dell", "Lenovo", "HP"],
        "Camera": ["Canon", "Nikon", "Sony"],
        "Headphones": ["Sony", "Bose", "JBL"],
        "Gaming": ["Sony", "Microsoft", "Nintendo"],
    }
    retail_ranges = {
        "Phone": (180, 1400), "Laptop": (350, 2500),
        "Camera": (250, 2200), "Headphones": (40, 500),
        "Gaming": (180, 900),
    }
    category = rng.choice(categories, N_ROWS)
    rows = []
    condition_factor = {"Like New": 0.82, "Good": 0.68, "Fair": 0.50, "Poor": 0.32}

    for cat in category:
        brand = rng.choice(brands[cat])
        low, high = retail_ranges[cat]
        retail = float(rng.uniform(low, high))
        age = int(rng.integers(0, 8))
        condition = rng.choice(list(condition_factor), p=[0.20, 0.42, 0.28, 0.10])
        # A simulated pricing rule with noise; this is not real market data.
        depreciation = max(0.12, 1 - 0.13 * age)
        brand_bonus = 1.06 if brand in ["Apple", "Sony", "Bose"] else 1.0
        noise = rng.normal(0, 0.055)
        price = retail * condition_factor[condition] * depreciation * brand_bonus
        price = max(8.0, price * (1 + noise))
        rows.append({
            "category": cat,
            "brand": brand,
            "condition": condition,
            "age_years": age,
            "original_price": round(retail, 2),
            "resale_price": round(price, 2),
        })

    df = pd.DataFrame(rows)
    out = Path("data")
    out.mkdir(exist_ok=True)
    path = out / "secondhand_products.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} synthetic rows to {path.resolve()}")
    print("Reminder: synthetic practice data, not real marketplace data.")

if __name__ == "__main__":
    main()
