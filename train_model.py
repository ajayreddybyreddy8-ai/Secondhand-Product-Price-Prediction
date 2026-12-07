"""Explore, train, evaluate, and save a resale-price regression model."""
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data/secondhand_products.csv")
OUTPUT_DIR = Path("outputs")

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found. Run: python generate_data.py")

    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("\nDataset preview:")
    print(df.head())
    print("\nDataset information:")
    print(df.info())
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nAverage resale price by category:")
    print(df.groupby("category")["resale_price"].mean().sort_values(ascending=False))

    # Simple exploratory chart
    df.boxplot(column="resale_price", by="category", rot=25)
    plt.title("Resale Price by Product Category")
    plt.suptitle("")
    plt.xlabel("Category")
    plt.ylabel("Resale price (dataset currency units)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_by_category.png", dpi=150)
    plt.close()

    features = ["category", "brand", "condition", "age_years", "original_price"]
    target = "resale_price"
    X = df[features]
    y = df[target]

    categorical = ["category", "brand", "condition"]
    numerical = ["age_years", "original_price"]
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numerical", "passthrough", numerical),
        ]
    )

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    metrics = (
        "Evaluation on held-out synthetic test data\n"
        f"MAE: {mae:.2f}\nRMSE: {rmse:.2f}\nR2: {r2:.3f}\n"
        "\nThese scores describe only this synthetic practice dataset.\n"
    )
    (OUTPUT_DIR / "metrics.txt").write_text(metrics, encoding="utf-8")
    print("\n" + metrics)

    comparison = pd.DataFrame({"actual": y_test, "predicted": predictions})
    comparison.plot.scatter(x="actual", y="predicted", alpha=0.6)
    plt.title("Actual vs Predicted Resale Prices")
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Permutation-free built-in importance after one-hot encoding
    feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(12)
    importance.sort_values().plot(kind="barh")
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(pipeline, OUTPUT_DIR / "price_model.joblib")

    example = pd.DataFrame([{
        "category": "Phone",
        "brand": "Apple",
        "condition": "Good",
        "age_years": 2,
        "original_price": 900.0,
    }])
    estimated_price = pipeline.predict(example)[0]
    print(f"Example estimated resale price: {estimated_price:.2f}")
    print("Saved model and charts in the outputs/ folder.")

if __name__ == "__main__":
    main()
