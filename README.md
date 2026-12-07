# Second-Hand Product Price Prediction

A beginner-friendly machine-learning project that estimates the resale price of second-hand marketplace products.

## Important dataset note
The included dataset is **synthetic (artificially generated)** for learning and demonstrating the workflow. It is not real Carousell transaction data and must not be presented as such. For a stronger portfolio project, replace it later with a properly licensed public resale/listing dataset and retrain the model.

## Features
- Product category, brand, condition, age, and original retail price
- Exploratory data analysis
- Random Forest regression
- Evaluation with MAE, RMSE, and R²
- Example prediction for a new listing

## Setup

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

Generate the sample dataset:

```bash
python generate_data.py
```

Train and evaluate the model:

```bash
python train_model.py
```

The script saves:
- `data/secondhand_products.csv`
- `outputs/actual_vs_predicted.png`
- `outputs/feature_importance.png`
- `outputs/metrics.txt`
- `outputs/price_model.joblib`

## How the model works
The model uses product details to estimate a resale price. Categorical fields are one-hot encoded, numerical fields are passed through, and a Random Forest Regressor learns relationships from the training data.

## Limitations and next improvements
- The sample data is synthetic and cannot establish real-world marketplace performance.
- Real prices also depend on location, demand, seasonality, seller reputation, listing quality, and market trends.
- Future work: use a licensed real dataset, compare Linear Regression/Random Forest/Gradient Boosting, add cross-validation, and build a simple web demo.

## Suggested interview explanation
"I built a resale-price prediction workflow using Python and scikit-learn. I prepared product attributes, explored the data, trained a Random Forest regression model, and evaluated its predictions using MAE, RMSE, and R². The current sample dataset is synthetic, so my next step is to validate the approach on real, licensed marketplace data."
