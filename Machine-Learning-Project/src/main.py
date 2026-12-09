"""Multiple Linear Regression - Revenue Prediction.

Trains a linear regression model that predicts monthly revenue from
operational expenses, prints evaluation metrics, saves plots, and
predicts revenue for a new example.

Run from the project root:
    python src/main.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "dataset.csv"
OUTPUT_DIR = ROOT / "outputs"

FEATURES = ["Transportation", "Stationery", "Packaging",
            "Advertising", "Employee_Salaries"]
TARGET = "Revenue"


def load_data(path=DATA_PATH):
    data = pd.read_csv(path)
    print(f"Loaded {data.shape[0]} rows x {data.shape[1]} columns")
    print("Missing values per column:\n", data.isna().sum(), "\n", sep="")
    return data


def train(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def show_coefficients(model):
    coefficients = pd.DataFrame({"Feature": FEATURES, "Coefficient": model.coef_})
    print(coefficients.to_string(index=False))
    print("Intercept:", round(model.intercept_, 2), "\n")


def evaluate(y_test, y_pred, n_features):
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    n = len(y_test)
    adjusted_r2 = 1 - (1 - r2) * ((n - 1) / (n - n_features - 1))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    print("Model Evaluation Metrics:")
    print("--------------------------")
    print("Mean Absolute Error (MAE):", round(mae, 2))
    print("Mean Squared Error (MSE):", round(mse, 2))
    print("Root Mean Squared Error (RMSE):", round(rmse, 2))
    print("R-squared (R²):", round(r2, 3))
    print("Adjusted R-squared:", round(adjusted_r2, 3))
    print("Mean Absolute Percentage Error (MAPE):", round(mape, 2), "%\n")


def plot_actual_vs_predicted(y_test, y_pred):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             color="red", linewidth=2)
    plt.xlabel("Actual Revenue")
    plt.ylabel("Predicted Revenue")
    plt.title("Actual vs Predicted Revenue")
    plt.grid(True)
    path = OUTPUT_DIR / "actual_vs_predicted.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved", path.relative_to(ROOT))


def plot_feature_relationships(X_train, y_train):
    plt.figure(figsize=(15, 12))
    for i, feature in enumerate(FEATURES, 1):
        plt.subplot(3, 2, i)
        x = X_train[feature]
        single = LinearRegression().fit(x.values.reshape(-1, 1), y_train)
        x_line = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
        plt.scatter(x, y_train, alpha=0.4)
        plt.plot(x_line, single.predict(x_line), color="red")
        plt.title(f"{feature} vs Revenue")
        plt.xlabel(feature)
        plt.ylabel("Revenue")
        plt.grid(True)
    plt.tight_layout()
    path = OUTPUT_DIR / "feature_vs_revenue.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved", path.relative_to(ROOT))


def predict_new(model):
    new_data = pd.DataFrame({
        "Transportation": [45000],
        "Stationery": [3500],
        "Packaging": [9000],
        "Advertising": [15000],
        "Employee_Salaries": [120000],
    })
    predicted = model.predict(new_data)[0]
    print("\nPredicted Monthly Revenue for new input:", round(predicted, 2))


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0)

    model = train(X_train, y_train)
    show_coefficients(model)

    y_pred = model.predict(X_test)
    evaluate(y_test, y_pred, X_test.shape[1])

    plot_actual_vs_predicted(y_test, y_pred)
    plot_feature_relationships(X_train, y_train)
    predict_new(model)


if __name__ == "__main__":
    main()
