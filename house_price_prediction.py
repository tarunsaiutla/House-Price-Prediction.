
# House Price Prediction Using Machine Learning
# Created by Utla Tarun Sai

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("dataset/house_data.csv")

print("HOUSE PRICE PREDICTION PROJECT")
print("=" * 40)

# Separate features and target
X = data[["area_sqft", "bedrooms", "floors", "age"]]
y = data["price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    )
}

results = {}
trained_models = {}

# Evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results[name] = {"MAE": mae, "R2": r2}
    trained_models[name] = model

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("R2 Score:", round(r2, 3))

# Select model with lower MAE
best_model_name = min(results, key=lambda name: results[name]["MAE"])
best_model = trained_models[best_model_name]

print("\nBest model based on MAE:", best_model_name)

# Model comparison graph
names = list(results.keys())
mae_values = [results[name]["MAE"] for name in names]

plt.figure(figsize=(8, 5))
plt.bar(names, mae_values)
plt.title("Model Comparison - Mean Absolute Error")
plt.ylabel("Mean Absolute Error (Rs.)")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

# Actual vs Predicted graph
predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title(f"Actual vs Predicted - {best_model_name}")
plt.tight_layout()
plt.savefig("house_price_prediction.png", dpi=300)
plt.show()

# User input
print("\nENTER HOUSE DETAILS")

area = float(input("Enter area in square feet: "))
bedrooms = int(input("Enter number of bedrooms: "))
floors = int(input("Enter number of floors: "))
age = int(input("Enter house age in years: "))

new_house = pd.DataFrame(
    [[area, bedrooms, floors, age]],
    columns=["area_sqft", "bedrooms", "floors", "age"]
)

predicted_price = best_model.predict(new_house)[0]

print("\nEstimated House Price:")
print("Rs.", round(predicted_price, 2))
