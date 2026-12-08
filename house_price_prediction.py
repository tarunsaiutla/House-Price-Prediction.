# House Price Prediction
# Created by Utla Tarun Sai

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("dataset/house_data.csv")

print("House Price Prediction Project")
print("--------------------------------")

# Separate input features and target
X = data[["area_sqft", "bedrooms", "floors", "age"]]
y = data["price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 3))

# Get house details from user
print("\nEnter House Details")

area = float(input("Enter area in square feet: "))
bedrooms = int(input("Enter number of bedrooms: "))
floors = int(input("Enter number of floors: "))
age = int(input("Enter house age in years: "))

# Predict house price
new_house = pd.DataFrame(
    [[area, bedrooms, floors, age]],
    columns=["area_sqft", "bedrooms", "floors", "age"]
)

predicted_price = model.predict(new_house)[0]

print("\nEstimated House Price:")
print("Rs.", round(predicted_price, 2))

# Plot actual vs predicted prices
plt.scatter(y_test, predictions)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.tight_layout()
plt.savefig("house_price_prediction.png", dpi=300)
