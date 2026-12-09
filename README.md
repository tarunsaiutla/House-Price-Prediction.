
# House Price Prediction Using Machine Learning

## Project Overview

This project predicts estimated house prices using Python and Machine Learning.

The model uses:
- House area (square feet)
- Number of bedrooms
- Number of floors
- Age of the house

## Objectives

- Predict estimated house prices.
- Understand Machine Learning algorithms.
- Analyze housing data.
- Evaluate and compare model performance.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Algorithms

This project compares:
- Linear Regression
- Random Forest Regression

## Evaluation Metrics

- Mean Absolute Error (MAE)
- R2 Score

Linear Regression achieved a lower MAE on the test dataset.

## Project Structure

- dataset/house_data.csv
- house_price_prediction.py
- house_price_prediction.png
- model_comparison.png
- requirements.txt
- README.md

## How to Run

1. Install Python.
2. Install the required libraries:

   pip install -r requirements.txt

3. Run the project:

   python house_price_prediction.py

## Sample Prediction

Example input:
- Area: 1500 square feet
- Bedrooms: 3
- Floors: 2
- House Age: 5 years

Example predicted price:

Rs. 4136845.65

## Model Evaluation

The models are evaluated using MAE and R2 Score. Linear Regression performed better than Random Forest on the current test split.

## Model Comparison Graph

![Model Comparison](model_comparison.png)

## Actual vs Predicted Graph

![House Price Prediction](house_price_prediction.png)

## Note

This project uses a small illustrative dataset for learning and demonstration. Predictions should not be treated as actual market valuations.

## Created By

Utla Tarun Sai
