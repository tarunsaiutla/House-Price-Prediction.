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
- Understand Linear Regression.
- Analyze housing data.
- Evaluate model performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Algorithm
Linear Regression

## Project Structure
- dataset/house_data.csv
- house_price_prediction.py
- requirements.txt
- README.md

## How to Run
1. Install Python.
2. Install libraries using:
   pip install -r requirements.txt
3. Run:
   python house_price_prediction.py

## Created By
Utla Tarun Sai

## Project Output

The following graph compares actual house prices with the prices predicted by the Linear Regression model.

![Actual vs Predicted House Prices](house_price_prediction.png)

## Sample Prediction

Example input:

- Area: 1500 square feet
- Bedrooms: 3
- Floors: 2
- House Age: 5 years

Predicted House Price:

Rs. 4136845.65

## Model Evaluation

- Algorithm: Linear Regression
- Mean Absolute Error: 112738.31
- R2 Score: 0.994

## Note
This project uses a small illustrative dataset for learning and demonstration. Predictions should not be treated as actual market valuations.

## Model Comparison

This project compares two Machine Learning algorithms:
- Linear Regression
- Random Forest Regression

Evaluation metrics:
- Mean Absolute Error (MAE)
- R2 Score

Linear Regression achieved a lower MAE on the test dataset.

## Model Comparison Graph

![Model Comparison](model_comparison.png)

## Actual vs Predicted Graph

![House Price Prediction](house_price_prediction.png)

## Project Output

The model accepts house details and predicts an estimated house price.
