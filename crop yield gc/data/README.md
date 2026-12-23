
# Indian Crop Yield Prediction Using Machine Learning

## Project Overview

This project predicts crop yield using agricultural, soil and environmental factors.

The system combines crop production data with weather and soil information to estimate crop yield.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Gradio

## Machine Learning Algorithms

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Dataset Information

The project uses three CSV files:

1. crop_yield.csv
2. state_weather_data_1997_2020.csv
3. state_soil_data.csv

## Input Features

- Crop
- Year
- Season
- State
- Cultivated Area
- Fertilizer
- Pesticide
- Average Temperature
- Total Rainfall
- Average Humidity
- Nitrogen
- Phosphorus
- Potassium
- Soil pH

## Target Variable

Yield

## Model Evaluation

Models are compared using:

- R2 Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the project:

python app.py

The Gradio interface will open in your browser.

## Output

The project saves:

- Trained machine learning model
- Model comparison CSV
- Model metadata
- EDA graphs

## Important Note

Predictions are estimates and depend on the quality and range of the training data.
