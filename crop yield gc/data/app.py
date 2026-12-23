
# ============================================================
# INDIAN CROP YIELD PREDICTION USING MACHINE LEARNING
# EDA + MODEL TRAINING + GRADIO INTERFACE
# ============================================================

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

FEATURES = [
    "crop",
    "year",
    "season",
    "state",
    "area",
    "fertilizer",
    "pesticide",
    "avg_temp_c",
    "total_rainfall_mm",
    "avg_humidity_percent",
    "N",
    "P",
    "K",
    "pH"
]

CATEGORICAL = ["crop", "season", "state"]

NUMERIC = [column for column in FEATURES
           if column not in CATEGORICAL]


# ============================================================
# 2. LOAD DATASETS
# ============================================================


def load_datasets():
    import os

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    crop_path = os.path.join(BASE_DIR, "crop_yield.csv")
    weather_path = os.path.join(BASE_DIR, "state_weather_data_1997_2020.csv")
    soil_path = os.path.join(BASE_DIR, "state_soil_data.csv")

    crop = pd.read_csv(crop_path)
    weather = pd.read_csv(weather_path)
    soil = pd.read_csv(soil_path)

    # Clean column names
    crop.columns = crop.columns.str.strip().str.lower()
    weather.columns = weather.columns.str.strip().str.lower()
    soil.columns = soil.columns.str.strip().str.lower()

    # Correct first column names
    crop = crop.rename(columns={"67899crop": "crop"})
    weather = weather.rename(columns={"32state": "state"})
    soil = soil.rename(columns={"66state": "state"})
    # Convert soil column names to the expected format
    soil = soil.rename(columns={
    "n": "N",
    "p": "P",
    "k": "K",
    "ph": "pH"
    })

    print("\nAll datasets loaded successfully!")
    print("Crop dataset:", crop.shape)
    print("Weather dataset:", weather.shape)
    print("Soil dataset:", soil.shape)

    print("\nCROP COLUMNS:", crop.columns.tolist())
    print("WEATHER COLUMNS:", weather.columns.tolist())
    print("SOIL COLUMNS:", soil.columns.tolist())

    return crop, weather, soil


# ============================================================
# 3. DATA CLEANING AND MERGING
# ============================================================

def prepare_data(crop, weather, soil):

    required_crop = {
        "crop", "year", "season", "state", "area",
        "production", "fertilizer", "pesticide", "yield"
    }

    required_weather = {
        "state", "year", "avg_temp_c",
        "total_rainfall_mm", "avg_humidity_percent"
    }

    required_soil = {"state", "N", "P", "K", "pH"}

    for name, frame, required in [
        ("crop", crop, required_crop),
        ("weather", weather, required_weather),
        ("soil", soil, required_soil)
    ]:
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

    # Standardize state names
    for frame in [crop, weather, soil]:
        frame["state"] = (
            frame["state"].astype("string").str.strip().str.lower()
        )

    crop["year"] = pd.to_numeric(crop["year"], errors="coerce")
    weather["year"] = pd.to_numeric(
        weather["year"], errors="coerce"
    )

    # Check duplicate merge keys
    if weather.duplicated(["state", "year"]).any():
        raise ValueError(
            "Duplicate state/year records found in weather data."
        )

    if soil.duplicated(["state"]).any():
        raise ValueError(
            "Duplicate state records found in soil data."
        )

    # Merge crop and weather data
    df = pd.merge(
        crop,
        weather,
        on=["state", "year"],
        how="left"
    )

    # Merge soil data
    df = pd.merge(
        df,
        soil,
        on="state",
        how="left"
    )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates()

    df["yield"] = pd.to_numeric(
        df["yield"], errors="coerce"
    )

    df = df.dropna(subset=["yield"])

    print("\nDatasets merged successfully!")
    print("Final dataset shape:", df.shape)

    return df


# ============================================================
# 4. BASIC DATA UNDERSTANDING
# ============================================================

def basic_analysis(df):

    print("\nFIRST FIVE ROWS")
    print(df.head())

    print("\nDATASET INFORMATION")
    df.info()

    print("\nSTATISTICAL SUMMARY")
    print(df.describe())

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    print("\nNUMBER OF CROPS:", df["crop"].nunique())
    print("NUMBER OF STATES:", df["state"].nunique())

    print("\nAVAILABLE SEASONS")
    print(df["season"].unique())


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS
# ============================================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


def perform_eda(df):

    print("\nSTARTING EXPLORATORY DATA ANALYSIS...")

    # 1. Top crops by median yield
    values = (
        df.groupby("crop")["yield"]
        .median()
        .nlargest(10)
        .sort_values()
    )

    values.plot(
        kind="barh",
        figsize=(10, 6),
        title="Top 10 Crops by Median Yield"
    )

    plt.xlabel("Median Yield")
    save_plot("01_top_crops_by_yield.png")

    # 2. Total production by crop
    values = (
        df.groupby("crop")["production"]
        .sum()
        .nlargest(10)
        .sort_values()
    )

    values.plot(
        kind="barh",
        figsize=(10, 6),
        title="Top 10 Crops by Total Production"
    )

    plt.xlabel("Total Production")
    save_plot("02_production_by_crop.png")

    # 3. Cultivated area by crop
    values = (
        df.groupby("crop")["area"]
        .sum()
        .nlargest(10)
        .sort_values()
    )

    values.plot(
        kind="barh",
        figsize=(10, 6),
        title="Top 10 Crops by Cultivated Area"
    )

    plt.xlabel("Total Area")
    save_plot("03_area_by_crop.png")

    # 4. Yield across seasons
    plt.figure(figsize=(11, 6))

    sns.boxplot(
        data=df,
        x="season",
        y="yield",
        showfliers=False
    )

    plt.xticks(rotation=30)
    plt.title("Crop Yield Across Seasons")

    save_plot("04_yield_by_season.png")

    # Common crops
    common_crops = df["crop"].value_counts().head(5).index

    crop_weather = df[
        df["crop"].isin(common_crops)
    ].copy()

    # 5, 6 and 7. Weather against yield
    weather_features = [
        ("total_rainfall_mm", "Rainfall (mm)", 5),
        ("avg_temp_c", "Average Temperature (C)", 6),
        ("avg_humidity_percent", "Average Humidity (%)", 7)
    ]

    for column, label, number in weather_features:

        plot = sns.relplot(
            data=crop_weather,
            x=column,
            y="yield",
            col="crop",
            col_wrap=3,
            kind="scatter",
            height=3.5,
            facet_kws={"sharey": False}
        )

        plot.set_axis_labels(label, "Yield")

        plot.fig.suptitle(
            f"{label} vs Yield Across Crops",
            y=1.03
        )

        plot.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"{number:02d}_weather_vs_yield.png"
            ),
            dpi=150
        )

        plt.show()
        plt.close("all")

    # 8. Rainfall vs temperature
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="avg_temp_c",
        y="total_rainfall_mm",
        hue="season",
        alpha=0.6
    )

    plt.title("Rainfall vs Average Temperature")
    save_plot("08_rainfall_vs_temperature.png")

    # 9. Crop yield over years
    yearly_yield = df.groupby("year")["yield"].median()

    yearly_yield.plot(
        figsize=(11, 6),
        marker="o",
        title="Median Crop Yield Over the Years"
    )

    plt.xlabel("Year")
    plt.ylabel("Median Yield")

    save_plot("09_yield_over_years.png")

    # 10. Yield by state
    values = (
        df.groupby("state")["yield"]
        .median()
        .nlargest(10)
        .sort_values()
    )

    values.plot(
        kind="barh",
        figsize=(10, 6),
        title="Top 10 States by Median Yield"
    )

    save_plot("10_yield_by_state.png")

    # 11. Total production by state
    values = (
        df.groupby("state")["production"]
        .sum()
        .nlargest(10)
        .sort_values()
    )

    values.plot(
        kind="barh",
        figsize=(10, 6),
        title="Top 10 States by Total Production"
    )

    save_plot("11_production_by_state.png")

    # 12. State-wise crop comparison
    common_states = df["state"].value_counts().head(8).index

    selected_data = df[
        df["crop"].isin(common_crops)
        & df["state"].isin(common_states)
    ]

    pivot = selected_data.pivot_table(
        index="state",
        columns="crop",
        values="yield",
        aggfunc="median"
    )

    plt.figure(figsize=(12, 7))

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu"
    )

    plt.title("Median Yield Across States and Crops")

    save_plot("12_state_crop_heatmap.png")

    # 13. Correlation heatmap
    columns = [
        "yield",
        "area",
        "production",
        "year",
        "avg_temp_c",
        "total_rainfall_mm",
        "avg_humidity_percent"
    ]

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        df[columns].corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1
    )

    plt.title("Correlation Heatmap")

    save_plot("13_correlation_heatmap.png")

    print("\nEDA completed! Charts saved in outputs folder.")


# ============================================================
# 6. PREPARE MACHINE LEARNING DATA
# ============================================================

def prepare_ml_data(df):

    # Production is removed to avoid target leakage.
    X = df[FEATURES].copy()
    y = df["yield"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# 7. PREPROCESSING
# ============================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])

    return preprocessor


# ============================================================
# 8. TRAIN THREE MACHINE LEARNING MODELS
# ============================================================

def train_models(X_train, X_test, y_train, y_test):

    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
            min_samples_leaf=2
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2
        )
    }

    trained_models = {}
    results = []

    for name, algorithm in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        trained_models[name] = pipeline

        results.append({
            "Model": name,
            "R2 Score": r2_score(y_test, predictions),
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            )
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="R2 Score",
        ascending=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    return trained_models, results_df


# ============================================================
# 9. MODEL COMPARISON GRAPH
# ============================================================

def plot_model_comparison(results_df):

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="R2 Score"
    )

    plt.title("Comparison of Machine Learning Models")
    plt.xticks(rotation=20)

    save_plot("14_model_comparison.png")

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="MAE"
    )

    plt.title("Model Comparison - MAE")

    save_plot("15_model_mae.png")


# ============================================================
# 10. ACTUAL VS PREDICTED
# ============================================================

def actual_vs_predicted(best_model, X_test, y_test):

    predictions = best_model.predict(X_test)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.5
    )

    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--"
    )

    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title("Actual vs Predicted Crop Yield")

    save_plot("16_actual_vs_predicted.png")


# ============================================================
# 11. SAVE MODEL AND RESULTS
# ============================================================

def save_outputs(best_model, best_name, results_df):

    model_path = os.path.join(
        OUTPUT_DIR,
        "best_crop_yield_model.joblib"
    )

    joblib.dump(best_model, model_path)

    results_df.to_csv(
        os.path.join(OUTPUT_DIR, "model_comparison.csv"),
        index=False
    )

    metadata = {
        "best_model": best_name,
        "features": FEATURES,
        "target": "yield"
    }

    with open(
        os.path.join(OUTPUT_DIR, "model_metadata.json"),
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nBest model:", best_name)
    print("Model and results saved successfully!")


# ============================================================
# 12. GRADIO PREDICTION FUNCTION
# ============================================================

def predict_yield(
    crop,
    year,
    season,
    state,
    area,
    fertilizer,
    pesticide,
    avg_temp_c,
    total_rainfall_mm,
    avg_humidity_percent,
    N,
    P,
    K,
    pH
):

    new_data = pd.DataFrame([{
        "crop": crop,
        "year": year,
        "season": season,
        "state": state,
        "area": area,
        "fertilizer": fertilizer,
        "pesticide": pesticide,
        "avg_temp_c": avg_temp_c,
        "total_rainfall_mm": total_rainfall_mm,
        "avg_humidity_percent": avg_humidity_percent,
        "N": N,
        "P": P,
        "K": K,
        "pH": pH
    }], columns=FEATURES)

    prediction = best_model.predict(new_data)[0]

    return f"Predicted Crop Yield: {prediction:,.3f}"


# ============================================================
# 13. CREATE GRADIO INTERFACE
# ============================================================

def create_gradio_interface(df):

    crop_options = sorted(
        df["crop"].dropna().astype(str).unique().tolist()
    )

    season_options = sorted(
        df["season"].dropna().astype(str).unique().tolist()
    )

    state_options = sorted(
        df["state"].dropna().astype(str).unique().tolist()
    )

    def median_value(column):
        return float(
            pd.to_numeric(df[column], errors="coerce").median()
        )

    with gr.Blocks(title="Crop Yield Prediction") as demo:

        gr.Markdown(
            "# 🌾 Indian Crop Yield Prediction System"
        )

        gr.Markdown(
            "Enter agricultural, soil and weather details "
            "to predict crop yield using Machine Learning."
        )

        gr.Markdown("### Crop Information")

        with gr.Row():

            crop = gr.Dropdown(
                choices=crop_options,
                value=crop_options[0],
                label="Select Crop"
            )

            season = gr.Dropdown(
                choices=season_options,
                value=season_options[0],
                label="Select Season"
            )

            state = gr.Dropdown(
                choices=state_options,
                value=state_options[0],
                label="Select State"
            )

        gr.Markdown("### Agricultural Information")

        with gr.Row():

            year = gr.Number(
                value=int(df["year"].median()),
                label="Year",
                precision=0
            )

            area = gr.Number(
                value=median_value("area"),
                label="Cultivated Area"
            )

            fertilizer = gr.Number(
                value=median_value("fertilizer"),
                label="Fertilizer"
            )

            pesticide = gr.Number(
                value=median_value("pesticide"),
                label="Pesticide"
            )

        gr.Markdown("### Weather Information")

        with gr.Row():

            avg_temp_c = gr.Number(
                value=median_value("avg_temp_c"),
                label="Average Temperature (°C)"
            )

            total_rainfall_mm = gr.Number(
                value=median_value("total_rainfall_mm"),
                label="Total Rainfall (mm)"
            )

            avg_humidity_percent = gr.Number(
                value=median_value("avg_humidity_percent"),
                label="Average Humidity (%)"
            )

        gr.Markdown("### Soil Information")

        with gr.Row():

            N = gr.Number(
                value=median_value("N"),
                label="Nitrogen (N)"
            )

            P = gr.Number(
                value=median_value("P"),
                label="Phosphorus (P)"
            )

            K = gr.Number(
                value=median_value("K"),
                label="Potassium (K)"
            )

            pH = gr.Number(
                value=median_value("pH"),
                label="Soil pH"
            )

        predict_button = gr.Button(
            "Predict Crop Yield",
            variant="primary"
        )

        output = gr.Textbox(
            label="Prediction Result"
        )

        predict_button.click(
            fn=predict_yield,
            inputs=[
                crop,
                year,
                season,
                state,
                area,
                fertilizer,
                pesticide,
                avg_temp_c,
                total_rainfall_mm,
                avg_humidity_percent,
                N,
                P,
                K,
                pH
            ],
            outputs=output
        )

        gr.Markdown(
            "Note: Predictions are estimates. Results for values "
            "outside the training data range may be unreliable."
        )

    demo.launch()


# ============================================================
# 14. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("INDIAN CROP YIELD PREDICTION")
    print("=" * 60)

    # Load datasets
    crop, weather, soil = load_datasets()

    # Merge datasets
    df = prepare_data(crop, weather, soil)

    # Basic analysis
    basic_analysis(df)

    # EDA
    perform_eda(df)

    # Prepare ML data
    X_train, X_test, y_train, y_test = prepare_ml_data(df)

    # Train models
    trained_models, results_df = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Select best model
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    # Model comparison graph
    plot_model_comparison(results_df)

    # Actual vs predicted graph
    actual_vs_predicted(
        best_model,
        X_test,
        y_test
    )

    # Save outputs
    save_outputs(
        best_model,
        best_model_name,
        results_df
    )

    # Launch Gradio interface
    print("\nLaunching Gradio interface...")

    create_gradio_interface(df)
