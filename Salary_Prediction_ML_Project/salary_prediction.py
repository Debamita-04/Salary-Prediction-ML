"""
Salary Prediction Project
Run: python salary_prediction.py
Dataset: salary_data.csv (synthetic demonstration data)
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path(__file__).resolve().parent / "salary_data.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    # 1. Load data
    data = pd.read_csv(DATA_PATH)
    print("First five rows:\n", data.head())
    print("\nDataset shape:", data.shape)
    print("\nMissing values:\n", data.isnull().sum())
    print("\nSummary:\n", data.describe(include="all"))

    # 2. Exploratory data analysis and correlation heatmap
    plt.figure(figsize=(7, 5))
    sns.heatmap(data[["years_experience", "salary"]].corr(),
                annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Feature Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=data, x="degree", y="salary")
    plt.title("Salary Distribution by Degree")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "salary_by_degree.png", dpi=150)
    plt.close()

    # 3. Split features and target
    X = data.drop(columns="salary")
    y = data["salary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    numeric_features = ["years_experience"]
    categorical_features = ["degree", "industry", "job_role"]

    # 4. Preprocessing: impute, scale, polynomial transform, encode categories
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("polynomial", PolynomialFeatures(degree=2, include_bias=False))
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # 5. Train and compare two models using the same preprocessing
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=14, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
    }

    results = []
    trained_models = {}
    for name, estimator in models.items():
        model = Pipeline(steps=[
            ("preprocessing", preprocessing),
            ("model", estimator)
        ])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)
        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        trained_models[name] = model
        print(f"\n{name}")
        print(f"MAE:  {mae:,.2f}")
        print(f"RMSE: {rmse:,.2f}")
        print(f"R²:   {r2:.3f}")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison:\n", results_df)

    # 6. Use the best model by test RMSE for a sample prediction
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    candidate = pd.DataFrame([{
        "degree": "Bachelor's",
        "years_experience": 2.0,
        "industry": "IT",
        "job_role": "Data Analyst"
    }])
    predicted_salary = best_model.predict(candidate)[0]
    print(f"\nBest model: {best_name}")
    print(f"Estimated annual salary for sample candidate: ₹{predicted_salary:,.0f}")

    print("\nCharts and model comparison saved in the 'outputs' folder.")
    print("Note: This is a learning demo using synthetic data, not a real salary benchmark.")

if __name__ == "__main__":
    main()
