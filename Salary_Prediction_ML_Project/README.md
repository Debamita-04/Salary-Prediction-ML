# Salary Prediction Using Machine Learning

## Project overview
This beginner-friendly regression project estimates an illustrative annual salary from:
- Degree qualification
- Years of professional experience
- Industry sector
- Job role

It demonstrates data exploration, a correlation heatmap, missing-value handling, feature scaling,
degree-2 polynomial transformation, categorical encoding, model training, and evaluation.

## Important note about the data
`salary_data.csv` is a **synthetic dataset generated for practice**. It is not collected from real
employees or employers and must not be used to set actual compensation, negotiate a salary, or make
recruitment decisions. Real salary prediction requires a representative, lawful, current dataset,
careful bias checks, and validation.

## Files
- `salary_data.csv` — sample dataset (1,200 rows)
- `salary_prediction.py` — complete training and prediction code
- `requirements.txt` — required Python packages
- `outputs/` — created automatically when the script runs

## Run in VS Code
1. Install Python 3.10 or later.
2. Extract the project ZIP.
3. Open the extracted folder in VS Code.
4. Open the terminal in that folder.
5. Create and activate a virtual environment (optional but recommended):

   Windows:
   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

6. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
7. Run:
   ```bash
   python salary_prediction.py
   ```

The script prints model metrics and a sample prediction. It saves charts and the model comparison
CSV inside the `outputs` folder.

## Run in Google Colab
1. Upload `salary_data.csv` and `salary_prediction.py` to Colab, or upload/extract the ZIP.
2. Install packages with `!pip install -r requirements.txt`.
3. Run `!python salary_prediction.py` from the folder containing both files.

## Model workflow
1. Load and inspect the data.
2. Explore numeric correlation and salary distribution by degree.
3. Split into training and testing sets (80/20).
4. Impute missing values.
5. Standardize years of experience.
6. Generate degree-2 polynomial numeric features.
7. One-hot encode degree, industry, and job role.
8. Train Ridge Regression and Random Forest Regressor.
9. Compare MAE, RMSE, and R² on the held-out test set.
10. Predict a sample candidate's illustrative annual salary.

## Metrics
- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** gives larger errors more weight; lower is better.
- **R²:** proportion of target variance explained by the model; closer to 1 is generally better.

## GitHub upload
Create a new repository on GitHub, for example `salary-prediction-ml`.
In the project folder terminal run:
```bash
git init
git add .
git commit -m "Add salary prediction machine learning project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/salary-prediction-ml.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username and use your actual repository URL.
