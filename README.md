# Medical Insurance Cost Prediction using Multiple Linear Regression

AI-ML Assignment 1

## Objective

Build a Multiple Linear Regression model that predicts an individual's medical insurance `charges` based on personal and health-related attributes (`age`, `sex`, `bmi`, `children`, `smoker`, `region`), and evaluate how well the model performs.

## Dataset Link

[Medical Cost Personal Insurance Dataset — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

> The dataset is not included in this repository. Download it from the Kaggle link above and place `insurance.csv` in the project root before running the notebook.

## Libraries Used

- `pandas` — data loading and preprocessing
- `numpy` — numerical operations
- `matplotlib` — plotting (Actual vs Predicted chart)
- `scikit-learn` — train/test split, Linear Regression model, evaluation metrics

## Methodology

1. **Data Understanding** — Loaded the dataset with Pandas, inspected the first 5 records, and identified feature types:
   - Numerical: `age`, `bmi`, `children`
   - Categorical: `sex`, `smoker`, `region`
   - Target: `charges`
2. **Data Preprocessing**
   - Verified there were no missing values.
   - Encoded `sex` and `smoker` as binary (0/1) and one-hot encoded `region`.
   - Split the data into 80% training and 20% testing sets (`random_state=42`).
3. **Model Development** — Trained a `LinearRegression` model from scikit-learn on the training set using all six features, then predicted charges on the held-out test set.
4. **Model Evaluation** — Scored predictions with MAE, MSE, RMSE, and R², and plotted Actual vs Predicted charges.

## Results

| Metric | Value |
|---|---|
| MAE  | 4,181.19 |
| MSE  | 33,596,915.85 |
| RMSE | 5,796.28 |
| R² Score | 0.7836 |

**Actual vs Predicted Charges**

![Actual vs Predicted](actual_vs_predicted.png)

**Observations**

1. The model explains close to 78% of the variance in charges (R² ≈ 0.78), a reasonably strong fit for only 6 features.
2. `smoker` status has by far the largest coefficient (~23,650), making it the single biggest driver of predicted charges.
3. The model fits low/mid-range charges well but under-predicts high-charge outliers (mostly smokers with high BMI), since it can't capture the non-linear jump caused by that interaction.

## Conclusion

This project built a Multiple Linear Regression model to predict medical insurance charges using age, sex, BMI, number of children, smoking status, and region. After encoding categorical variables and splitting the data 80/20, the model achieved an R² score of about 0.78, an MAE of roughly 4,181, and an RMSE of roughly 5,796 on the test set, showing it captures the broad cost pattern reasonably well.

The strongest driver of charges was smoking status, followed by BMI, age, and number of children, while sex and region had comparatively minor effects. This aligns with real-world expectations, since smoking and obesity are well-known health-cost multipliers.

**Limitation:** Linear Regression assumes a strictly additive, linear relationship between features and charges. In reality, charges rise sharply due to interaction effects (e.g., a smoker with high BMI costs far more than the sum of the individual effects), which a plain linear model cannot capture, causing it to under-predict extreme high-cost cases. Non-linear models (polynomial regression, random forests, gradient boosting) would likely capture these interactions better.
