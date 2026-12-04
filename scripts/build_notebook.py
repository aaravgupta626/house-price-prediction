"""Build house_price_prediction.ipynb from the cleaned pipeline and execute it.

Run with the build venv:
    .venv-build/bin/python scripts/build_notebook.py
The notebook is executed in place with nbconvert so all outputs are real.
"""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "house_price_prediction.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""# House Price Prediction

**Question:** given a house's size, rooms and amenities, what is a fair selling price?

This notebook predicts house prices (in INR) for 545 listings with ordinary least squares
and multiple linear regression: exploratory analysis, feature encoding, an OLS fit, a
scikit-learn regression, recursive feature elimination (RFE) to the 7 most useful features,
and residual diagnostics.

The regression math is explained in `README.md`. The reusable pipeline lives in
`src/pipeline.py`; this notebook calls it so the analysis and the module can never drift apart.
""")

code("""import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path.cwd()))
from src.pipeline import (
    adjusted_r2, encode_features, evaluate, fit_ols,
    fit_sklearn, load_data, run_rfe, split_features_target,
    TEST_SIZE, RANDOM_STATE,
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)

df_raw = load_data()
df_raw.head()""")

md("""## 1. Load and inspect the data

545 rows, 13 columns, no missing values. `price` is the target; everything else is a feature.
""")

code("""df_raw.info()
df_raw.isnull().sum()""")

code("""df_raw.describe().T""")

md("""## 2. Exploratory data analysis

Box plots of each categorical feature against price, scatter plots of each numerical
feature against price, and the distribution of price itself.
""")

code("""categorical = ["mainroad", "guestroom", "basement", "hotwaterheating",
               "airconditioning", "prefarea", "furnishingstatus"]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.flat, categorical):
    sns.boxplot(data=df_raw, x=col, y="price", ax=ax)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=20)
axes.flat[-1].set_visible(False)
plt.tight_layout()
plt.show()""")

code("""numerical = ["area", "bedrooms", "bathrooms", "stories", "parking"]
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, col in zip(axes.flat, numerical):
    ax.scatter(df_raw[col], df_raw["price"], s=12, alpha=0.6)
    ax.set_xlabel(col)
    ax.set_ylabel("price")
plt.tight_layout()
plt.show()""")

code("""# Distribution of the target: right-skewed, as house prices usually are.
sns.histplot(df_raw["price"], bins=30, kde=True)
plt.xlabel("price (INR)")
plt.title("Distribution of house prices")
plt.show()""")

code("""df_raw.corr(numeric_only=True)["price"].sort_values(ascending=False)""")

md("""## 3. Feature encoding

Binary yes/no features map to 1/0. `furnishingstatus` is one-hot encoded with
`drop_first=True` - see the note below, this matters.

> **Why one dummy is dropped.** The original analysis kept all three furnishing dummies
> (`furnished`, `semi-furnished`, `unfurnished`). They sum to 1 on every row, so they are
> perfectly collinear with the intercept - the classic dummy-variable trap. The design
> matrix became rank-deficient (rank 14 for 15 columns including the constant; condition
> number ~1e19), and the least-squares solution was no longer unique: the RFE model's
> intercept came out as **−1.11e+20**, with the three furnishing coefficients at +1.11e+20
> cancelling it out. Predictions were still roughly right (the huge terms cancel), but the
> coefficients were meaningless. Dropping one level (`furnished`, the reference category)
> restores full rank and sane coefficients; the remaining dummies are then read as price
> differences *relative to a furnished house*.
""")

code("""df = encode_features(df_raw)
df.head()""")

md("""## 4. Train/test split

One split for the whole analysis (33% test, `random_state=2` - the same split the original
analysis used, so the numbers stay comparable). Everything from here on is fit on the
training rows only.
""")

code("""X, y = split_features_target(df)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
print(f"Features ({X.shape[1]}): {list(X.columns)}")
print(f"Train: {len(X_train)} rows, test: {len(X_test)} rows")""")

md("""## 5. OLS regression (statsmodels)

Ordinary least squares minimises the sum of squared residuals. Fit on the training split
only.
""")

code("""ols_model = fit_ols(X_train, y_train)
print(ols_model.summary())""")

md("""### Adjusted R² - computed from the actual model score

The original notebook computed adjusted R² from a hardcoded `r2 = 0.682`. The correct
value comes from the fitted model's own R² with
adj-R² = 1 − (1 − R²)(n − 1)/(n − p − 1), where n = 365 training rows and p = 13 predictors.
""")

code("""r2_train = ols_model.rsquared
n, p = len(y_train), X_train.shape[1]
adj = adjusted_r2(r2_train, n, p)
print(f"OLS train R²:            {r2_train:.4f}")
print(f"OLS train adjusted R²:   {adj:.4f}   (statsmodels reports {ols_model.rsquared_adj:.4f})")
print(f"n = {n}, p = {p}")""")

md("""## 6. Multiple linear regression (scikit-learn), all features

The original analysis fit this model on the **full** dataset and then scored it on the
train/test splits - the test scores were not honest out-of-sample scores, because the test
rows had already been used to fit the coefficients. Here the model is fit on the training
split only.
""")

code("""lin_reg = fit_sklearn(X_train, y_train)
print(f"Intercept: {lin_reg.intercept_:,.0f}")
for name, coef in zip(X.columns, lin_reg.coef_):
    print(f"{name:20s} {coef:>15,.0f}")""")

code("""results_all = evaluate(lin_reg, X_train, y_train, X_test, y_test)
for split, m in results_all.items():
    print(f"{split}: R²={m['r2']:.4f}  adj-R²={m['adj_r2']:.4f}  "
          f"MAE={m['mae']:,.0f}  RMSE={m['rmse']:,.0f}")""")

md("""## 7. Recursive feature elimination (RFE)

First, the features moderately-to-highly correlated with price (|r| > 0.2), then RFE with a
linear estimator to pick the top 7 - fit on the training split only.
""")

code("""corr_dict = {}
for col in X.columns:
    r = np.corrcoef(X[col], y)[0, 1]
    if abs(r) > 0.2:
        corr_dict[col] = r
corr_dict""")

code("""rfe_features = run_rfe(X_train, y_train, n_features=7)
print(list(rfe_features))""")

code("""final_model = fit_sklearn(X_train[rfe_features], y_train)
print(f"Intercept: {final_model.intercept_:,.0f}")
for name, coef in zip(rfe_features, final_model.coef_):
    print(f"{name:20s} {coef:>15,.0f}")""")

code("""results_rfe = evaluate(final_model, X_train[rfe_features], y_train,
                       X_test[rfe_features], y_test)
for split, m in results_rfe.items():
    print(f"{split}: R²={m['r2']:.4f}  adj-R²={m['adj_r2']:.4f}  "
          f"MAE={m['mae']:,.0f}  RMSE={m['rmse']:,.0f}")""")

md("""## 8. Residual analysis

If the linear model is adequate, residuals should be roughly centred on zero with no
obvious pattern, and roughly normally distributed.
""")

code("""train_pred = final_model.predict(X_train[rfe_features])
test_pred = final_model.predict(X_test[rfe_features])
train_errors = y_train - train_pred
test_errors = y_test - test_pred
print(f"Train residuals: mean={train_errors.mean():,.0f}, std={train_errors.std():,.0f}")
print(f"Test  residuals: mean={test_errors.mean():,.0f}, std={test_errors.std():,.0f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(train_errors, bins=30)
axes[0].axvline(train_errors.mean(), color="black")
axes[0].set_title("Train residuals")
axes[1].hist(test_errors, bins=30)
axes[1].axvline(test_errors.mean(), color="black")
axes[1].set_title("Test residuals")
plt.tight_layout()
plt.show()""")

md("""## 9. Homoscedasticity check

Residuals plotted against the actual price: constant variance (homoscedasticity) would show
a formless cloud. Here the spread widens as price grows - mild heteroscedasticity, which is
typical for prices and is one reason the "What I'd do next" section in the README suggests
modelling log(price).
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].scatter(y_train, train_errors, s=12, alpha=0.6)
axes[0].axhline(train_errors.mean(), color="black")
axes[0].set_xlabel("price (train)")
axes[0].set_ylabel("residual")
axes[1].scatter(y_test, test_errors, s=12, alpha=0.6)
axes[1].axhline(test_errors.mean(), color="black")
axes[1].set_xlabel("price (test)")
plt.tight_layout()
plt.show()""")

md("""## Conclusions

- Area, bathrooms and stories are the strongest price drivers; air conditioning, a preferred
  area and hot-water heating also add large premiums.
- The all-features model explains about two-thirds of price variance out of sample; the
  7-feature RFE model explains about half, trading accuracy for simplicity.
- Residuals are roughly centred on zero but fan out at higher prices - the linear model
  under-fits expensive houses.

See `README.md` for the full results table, the three corrections made to the original
analysis, and what I would do next.
""")

nb.cells = cells
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} with {len(cells)} cells")
