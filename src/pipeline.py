"""House price prediction - corrected regression pipeline.

Predicts house prices (INR) from 545 listings using ordinary least squares
and multiple linear regression, with recursive feature elimination (RFE) and
residual diagnostics.

Corrections applied relative to the original 2020 analysis
(see README.md, "What was fixed"):
  1. Adjusted R-squared is computed from the model's *actual* R-squared with
     the standard formula, never from a hardcoded number.
  2. The furnishing-status one-hot encoding used to keep all three dummy
     columns, which sum to 1 for every row and are therefore perfectly
     collinear with the intercept (the dummy-variable trap). That made the
     design matrix rank-deficient and produced a meaningless RFE intercept
     of about -1.11e+20. One dummy is now dropped (``drop_first=True``).
  3. Models are fit on the training split only and evaluated on the held-out
     test split (the original fit the all-features model on the full data
     and then scored it on the splits).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Housing.csv"

BINARY_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
YES_NO = {"yes": 1, "no": 0}

TEST_SIZE = 0.33
RANDOM_STATE = 2  # same split as the original analysis, for comparability


def load_data(path=DATA_PATH):
    """Load the 545-row housing dataset (13 columns, no missing values)."""
    df = pd.read_csv(path)
    return df


def encode_features(df):
    """Encode categoricals numerically.

    Binary yes/no columns map to 1/0. ``furnishingstatus`` is one-hot
    encoded with ``drop_first=True``: keeping all three dummies would make
    them sum to 1 on every row, i.e. perfectly collinear with the intercept.
    The dropped level ("furnished") becomes the reference category, so the
    remaining coefficients are price differences *relative to a furnished
    house*.
    """
    df = df.copy()
    for col in BINARY_COLUMNS:
        df[col] = df[col].map(YES_NO)
    dummies = pd.get_dummies(df["furnishingstatus"], prefix="furnishingstatus",
                             drop_first=True, dtype=int)
    df = pd.concat([df.drop(columns=["furnishingstatus"]), dummies], axis=1)
    return df


def split_features_target(df):
    """Return (X, y): all columns except ``price`` as features."""
    X = df.drop(columns=["price"])
    y = df["price"]
    return X, y


def adjusted_r2(r2, n, p):
    """Adjusted R-squared from the actual R-squared.

    adj-R² = 1 - (1 - R²)(n - 1) / (n - p - 1), where n is the number of
    observations the model was fit on and p is the number of predictors
    (excluding the intercept).
    """
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)


def evaluate(model, X_train, y_train, X_test, y_test):
    """R², adjusted R², MAE and RMSE on train and test splits."""
    out = {}
    for split, X, y in (("train", X_train, y_train), ("test", X_test, y_test)):
        pred = model.predict(X)
        r2 = r2_score(y, pred)
        out[split] = {
            "r2": r2,
            "adj_r2": adjusted_r2(r2, n=len(y), p=X.shape[1]),
            "mae": mean_absolute_error(y, pred),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mse": mean_squared_error(y, pred),
        }
    return out


def fit_ols(X_train, y_train):
    """OLS via statsmodels (fit on the training split only)."""
    X_const = sm.add_constant(X_train)
    return sm.OLS(y_train, X_const).fit()


def fit_sklearn(X_train, y_train):
    """Multiple linear regression via scikit-learn (train split only)."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def run_rfe(X_train, y_train, n_features=7):
    """RFE with a linear estimator, fit on the training split only."""
    rfe = RFE(LinearRegression(), n_features_to_select=n_features)
    rfe.fit(X_train, y_train)
    return X_train.columns[rfe.support_]


def main():
    df_raw = load_data()
    print(f"Loaded {len(df_raw)} rows x {df_raw.shape[1]} columns, "
          f"missing values: {int(df_raw.isnull().sum().sum())}")
    df = encode_features(df_raw)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"Features ({X.shape[1]}): {list(X.columns)}")
    print(f"Train: {len(X_train)} rows, test: {len(X_test)} rows")

    # --- OLS (statsmodels), fit on train only ---
    ols = fit_ols(X_train, y_train)
    print("\n=== OLS (train split only) ===")
    print(ols.summary())
    print(f"OLS train R² (statsmodels): {ols.rsquared:.4f}")
    print(f"OLS train adj-R² (statsmodels): {ols.rsquared_adj:.4f}")
    print(f"OLS train adj-R² (formula, from actual R²): "
          f"{adjusted_r2(ols.rsquared, len(y_train), X_train.shape[1]):.4f}")

    # --- Multiple linear regression, all features (train only) ---
    model = fit_sklearn(X_train, y_train)
    print("\n=== Multiple linear regression, all features (fit on train) ===")
    print(f"Intercept: {model.intercept_:,.0f}")
    for name, coef in zip(X.columns, model.coef_):
        print(f"  {name}: {coef:,.0f}")
    for split, m in evaluate(model, X_train, y_train, X_test, y_test).items():
        print(f"{split}: R²={m['r2']:.4f}  adj-R²={m['adj_r2']:.4f}  "
              f"MAE={m['mae']:,.0f}  RMSE={m['rmse']:,.0f}")

    # --- RFE top-7, fit on train only ---
    selected = run_rfe(X_train, y_train, n_features=7)
    print(f"\n=== RFE top-7 features ===\n{list(selected)}")
    rfe_model = fit_sklearn(X_train[selected], y_train)
    print(f"RFE intercept: {rfe_model.intercept_:,.0f}")
    for name, coef in zip(selected, rfe_model.coef_):
        print(f"  {name}: {coef:,.0f}")
    for split, m in evaluate(rfe_model, X_train[selected], y_train,
                             X_test[selected], y_test).items():
        print(f"{split}: R²={m['r2']:.4f}  adj-R²={m['adj_r2']:.4f}  "
              f"MAE={m['mae']:,.0f}  RMSE={m['rmse']:,.0f}")

    # --- Residual diagnostics (RFE model, test split) ---
    resid = y_test - rfe_model.predict(X_test[selected])
    print(f"\nResiduals (RFE model, test): mean={resid.mean():,.0f}, "
          f"std={resid.std():,.0f}, skew={resid.skew():.3f}")
    return {
        "ols": ols,
        "model": model,
        "rfe_model": rfe_model,
        "selected": list(selected),
    }


if __name__ == "__main__":
    main()
