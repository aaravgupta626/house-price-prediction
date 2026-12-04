# House Price Prediction

Predicting house prices (INR) from 545 listings with ordinary least squares and
multiple linear regression - EDA, feature encoding, an OLS fit, a scikit-learn
regression, recursive feature elimination (RFE) to the 7 most useful features, and
residual diagnostics.

## The question

You are selling your house and want a fair estimate of its price. Given a listing's
area, room counts and amenities (main-road access, guest room, basement, hot-water
heating, air conditioning, parking, preferred area, furnishing status), can a linear
model predict the price - and which features actually drive it?

## Method

**Ordinary least squares (OLS).** The model is `price = β₀ + β₁x₁ + … + βₚxₚ + ε`.
Least squares chooses the coefficients that minimise the sum of squared residuals,
Σ(yᵢ − ŷᵢ)². In matrix form, β̂ = (XᵀX)⁻¹Xᵀy - which only has a unique solution when
XᵀX is invertible, i.e. when no predictor is an exact linear combination of the
others. (That condition is exactly what broke in the original analysis; see
"What was fixed" below.)

**R² and adjusted R².** R² = 1 − SS_res/SS_tot is the share of price variance the
model explains. Adjusted R² penalises extra predictors so that adding a useless
feature cannot inflate the score:

adj-R² = 1 − (1 − R²)·(n − 1)/(n − p − 1)

where n is the number of observations the model was fit on and p the number of
predictors. It is computed here from the fitted model's own R² - never from a
hardcoded number.

**Multicollinearity.** When predictors are strongly correlated (or, worse, exactly
collinear), coefficient estimates become unstable and their standard errors blow
up. The diagnostic is the design matrix's rank and condition number, plus the
standard errors and p-values in the OLS summary. The furnishing-status dummies
were the problem here.

**Feature selection (RFE).** Recursive feature elimination fits a linear model,
drops the lowest-|coefficient| feature, and repeats until 7 features remain. RFE is
fit on the training split only, so the test set stays untouched by selection.

**Residual diagnostics.** A good linear fit has residuals roughly centred on zero,
roughly normally distributed, and with constant variance (homoscedasticity),
checked with residual histograms and residuals-vs-price scatter plots.

## Results (verified by re-running the corrected pipeline, 2026-12-04)

One 67/33 train/test split (`random_state=2`, 365 train / 180 test rows - the same
split the original analysis used). All models are fit on the training split only.

### OLS regression, all 13 features (statsmodels, train split)

| | |
|---|---|
| Train R² | **0.6977** |
| Train adjusted R² | **0.6865** (formula and statsmodels agree exactly) |
| F-statistic | 62.32 (p ≈ 7.7e-83) |
| n, p | 365, 13 |

Largest effects (INR): each bathroom ≈ +934,000; hot-water heating ≈ +1,027,000;
air conditioning ≈ +962,000; preferred area ≈ +737,000; each storey ≈ +454,000;
each parking space ≈ +273,000; each sq ft of area ≈ +227. An unfurnished house
sells for ≈ 444,000 less than a comparable furnished one (p = 0.004); the
semi-furnished discount (≈ −63,000) is not significant (p = 0.66). Bedrooms
(p = 0.39) and guestroom (p = 0.056) are not significant once the other features
are in the model.

### Multiple linear regression, all features (scikit-learn, fit on train only)

| | Train | Test |
|---|---|---|
| R² | 0.6977 | **0.6415** |
| Adjusted R² | 0.6865 | 0.6134 |
| MAE (INR) | 750,209 | 831,242 |
| RMSE (INR) | 1,026,510 | 1,120,024 |

### RFE top-7 features

Selected: `bathrooms`, `mainroad`, `guestroom`, `hotwaterheating`,
`airconditioning`, `prefarea`, `furnishingstatus_unfurnished`.
Intercept: **1,533,899** (sane - see "What was fixed").

| | Train | Test |
|---|---|---|
| R² | 0.5810 | **0.4712** |
| Adjusted R² | 0.5728 | 0.4497 |
| MAE (INR) | 905,212 | 989,002 |
| RMSE (INR) | 1,208,548 | 1,360,273 |

The 7-feature model trades accuracy for simplicity: it explains about half the
out-of-sample variance, versus about two-thirds for the full model.

### Residuals (RFE model, test set)

Mean ≈ 75,000, standard deviation ≈ 1,362,000, skew 0.93. Residuals are roughly
centred on zero but right-skewed, and their spread widens as price grows - mild
heteroscedasticity, typical for prices: the linear model under-fits expensive
houses. Prices are right-skewed overall (mean ≈ 4.77M, range 1.75M–13.3M INR).

## What was fixed (vs. the original 2020 analysis)

The original notebook ran end-to-end, but three things in it were wrong. All three
are fixed here, and the notebook documents each one where it occurs.

1. **Adjusted R² came from a hardcoded number.** The original cell set `r2 = 0.682`
   by hand and computed adjusted R² from that (printing 0.669 - while the markdown
   answer next to it claimed 0.676, matching neither the code output nor the OLS
   summary's 0.674). The corrected value uses the fitted model's actual R²:
   train R² 0.6977 with n = 365, p = 13 gives **adjusted R² = 0.6865**, which
   matches statsmodels' own `rsquared_adj` exactly.

2. **The RFE intercept of −1.11e+20 was a dummy-variable trap.** The original
   one-hot encoding kept all three furnishing dummies (`furnished`,
   `semi-furnished`, `unfurnished`), which sum to 1 on every row - exactly
   collinear with the intercept. The design matrix was rank-deficient
   (rank 14 of 15 columns with the constant; condition number 1.31e+19, and the
   OLS summary itself warned of a near-zero eigenvalue). With a singular matrix
   the least-squares solution is not unique: shifting all three dummy
   coefficients by +c and the intercept by −c leaves every prediction unchanged
   (verified: max prediction change ≈ 1e-9), so the solver is free to land
   anywhere - in the 2020 run it landed on intercept −1.11e+20 with the three
   dummy coefficients at +1.11e+20. Predictions still looked fine (the huge terms
   cancel), but the coefficients were meaningless, and the huge |coefficients|
   also corrupted RFE's ranking, which kept all three collinear dummies.
   **Fix:** `drop_first=True` - `furnished` is now the reference category, the
   matrix is full rank (condition number 3.5e+04), the RFE intercept is
   1,533,899, and the remaining dummies read as price differences relative to a
   furnished house. RFE now selects a sensible set (mainroad and guestroom in
   place of the redundant dummies).

3. **The all-features model was fit on the full data, then scored on the splits.**
   The original `LinearRegression().fit(x, y)` used all 545 rows, so its "test"
   R² of 0.654 was not an honest out-of-sample score - the test rows had already
   influenced the coefficients. **Fix:** everything is fit on the 365-row training
   split only. The honest numbers are train R² 0.6977 / test R² 0.6415. (The
   original's train R² 0.6955 / test R² 0.6537 were reproduced exactly on the
   bundled data as a sanity check that the dataset is identical - see
   `data/README.md` - then discarded in favour of the corrected fit.)

Two smaller cleanups: the EDA plots are consolidated into loops instead of seven
near-identical cells, and the hand-rolled normal-density scatter for the price
distribution is replaced with a histogram + KDE.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Full corrected pipeline (prints every result above)
python -m src.pipeline

# Or open the notebook
jupyter notebook house_price_prediction.ipynb
```

The notebook (`house_price_prediction.ipynb`) is the analysis; `src/pipeline.py`
is the same pipeline as an importable module, so the two cannot drift apart.
Python 3.12; verified 2026-12-04 with numpy 2.5.5, pandas 3.1.2,
scikit-learn 1.9.1, statsmodels 0.15.0, matplotlib 3.11.2, seaborn 0.13.2.

## Data

`data/Housing.csv` - 545 listings, 13 columns, no missing values. The original
S3 URL is dead (bucket deleted), so the file is bundled from a public mirror of
the identical dataset and verified row-for-row against the original notebook's
saved outputs. Full provenance in [`data/README.md`](data/README.md).

## What I'd do next

- **Regularization comparison.** Ridge and Lasso with cross-validated α: with
  correlated predictors (area/bedrooms/bathrooms/stories) a penalised fit should
  be more stable, and Lasso would do its own feature selection to compare
  against RFE's top 7.
- **Log(price) as the target.** Prices are right-skewed and residuals fan out at
  high prices; modelling log-price should stabilise the variance and make the
  coefficients interpretable as percentage effects.
- **Proper train/validation/test discipline.** The current numbers come from a
  single split; k-fold cross-validation would give a less split-dependent
  estimate, and a held-out test set should be touched exactly once, after model
  selection.
- **Non-linear models.** A gradient-boosted tree or random forest would capture
  interactions (e.g. area × preferred area) the linear model cannot; compare
  out-of-sample RMSE before claiming the linear model is enough.
- **More data.** 545 rows and 13 features is small; the test R² gap between the
  full model (0.64) and the RFE model (0.47) is partly just sampling noise.
  Location, age of the house and exact locality would likely matter more than
  any of the current features.
