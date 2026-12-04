# Data

`Housing.csv` — 545 house listings, 13 columns, no missing values.

| Column | Meaning |
|---|---|
| `price` | Sale price (INR) — the target |
| `area` | Area in square feet |
| `bedrooms`, `bathrooms`, `stories` | Room / floor counts |
| `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea` | Yes/no features |
| `parking` | Number of parking spaces |
| `furnishingstatus` | `furnished` / `semi-furnished` / `unfurnished` |

## Provenance

The dataset is the widely mirrored "Housing" price dataset (Kaggle: *Housing Price
Prediction*, 545 rows). The original analysis loaded it from a course-provider S3
URL; that bucket no longer exists (verified 2026-12-04: S3 returns `NoSuchBucket`),
so the file bundled here was obtained from a public GitHub mirror of the identical
dataset:

`https://raw.githubusercontent.com/hizocar/usm-course-intensivo/main/docs/datasets/Housing.csv`

Identity was verified against the original notebook's saved outputs before use: 545 rows,
13 columns, zero missing values, and the first five rows match exactly
(e.g. row 0: price 13,300,000, area 7,420, 4 bedrooms, 2 bathrooms, 3 stories).
Re-running the original (uncorrected) pipeline on this file reproduces the original saved
metrics exactly (train R² 0.6955, test R² 0.6537), confirming it is the same data.
