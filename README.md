# Used Car Price Prediction

> End-to-end machine learning project predicting the resale value of used cars using XGBoost — achieving **88.9% accuracy** confirmed via 5-fold cross-validation.

---

## Quick Summary

| | |
|---|---|
| **Model** | XGBoost (tuned) |
| **CV Accuracy** | 88.89% ± 2% |
| **Dataset** | 7,253 rows, 14 features (Kaggle) |
| **Key techniques** | Regex extraction, brand engineering, label encoding, OHE, regularization tuning |

---

## How to Run

```bash
git clone https://github.com/ammartech-sol/used-car-price-prediction.git
cd used-car-price-prediction
pip install -r requirements.txt
```

Then open `notebooks/car2.ipynb` and run all cells from top to bottom.

---

## Project Structure

```
used-car-price-prediction/
├── data/                   # Raw dataset (CSV)
├── notebooks/              # car2.ipynb — full pipeline
├── models/                 # car_price_model.pkl — saved model
├── src/                    # Standalone scripts (optional)
├── requirements.txt        # All dependencies
└── README.md
```

---

## Dataset

- **Source:** [Kaggle — Used Cars Dataset](https://www.kaggle.com/)
- **Size:** 7,253 rows | 14 columns
- **Target variable:** `Price`
- **Features:** Brand, Location, Year, Kilometers driven, Fuel type, Transmission, Owner type, Mileage, Engine, Power, Seats

---

## 1. Data Cleaning

The raw data had significant issues that required careful handling before any modelling could begin.

**Missing values:**

| Column | Null Count | Action |
|---|---|---|
| New_Price | 6,247 (86%) | Dropped the entire column |
| Price | 1,234 | Dropped rows |
| Seats | 53 | Dropped rows |
| Engine / Power | 46 each | Dropped rows |
| Mileage | 2 | Dropped rows |

After cleaning: **5,872 rows remaining.**

**Numeric conversion using Regex:**

Columns like `Mileage`, `Engine`, and `Power` were stored as objects because their values contained units — for example `26.6 km/kg`, `998 CC`, `58.16 bhp`. Regex was used to strip the units and extract the numeric values:

```python
car['Engine']  = car['Engine'].str.extract(r'(\d+\.?\d*)').astype(float)
car['Mileage'] = car['Mileage'].str.extract(r'(\d+\.?\d*)').astype(float)
car['Power']   = car['Power'].str.extract(r'(\d+\.?\d*)').astype(float)
```

**The hidden null discovery:**

After the regex conversion, the `Power` column still had 103 nulls. The cause turned out to be rows containing the string `'null bhp'` — a value the regex couldn't extract a number from, so it left behind a proper null. Found by inspecting unique values:

```python
print(car['Power'].unique())  # revealed 'null bhp'
car.dropna(subset=['Power'], inplace=True)
```

---

## 2. Feature Engineering

**Owner Type — Label Mapping:**

`Owner_Type` has a natural order (First > Second > Third), so label mapping was used instead of one-hot encoding:

```python
owner_map = {'First': 1, 'Second': 2, 'Third': 3, 'Fourth & Above': 4}
car['Owner_Type'] = car['Owner_Type'].map(owner_map)
```

**Brand extraction from Name:**

The `Name` column had **1,811 unique values** — far too many for encoding. Rather than dropping it entirely (which would lose meaningful price signal — a Mercedes is priced very differently than a Maruti), the brand name was extracted from the first word:

```python
car['Brand'] = car['Name'].str.split().str[0]
car = car.drop('Name', axis=1)
```

This reduced unique values from **1,811 → 30**, which could then be cleanly one-hot encoded.

**One-Hot Encoding:**

`Location`, `Fuel_Type`, and `Transmission` have no natural order — just different categories — so OHE was applied:

```python
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

features_cat = ['Location', 'Fuel_Type', 'Transmission']
changed = ColumnTransformer(
    [('encoder', OneHotEncoder(), features_cat)],
    remainder='passthrough'
)
transformed_x = changed.fit_transform(x)
```

---

## 3. Model Selection

Following the scikit-learn model selection map, simpler linear models were tried first:

| Model | Train Score | Test Score | Gap |
|---|---|---|---|
| Lasso / Elastic Net | 0.69 | 0.63 | 0.06 — too low |
| Ridge | 0.78 | 0.72 | 0.06 — too low |
| Random Forest | 0.98 | 0.87 | 0.11 — overfitting |

Random Forest gave the best accuracy but was clearly memorizing training data. XGBoost was chosen next for its built-in regularization.

---

## 4. XGBoost Tuning

Tuning was done iteratively, tightening restrictions step by step:

| Iteration | Parameters changed | Train | Test | Gap |
|---|---|---|---|---|
| 1 — Baseline | `n_estimators=300, lr=0.05` | 0.99 | 0.88 | 0.11 |
| 2 — Add constraints | `max_depth=4, reg_lambda=10, early_stopping=10` | 0.97 | 0.88 | 0.09 |
| 3 — Final tune | `max_depth=3, reg_lambda=20` | 0.94 | 0.88 | **0.06 ✅** |

The test score held at 0.88 throughout — the restrictions reduced overfitting without hurting accuracy.

**Final model parameters:**

```python
from xgboost import XGBRegressor

xgb = XGBRegressor(
    n_estimators=300,
    learning_rate=0.08,
    max_depth=3,
    reg_lambda=20,
    random_state=42
)
```

---

## 5. Validation

To verify the 88% score wasn't a result of a lucky train/test split, 5-fold cross-validation was run across different shuffles of the data:

```python
from sklearn.model_selection import cross_val_score
import numpy as np

scores = cross_val_score(xgb_cv, transformed_x, y, cv=5)
print("All scores:       ", scores)
print("Average CV score: ", np.mean(scores))
print("Standard deviation:", np.std(scores))
```

| | Score |
|---|---|
| Fold scores | [0.922, 0.902, 0.880, 0.876, 0.863] |
| **Average** | **88.89%** |
| Std deviation | 2.07% |

A 2% fluctuation across 5 different data shuffles confirms the model is stable and not overfitted to one split.

---

## 6. Model Saving

The final model was saved using `joblib` rather than `pickle`, because joblib handles large NumPy arrays more efficiently — producing a smaller file with faster load times:

```python
import joblib
joblib.dump(xgb, 'models/car_price_model.pkl')
```

To load and use the model later:

```python
model = joblib.load('models/car_price_model.pkl')
predictions = model.predict(new_data)
```

---

## Results

| Metric | Score |
|---|---|
| Training accuracy | 94.6% |
| Test accuracy | 88% |
| CV average (5-fold) | **88.89%** |
| CV std deviation | ±2.07% |

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-tuned-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-yellowgreen)
![Pandas](https://img.shields.io/badge/Pandas-data--cleaning-lightblue)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-orange)
