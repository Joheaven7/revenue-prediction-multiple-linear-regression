# Revenue Prediction — Multiple Linear Regression

Predicts a distribution company's **monthly revenue** from its operating expenses using a multiple linear regression model.

## Problem
A medium-sized distribution company has 500 months of historical data. Each month records five costs and the revenue generated. The goal is to:
- build a multiple linear regression model,
- interpret the coefficient of each variable,
- evaluate accuracy (R², MSE, RMSE, MAE, MAPE),
- predict revenue for new input values.

Model: `y = a0 + a1·x1 + a2·x2 + … + an·xn`

## Dataset
`dataset/dataset.csv` — 500 rows, no missing values.

| Column | Description |
|---|---|
| Transportation | Transportation cost |
| Stationery | Stationery cost |
| Packaging | Packaging cost |
| Advertising | Advertising cost |
| Employee_Salaries | Employee salaries |
| **Revenue** | Monthly revenue (target) |

## Project structure
```
Machine-Learning-Project/
├── dataset/
│   └── dataset.csv          # raw data
├── notebooks/
│   └── analysis.ipynb       # step-by-step lab notebook with explanations
├── src/
│   └── main.py              # same pipeline as a runnable script
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Run the full pipeline from the project root:
```bash
python src/main.py
```
This prints the coefficients and evaluation metrics, saves plots to `outputs/`, and predicts revenue for a sample input.

Or open the notebook (run it from inside `notebooks/` so the relative data path works):
```bash
jupyter notebook notebooks/analysis.ipynb
```

## Results (80/20 split, `random_state=0`)
| Metric | Value |
|---|---|
| R² | 0.961 |
| Adjusted R² | 0.959 |
| MAE | 1,722.37 |
| RMSE | 2,155.55 |
| MAPE | 1.68 % |

Coefficients (revenue change per 1-unit increase in each cost):

| Feature | Coefficient |
|---|---|
| Employee_Salaries | 14.96 |
| Advertising | 12.36 |
| Stationery | 12.01 |
| Packaging | 8.44 |
| Transportation | 5.04 |

All five costs have a positive relationship with revenue. Employee salaries and advertising have the largest effect per unit.

> Note: the sample prediction in the notebook uses input values far above the range in the training data (e.g. salaries of 120,000 versus roughly 2,500–7,500 in the data), so that predicted figure is an extrapolation and should not be trusted as a realistic forecast.
