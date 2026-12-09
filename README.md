# 💼 Salary Prediction using Simple Linear Regression

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Purpose-Educational-green)

Predicting an employee's **salary** from their **years of experience** using a simple linear regression model built with scikit-learn.

> ⚠️ **Educational use only.** The dataset is a small sample from public online teaching material. It is **not real employee or company data** and should not be used for real salary decisions or research.

---

## 📌 Problem Statement
Can we predict how much an employee earns based only on their years of experience?

This project walks through a basic machine learning workflow:
1. Load and explore the data
2. Visualise the relationship between experience and salary
3. Split the data into training and test sets
4. Train a linear regression model
5. Make predictions and check the errors (residuals)
6. Evaluate the model with R², RMSE and MAE

---

## 📊 Dataset
**File:** `dataset/dataset.csv`: 30 rows, 2 columns, no missing values.

| Column | Type | Description | Range |
|---|---|---|---|
| `experience` | float | Years of work experience (independent variable **X**) | 1.1 – 10.5 years |
| `Salary` | int | Annual salary (dependent variable **y**) | 37,731 – 122,391 |

The scatter plot shows a clear, roughly straight-line relationship: as experience increases, salary increases. That makes simple linear regression a good fit.

---

## 🧠 Model
Simple linear regression fits a straight line through the data:

```
y = b0 + b1 · x
```

| Symbol | Meaning |
|---|---|
| `x` | Years of experience |
| `y` | Predicted salary |
| `b0` | Intercept: predicted salary at 0 years of experience |
| `b1` | Slope: salary increase for each extra year |

**Training setup**
- Algorithm: `LinearRegression` from scikit-learn
- Train/test split: 70% / 30% (`random_state=0`), giving 21 training rows and 9 test rows

**Fitted model**
```
Salary = 26,777.33 + 9,360.28 × Experience
```
➡️ Each additional year of experience adds about **9,360** to the predicted salary.

---

## 📈 Results (Test Set)

| Metric | Value | Meaning |
|---|---|---|
| **R²** | 0.974 | The model explains about 97% of the variation in salary |
| **RMSE** | 4,835.24 | Typical size of a prediction error |
| **MAE** | 3,737.98 | Average absolute prediction error |

**Example prediction:** 5 years of experience → predicted salary ≈ **73,579**

---

## ⚠️ Limitations
- Very small dataset (30 rows), so results can change with a different train/test split.
- Only one input feature. Real salaries also depend on job role, education, location, industry and more.
- Predictions outside the 1–10.5 year range are extrapolations and less reliable.

---

## 📁 Project Structure
```
salary-prediction-linear-regression/
├── dataset/
│   └── dataset.csv          # sample data (educational, not real)
├── notebooks/
│   └── analysis.ipynb       # step-by-step lab notebook
├── src/
│   └── main.py              # full pipeline as a runnable script
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation
```bash
git clone https://github.com/Alemisa/salary-prediction-linear-regression.git
cd salary-prediction-linear-regression

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## ▶️ Usage
**Run the script** from the project root:
```bash
python src/main.py
```
This prints the slope, the intercept, the test predictions with residuals, and the evaluation metrics. It also saves the training and test plots to an `outputs/` folder.

**Or open the notebook** and run it from inside the `notebooks/` folder:
```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## 🛠️ Tech Stack
- Python
- pandas, NumPy
- scikit-learn
- Matplotlib
- Jupyter Notebook

---

## 📚 What I Learned
- How to explore and check a dataset before modelling
- How simple linear regression finds the best-fit line
- How to split data into training and test sets
- How to read the slope and intercept
- How to evaluate a regression model with R², RMSE and MAE

---

## 📝 Disclaimer
This project is for **learning and practice only**. The dataset comes from freely available online teaching material and does not represent real people or organisations.
