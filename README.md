# Customer Churn Prediction

Predicting which telecom customers are likely to cancel their subscription (churn), using a logistic regression model on the IBM Telco Customer Churn dataset.

This is a portfolio project built end-to-end to demonstrate a complete supervised machine learning workflow: from raw data to a trained, evaluated, and interpreted model.

---

## Problem

Customer churn — when a customer leaves — is one of the most expensive problems for subscription businesses. Acquiring a new customer costs far more than retaining an existing one. The goal of this project is to **predict which customers are at risk of leaving**, so the business can target them with retention efforts before they go.

This is a **binary classification** problem: for each customer, predict `Churn = Yes` (will leave) or `Churn = No` (will stay).

---

## Dataset

- **Source:** [Telco Customer Churn (IBM sample)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) on Kaggle
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes / No)
- **Features:** demographics (gender, senior citizen, partner, dependents), account information (tenure, contract type, payment method, monthly and total charges), and subscribed services (phone, internet, streaming, tech support, etc.)

The classes are **imbalanced**: only ~27% of customers churned. This imbalance is central to how the model is evaluated (see below).

---

## Workflow

The project follows the standard supervised ML pipeline, one step at a time.

### 1. Load & inspect
Loaded the CSV with pandas, checked shape, column types, and missing values.

### 2. Data cleaning
The `TotalCharges` column looked numeric but was stored as text. The cause: 11 customers had a **blank** value instead of a number. Investigation showed these were all customers with `tenure = 0` — brand-new customers who had never been billed yet. This is a real-world data quirk, not a random error.

**Decision:** these 11 rows (0.15% of the data) were dropped, leaving **7,032 clean rows**. Removing such a tiny fraction has no meaningful impact, and keeps the pipeline simple.

### 3. Exploratory Data Analysis (EDA)
Three key drivers of churn were explored visually:

- **Contract type** — month-to-month customers churn far more than those on one- or two-year contracts. (Note: part of this is mechanical — long-contract customers are *contractually unable* to leave early — but it remains a strong predictive signal.)
- **Tenure** — churners are heavily concentrated in their **first few months**. Long-tenure customers almost never leave. Density plots (normalized per group, to compare fairly despite the class imbalance) made this very clear.
- **Monthly charges** — higher-paying customers churn more, likely fiber-optic subscribers with many services. This signal is weaker than tenure or contract.

### 4. Encoding
- Dropped `customerID` (a unique identifier with no predictive value).
- Mapped the target `Churn` to 1 (Yes) / 0 (No).
- Applied **one-hot encoding** to all categorical text columns, so the model receives only numbers. Used `drop_first=True` to avoid redundant columns (collinearity). This expanded the data to 31 columns.

### 5. Train/test split
Split into 80% training / 20% test (`train_test_split`), with:
- `stratify=y` to preserve the ~27% churn rate in both sets (important given the imbalance).
- `random_state=42` for reproducibility.

Result: 5,625 training rows, 1,407 test rows. The test set is never seen during training — it is the honest "final exam."

### 6. Feature scaling
Applied `StandardScaler` (mean 0, standard deviation 1) so features on very different scales (e.g. `tenure` 0–72 vs `TotalCharges` up to ~8,600) become comparable.

**Important:** the scaler was fit on the **training set only**, then applied to both train and test. Fitting on the test set would leak information and produce dishonestly optimistic results (*data leakage*).

### 7. Model
Trained a **Logistic Regression** (`max_iter=1000`). Chosen deliberately over more complex models because it is simple, fast, and — crucially — **interpretable**: its coefficients tell us *which* features drive churn.

### 8. Evaluation
The model reaches **80% accuracy** — but accuracy is misleading here. A lazy model that always predicts "Stayed" would already score ~73% (the majority class), while being useless for the business.

The confusion matrix and per-class metrics tell the real story:

| Metric (Churned class) | Threshold 0.5 | Threshold 0.3 |
|---|---|---|
| Recall (% of real churners caught) | 0.57 | ~0.76 |
| Precision (% of churn predictions that are correct) | 0.65 | ~0.51 |
| Churners caught / missed | 215 caught, 159 missed | 284 caught, 90 missed |

### 9. Threshold tuning — a business decision
By default the model predicts "churn" when its estimated probability exceeds **0.5**. Lowering this threshold to **0.3** makes the model more sensitive: it catches many more real churners (recall 0.57 → ~0.76) at the cost of more false alarms (precision drops).

This is the **precision/recall trade-off**. The "right" threshold is not a mathematical question but a business one: in telecom, **missing a churner** (losing a customer with no retention attempt) usually costs more than a **false alarm** (offering an unnecessary discount). For that reason, a lower threshold favoring recall is reasonable here.

### 10. Interpretation
Reading the logistic regression coefficients confirmed the EDA findings through an independent (mathematical) path:

**Strongest churn drivers (positive coefficients):**
- Fiber-optic internet (+0.73)
- Total charges (+0.64)
- Streaming TV / movies, electronic-check payment

**Strongest retention factors (negative coefficients):**
- **Tenure (−1.35)** — by far the most powerful signal; long-tenure customers stay.
- Two-year contract (−0.60), one-year contract (−0.31)

The fact that the model's coefficients agree with the visual EDA is a sign of a coherent, trustworthy analysis.

> Note: coefficients are read "all else being equal," and some features are correlated (fiber, high charges, and streaming tend to go together), so they describe broad trends rather than exact isolated effects.

---

## Key takeaways

- **Customers are lost early** — retention efforts should focus on the first months.
- **Month-to-month, fiber-optic, high-bill customers** are the highest-risk profile.
- **Tenure is the best protection** against churn.
- **Accuracy alone is misleading** on imbalanced data; recall and precision tell the real story.
- The decision threshold is a **business lever**, not a fixed value.

---

## Tech stack

- Python
- pandas (data handling)
- matplotlib & seaborn (visualization)
- scikit-learn (modeling, scaling, evaluation)

## How to run

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install pandas scikit-learn matplotlib seaborn jupyter

# 3. Download the dataset from Kaggle and place the CSV in the project folder
#    https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# 4. Open the notebook
jupyter notebook churn_analysis.ipynb
```

## Possible improvements

- Try a tree-based model (Random Forest, Gradient Boosting) and compare.
- Use techniques for imbalanced data (class weights, resampling such as SMOTE).
- Tune the decision threshold based on actual retention vs. acquisition costs.
- Add cross-validation for a more robust performance estimate.

---

*Built as a first machine learning portfolio project, with a focus on understanding every step rather than just running code.*
