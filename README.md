# NVIDIA GPU Demand Prediction

This project is a complete, end-to-end machine learning case study for forecasting GPU demand and supply. It uses simulated data to demonstrate how a planning team could:

- forecast next-week demand and supply;
- classify whether a shortage is likely;
- segment customers into behavior groups;
- detect unusual order records;
- evaluate a simple what-if planning scenario.

The data is made for teaching and does not represent NVIDIA's real operations, confidential information, or an estimate of current market demand.

## 1. Project Objectives

The notebook answers five practical planning questions:

| Planning question | Machine learning task | Methods used |
|---|---|---|
| How many GPUs will customers want next week? | Regression | Linear Regression, Random Forest |
| How much supply will be available? | Regression | Linear Regression, Random Forest |
| Is a shortage likely? | Classification | Logistic Regression, Decision Tree, Random Forest, KNN |
| Which customers behave similarly? | Clustering | K-Means, Agglomerative Clustering, PCA |
| Which orders are unusual? | Anomaly detection | Isolation Forest |

## 2. Repository Structure

| File | Purpose |
|---|---|
| `gpu_session_notebook_student_friendly.ipynb` | Original student-friendly notebook with explanations and code |
| `gpu_session_notebook_student_friendly_executed.ipynb` | Notebook executed locally with outputs and charts |
| `generate_project_data.py` | Generates all three simulated CSV datasets |
| `class_market_weekly.csv` | Weekly demand, capacity, inventory, supply, and shortage data |
| `class_customers.csv` | Customer size, order frequency, contract length, and price sensitivity |
| `class_orders.csv` | Order quantity, price, promised delivery, and actual delivery |
| `requirements.txt` | Python package dependencies |

## 3. Prerequisites

Before starting, install:

1. **Python 3.10 or newer**
2. **Git**
3. **Visual Studio Code** with the Python and Jupyter extensions recommended
4. Internet access only for downloading Python packages and the repository

Confirm Python and Git are available:

```powershell
python --version
git --version
```

## 4. Download the Project

Clone the repository:

```powershell
git clone https://github.com/gauravdhanukaa/gpu-nvidia-demand-prediction.git
cd gpu-nvidia-demand-prediction
```

Alternatively, open the repository in VS Code and choose **Clone Git Repository**.

## 5. Create and Activate the Python Environment

Using a virtual environment prevents project packages from changing other Python projects.

From the project folder:

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell does not allow virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
& ".\.venv\Scripts\Activate.ps1"
```

Verify that the required packages are installed:

```powershell
python -c "import numpy, pandas, matplotlib, seaborn, sklearn; print('All required packages imported successfully')"
```

## 6. Generate the Simulated Data

The project does not need a private or externally downloaded data source. Generate the three CSV files by running:

```powershell
python generate_project_data.py
```

This creates:

- `class_market_weekly.csv`
- `class_customers.csv`
- `class_orders.csv`

The generator is deterministic because it uses a fixed random seed. Running it again creates the same teaching dataset.

Expected data characteristics:

| File | Approximate row count | Key fields |
|---|---:|---|
| Market | 936 | `week_start`, `units_demanded`, `units_available`, `shortage_flag` |
| Customers | 708 | `annual_units`, `avg_order_units`, `contract_months` |
| Orders | 5,010 | `quantity`, `unit_price_usd`, `actual_days`, `promised_days` |

Inspect the data before modeling:

```python
import pandas as pd

market = pd.read_csv("class_market_weekly.csv")
customers = pd.read_csv("class_customers.csv")
orders = pd.read_csv("class_orders.csv")

print(market.shape)
print(market.head())
print(customers.shape)
print(orders.shape)
```

## 7. Open the Notebook

In VS Code:

1. Open the project folder.
2. Open `gpu_session_notebook_student_friendly.ipynb`.
3. Select **Python 3** or the `.venv` interpreter as the kernel.
4. Run cells in order using **Run All** or run each cell with the play button.

The notebook can also be started in Jupyter:

```powershell
jupyter notebook
```

Then open `gpu_session_notebook_student_friendly.ipynb` in the browser.

## 8. Notebook Step-by-Step Process

### Step 1: Import libraries and configure the environment

The notebook imports:

- pandas and NumPy for data handling;
- Matplotlib and Seaborn for charts;
- scikit-learn for preprocessing and machine learning;
- Python warnings and JSON utilities for clean output and checkpoint storage.

### Step 2: Load and explore market data

The notebook reads `class_market_weekly.csv`, displays the first rows, checks types, counts missing values and duplicate records, and summarizes numeric columns.

It explores:

- demand by GPU family;
- shortage rates by family and region;
- demand against factory capacity;
- correlations between market variables.

### Step 3: Clean the data

The cleaning process:

1. removes exact duplicate rows;
2. standardizes region names;
3. identifies demand values above five times the same family-region median;
4. fills missing inventory and lead-time values using the family-region median;
5. records cleaning statistics in the `checkpoints` dictionary.

The five-times rule is suitable for this simulated dataset. Real production data requires investigation before deleting or correcting flagged records.

### Step 4: Engineer time features

The notebook creates historical predictors:

- `demand_lag1`: demand one week earlier;
- `demand_lag2`: demand two weeks earlier;
- `demand_roll4`: average demand over the prior four completed weeks;
- `week_of_year`: seasonal week number.

The lags are created with `shift()`, so current-week demand cannot enter its own predictor set.

### Step 5: Split the data by time

The latest 24 distinct weeks are reserved for testing. Earlier observations are used for training.

A time split is used instead of a random split because supply planning must predict the future using information available before that future period.

### Step 6: Forecast demand

The demand models compare:

- a naive last-week baseline;
- Linear Regression;
- Random Forest.

The main demand features include previous demand, rolling demand, market signals, factory capacity, inventory, week, GPU family, and region.

Evaluate with:

- **MAE**: typical absolute forecast error;
- **RMSE**: larger-error-sensitive forecast error;
- **R²**: fit relative to predicting the test-set mean.

### Step 7: Forecast supply

The supply target is `units_available`. Supply models use capacity, inventory, yield, supplier delay, and lead time.

The comparison includes a training-mean baseline, Linear Regression, and Random Forest.

### Step 8: Classify shortage risk

The target is `shortage_flag`:

- `0` means no shortage;
- `1` means a shortage.

The notebook compares:

- Logistic Regression;
- Decision Tree;
- Random Forest;
- KNN.

All scale-sensitive models use a pipeline with `StandardScaler` fitted only on training data.

Evaluate the models using:

- accuracy;
- precision;
- recall;
- F1;
- a confusion matrix.

Recall is especially important when missing a shortage is costly. Precision is important when false alarms waste planning effort.

### Step 9: Demonstrate the forecast-gap rule

A business rule predicts a shortage whenever forecast demand is greater than forecast supply:

```python
gap_pred = lr_demand.predict(demand_test) > lr_supply.predict(supply_test)
```

This rule is tested against the true shortage label. It often performs well because shortage status is based on the relationship between demand and available supply.

### Step 10: Demonstrate and avoid leakage

The notebook deliberately adds `coverage_ratio = units_available / units_demanded` in a separate example. This variable is not legitimate for real forecasting because it uses answers available only after the period is over.

Its F1 score is artificially high. The lesson is to verify that every predictor is available at the moment a prediction must be made.

### Step 11: Segment customers

The customer data is standardized and grouped using K-Means.

The notebook:

1. removes duplicate customers;
2. fills missing price-sensitivity values;
3. scales the five customer features;
4. compares cluster counts from two to seven;
5. uses elbow and silhouette measures;
6. chooses four clusters as an actionable business compromise;
7. summarizes cluster averages;
8. visualizes clusters with PCA.

Cluster numbers are arbitrary. Interpret groups using their feature averages rather than relying on a specific cluster number.

### Step 12: Detect unusual orders

The order anomaly detector uses:

- `quantity`
- `unit_price_usd`
- `delay_days`

Isolation Forest is configured with `contamination=0.02`, placing roughly two percent of orders in a review queue.

A flagged order is a candidate for investigation, not proven fraud or error. Large legitimate orders and known customer exceptions should remain in context.

### Step 13: Run what-if scenarios

The `scenario()` function accepts assumptions for demand, inventory, capacity, yield, supplier delay, and lead time. It returns:

- forecast demand;
- forecast supply;
- demand-supply gap;
- supply coverage ratio;
- shortage warning.

Example:

```python
result = scenario(
    gpu_family="Apex",
    region="Americas",
    ai_demand_index=115,
    price_index=100,
    week_of_year=47,
    demand_lag1=4000,
    demand_lag2=3800,
    demand_roll4=3900,
    fab_capacity_units=4200,
    inventory_start_units=800,
    yield_rate_pct=80,
    supplier_delay_index=0.8,
    avg_lead_time_days=45,
)

print(result)
```

### Step 14: Collect final checkpoints

The notebook stores key outcomes in `checkpoints`, including:

- cleaning counts;
- model splits;
- demand and supply metrics;
- shortage model scores;
- customer cluster sizes;
- PCA variance;
- anomaly counts;
- what-if scenarios.

The final cell prints these results as formatted JSON.

## 9. Execute the Notebook from the Command Line

To rerun every notebook cell and save a fresh executed copy:

```powershell
jupyter nbconvert `
  --to notebook `
  --execute gpu_session_notebook_student_friendly.ipynb `
  --output gpu_session_notebook_student_friendly_executed.ipynb `
  --ExecutePreprocessor.timeout=600
```

Use the following command from the project folder if Jupyter cannot find the virtual-environment kernel:

```powershell
python -m ipykernel install --user --name gpu-demand-project --display-name "GPU Demand Project"
```

Select **GPU Demand Project** as the notebook kernel.

## 10. Export a Notebook Report

Export HTML:

```powershell
jupyter nbconvert --to html gpu_session_notebook_student_friendly_executed.ipynb --output gpu-demand-report.html
```

Export PDF if a working LaTeX installation is available:

```powershell
jupyter nbconvert --to pdf gpu_session_notebook_student_friendly_executed.ipynb --output gpu-demand-report.pdf
```

## 11. Metrics Reference

| Task | Metric | Meaning | Better direction |
|---|---|---|---|
| Regression | MAE | Average absolute error in GPU units | Lower |
| Regression | RMSE | Error that penalizes large misses | Lower |
| Regression | R² | Improvement over predicting the test mean | Higher |
| Classification | Accuracy | Percentage of all predictions correct | Higher, but incomplete |
| Classification | Precision | Share of shortage alarms that are correct | Higher |
| Classification | Recall | Share of real shortages identified | Higher |
| Classification | F1 | Balance of precision and recall | Higher |
| Clustering | Inertia | Within-cluster distance | Lower, but compare across cluster counts |
| Clustering | Silhouette | Separation between clusters | Higher |
| PCA | Explained variance | Variation retained by components | Higher |

## 12. Business Interpretation

The project demonstrates four important planning lessons:

1. A simple baseline should be measured before testing machine learning.
2. A time-based split is required to represent real forecasting.
3. Predictors must be available before the target period begins.
4. Metric choice must reflect business costs.

For a shortage classifier, reduce false negatives if missed shortages are more expensive than extra checks. Reduce false positives if false alarms create expensive inventory or operational commitments.

## 13. Troubleshooting

### `ModuleNotFoundError`

Activate `.venv`, then install dependencies:

```powershell
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

### CSV file not found

Generate the files:

```powershell
python generate_project_data.py
```

Then ensure the command is running from the repository folder:

```powershell
Get-Location
Get-ChildItem *.csv
```

### Kernel cannot start

Install the kernel and restart VS Code:

```powershell
python -m pip install ipykernel
python -m ipykernel install --user --name gpu-demand-project --display-name "GPU Demand Project"
```

### Execution freezes or times out

Increase the nbconvert timeout:

```powershell
--ExecutePreprocessor.timeout=600
```

Also close unnecessary applications before running Random Forest and clustering tasks.

## 14. Reproducibility Checklist

Before presentation or submission:

1. run `python generate_project_data.py`;
2. verify that all three CSV files exist;
3. select the `.venv` or `gpu-demand-project` kernel;
4. run the original notebook from top to bottom;
5. verify that no error output remains;
6. save the executed notebook;
7. review the charts and final JSON checkpoints;
8. state that the data and results are simulated.

## 15. Limitations

This prototype does not include every real-world planning constraint, including:

- supplier allocation;
- contract priority;
- factory downtime;
- shipping delays;
- customs and trade restrictions;
- manufacturing scrap beyond the simplified yield model;
- real customer behavior;
- actual NVIDIA confidential data.

Do not use the example forecasts as production financial or operational decisions.
