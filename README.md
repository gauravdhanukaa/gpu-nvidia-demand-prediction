# NVIDIA GPU Demand Prediction

An end-to-end machine learning notebook covering GPU demand forecasting, supply estimation, shortage classification, customer clustering, anomaly detection, and what-if planning scenarios.

## Project Files

- `gpu_session_notebook_student_friendly.ipynb` - Original instructor/student notebook
- `gpu_session_notebook_student_friendly_executed.ipynb` - Notebook executed end-to-end with outputs
- `generate_project_data.py` - Reproducible simulated dataset generator
- `class_market_weekly.csv` - Weekly market, supply, demand, and shortage data
- `class_customers.csv` - Customer purchasing and contract data
- `class_orders.csv` - Order quantities, prices, and delivery timing data
- `requirements.txt` - Python dependencies

## Setup

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

Generate the simulated datasets:

```powershell
python generate_project_data.py
```

Execute the notebook:

```powershell
jupyter nbconvert --to notebook --execute gpu_session_notebook_student_friendly.ipynb --output gpu_session_notebook_student_friendly_executed.ipynb
```

## Important

The datasets are simulated for teaching and do not represent NVIDIA's actual operations or proprietary supply-chain data.
