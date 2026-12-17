from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
rng = np.random.default_rng(SEED)
OUT_DIR = Path(__file__).resolve().parent

families = ["Apex", "Nova", "Titan"]
regions = ["Americas", "Europe", "Asia Pacific"]
start = pd.Timestamp("2024-01-01")
weeks = pd.date_range(start, periods=104, freq="7D")

market_rows = []
for family_index, family in enumerate(families):
    family_scale = [1800, 2600, 3400][family_index]
    for region_index, region in enumerate(regions):
        region_scale = [1.12, 1.0, 1.08][region_index]
        launch_weeks = {(4 + family_index * 20), (55 + family_index * 10)}
        for week_index, week in enumerate(weeks):
            trend = 1 + 0.003 * week_index
            season = 1 + 0.12 * np.sin(2 * np.pi * week_index / 52)
            launch = 1.55 if week_index in launch_weeks else 1.0
            noise = rng.normal(1, 0.08)
            demand = max(100, family_scale * region_scale * trend * season * launch * noise)

            fab_capacity = demand * rng.uniform(0.88, 1.22)
            inventory = rng.uniform(500, 2600) * region_scale
            yield_rate = np.clip(rng.normal(91 - family_index * 2, 3), 78, 97)
            supplier_delay = np.clip(rng.beta(2.2, 5) + (0.08 if week_index > 68 else 0), 0, 1)
            lead_time = round(np.clip(rng.normal(24 + 18 * supplier_delay, 4), 14, 55))
            available = fab_capacity * (yield_rate / 100) + inventory * (1 - 0.25 * supplier_delay)
            available *= rng.uniform(0.92, 1.05)
            shortage = int(demand > available)
            ai_index = np.clip(100 + 0.32 * demand / family_scale + rng.normal(0, 8), 70, 145)
            price_index = np.clip(100 + rng.normal(0, 4) + 2 * np.sin(week_index / 8), 88, 116)

            market_rows.append({
                "week_start": week,
                "gpu_family": family,
                "region": region,
                "units_demanded": round(demand),
                "fab_capacity_units": round(fab_capacity),
                "inventory_start_units": round(inventory),
                "avg_lead_time_days": lead_time,
                "supplier_delay_index": round(supplier_delay, 3),
                "ai_demand_index": round(ai_index, 2),
                "price_index": round(price_index, 2),
                "yield_rate_pct": round(yield_rate, 2),
                "units_available": round(available),
                "shortage_flag": shortage,
            })

market = pd.DataFrame(market_rows)

market.loc[rng.choice(market.index, size=45, replace=False), "inventory_start_units"] = np.nan
market.loc[rng.choice(market.index, size=35, replace=False), "avg_lead_time_days"] = np.nan
market.loc[rng.choice(market.index, size=18, replace=False), "region"] = " americas "

customer_count = 700
customers = pd.DataFrame({
    "customer_id": [f"CUST-{i:04d}" for i in range(1, customer_count + 1)],
    "annual_units": rng.lognormal(mean=8.5, sigma=1.0, size=customer_count).round(),
    "avg_order_units": rng.lognormal(mean=5.2, sigma=0.75, size=customer_count).round(),
    "orders_per_year": rng.integers(4, 72, size=customer_count),
    "contract_months": rng.choice([3, 6, 12, 24, 36], size=customer_count, p=[0.15, 0.25, 0.35, 0.15, 0.10]),
    "price_sensitivity_score": rng.uniform(0.05, 0.95, size=customer_count).round(3),
})
customers.loc[rng.choice(customers.index, size=25, replace=False), "price_sensitivity_score"] = np.nan
customers = pd.concat([customers, customers.iloc[:8]], ignore_index=True)

order_count = 5000
orders = pd.DataFrame({
    "order_id": [f"ORD-{i:05d}" for i in range(1, order_count + 1)],
    "customer_id": rng.choice(customers["customer_id"].unique(), size=order_count),
    "quantity": rng.lognormal(mean=6.0, sigma=0.75, size=order_count).round().astype(int),
    "unit_price_usd": rng.normal(2800, 650, size=order_count).clip(900, 5200).round(2),
    "promised_days": rng.integers(7, 45, size=order_count),
})
orders["actual_days"] = (
    orders["promised_days"]
    + rng.normal(0, 5, size=order_count)
    + rng.choice([0, 0, 0, 12, -4], size=order_count)
).round().astype(int).clip(1, None)
anomaly_count = 120
anomaly_indices = rng.choice(orders.index, size=anomaly_count, replace=False)
orders.loc[anomaly_indices[:60], "quantity"] *= rng.integers(4, 10, size=60)
orders.loc[anomaly_indices[60:], "actual_days"] += rng.integers(20, 60, size=60)
orders = pd.concat([orders, orders.iloc[:10]], ignore_index=True)

market.to_csv(OUT_DIR / "class_market_weekly.csv", index=False)
customers.to_csv(OUT_DIR / "class_customers.csv", index=False)
orders.to_csv(OUT_DIR / "class_orders.csv", index=False)

print(f"Created {len(market)} market rows")
print(f"Created {len(customers)} customer rows")
print(f"Created {len(orders)} order rows")
