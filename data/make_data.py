"""Generate the synthetic food-delivery dataset used by every notebook.

Run:  python data/make_data.py
Out:  data/deliveries.csv  (5,000 orders)

The same data is used for every algorithm, so only the algorithm changes.

Columns
-------
distance_km    how far the rider travels
hour           hour of day the order was placed (0-23)
is_rain        1 if it was raining
is_weekend     1 on Saturday/Sunday
city           Mumbai / Pune / Delhi / Bengaluru
order_value    order amount in rupees
prep_minutes   time the restaurant took to cook
rider_rating   rider's average rating (3.0-5.0)

Targets
-------
delivery_minutes   total minutes from order to door   -> regression
is_late            1 if delivery_minutes > 55         -> classification
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 5_000
LATE_AFTER_MINUTES = 55

rng = np.random.default_rng(SEED)

cities = rng.choice(["Mumbai", "Pune", "Delhi", "Bengaluru"], size=N_ORDERS,
                    p=[0.35, 0.20, 0.25, 0.20])
distance_km = np.round(rng.gamma(shape=2.0, scale=2.0, size=N_ORDERS) + 0.5, 1)
hour_weights = np.array([1, 1, 1, 1, 1, 1, 2, 3, 4, 4, 4, 6,
                         9, 9, 6, 4, 4, 5, 7, 10, 10, 8, 5, 3])
hour = rng.choice(np.arange(24), size=N_ORDERS, p=hour_weights / hour_weights.sum())
is_rain = (rng.random(N_ORDERS) < 0.2).astype(int)
is_weekend = (rng.random(N_ORDERS) < 2 / 7).astype(int)
order_value = np.round(rng.lognormal(mean=6.0, sigma=0.5, size=N_ORDERS), 0)
prep_minutes = np.round(rng.normal(12, 4, size=N_ORDERS).clip(3, 40), 1)
rider_rating = np.round(rng.uniform(3.0, 5.0, size=N_ORDERS), 1)

rush_hour = np.isin(hour, [12, 13, 19, 20, 21]).astype(int)
city_traffic = pd.Series(cities).map(
    {"Mumbai": 6.0, "Delhi": 4.0, "Bengaluru": 5.0, "Pune": 1.0}).to_numpy()

# The "true" rule the models will try to learn, plus noise.
delivery_minutes = (
    8
    + 3.5 * distance_km
    + prep_minutes
    + 7 * rush_hour
    + 9 * is_rain
    + 6 * is_rain * rush_hour          # rain AND rush is extra bad (an interaction)
    + city_traffic
    - 2.5 * (rider_rating - 4.0)
    + rng.normal(0, 4, size=N_ORDERS)
)
delivery_minutes = np.round(delivery_minutes.clip(10, None), 1)

# A few broken GPS readings: realistic outliers to practise on.
broken = rng.choice(N_ORDERS, size=15, replace=False)
delivery_minutes[broken] = np.round(rng.uniform(150, 240, size=15), 1)

df = pd.DataFrame({
    "distance_km": distance_km,
    "hour": hour,
    "is_rain": is_rain,
    "is_weekend": is_weekend,
    "city": cities,
    "order_value": order_value,
    "prep_minutes": prep_minutes,
    "rider_rating": rider_rating,
    "delivery_minutes": delivery_minutes,
})
df["is_late"] = (df["delivery_minutes"] > LATE_AFTER_MINUTES).astype(int)

out = Path(__file__).with_name("deliveries.csv")
df.to_csv(out, index=False)
print(f"Wrote {len(df):,} rows to {out}")
print(f"Late orders: {df['is_late'].mean():.1%}")
