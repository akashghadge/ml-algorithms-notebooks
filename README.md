# ML algorithms notebooks

Classic machine learning algorithms, learned by building them.

Each notebook takes one algorithm through three layers:

1. **From scratch:** a short NumPy version, so you can see how it works.
2. **Library:** the same thing with scikit-learn or XGBoost.
3. **Play:** change one setting and watch the result change.

It ends with a short note on the matching Amazon SageMaker built-in algorithm and its key hyperparameters (useful for the AWS MLA-C02 exam).

## The data

Every notebook uses the same synthetic food-delivery dataset, so only the algorithm changes.

`data/deliveries.csv` has 5,000 orders with distance, hour, rain, weekend, city, order value, prep time and rider rating.

| Target | Type | Meaning |
|---|---|---|
| `delivery_minutes` | Regression | Minutes from order to door |
| `is_late` | Classification | 1 if delivery took more than 55 minutes (about 22% of orders) |

The data includes a rain-and-rush-hour interaction and 15 broken GPS readings (outliers) to practise on.

To rebuild it: `python data/make_data.py`

## Roadmap

| # | Algorithm | Main idea | Status |
|---|---|---|---|
| 01 | Linear regression | Gradient descent, learning rate | Planned |
| 02 | Logistic regression | Probabilities, cross-entropy, threshold | Planned |
| 03 | Decision tree | Choosing the best yes/no question | Planned |
| 04 | Random forest | Many trees voting | Planned |
| 05 | Gradient boosting / XGBoost | Trees fixing earlier mistakes | Planned |
| 06 | k-means | Grouping without labels | Planned |
| 07 | PCA | Squeezing many columns into a few | Planned |
| 08 | k-nearest neighbours | Learning from similar examples | Planned |

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Open the folder in VS Code, choose the `.venv` interpreter, then open a notebook from `notebooks/`.
