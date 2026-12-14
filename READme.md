# Price Surface Engine

## Run
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app:app --reload        # open http://127.0.0.1:8000
    pytest

## Your data
One row per product per week: `sku, week, price, quantity, cost`; optional `promo` (0/1) and `segment`.
`cost` is the unit cost at that week. All money is shown in pounds.

## Method
- 2SLS per product (and segment), log cost instrumenting log price, with promo and annual season controls.
- Products with first-stage F below 10 get no recommendation.
- Elasticities are shrunk toward the category mean (empirical Bayes), so upload one category at a time.
- Profit is maximised only within the 5th to 95th percentile of prices already charged.

## Limits to know before betting margin
- Cost is a valid instrument only if cost changes do not move demand by another route (check inflation, competitors).
- Elasticity is constant per product, so curves do not "bend"; no cross-price (BLP) effects yet.
  Constant elasticity also makes a separate revenue-maximising price meaningless (it sits at an edge).
- Intervals cover elasticity uncertainty only, not demand level, future cost or model error.
- Zero-sales weeks are dropped, which can bias slow sellers.
- Holdout error scores forecasting, not causality. Confirm big moves with a price test.
- No login or database. Do not expose it publicly as it stands.
