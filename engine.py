"""Causal price-response engine: per-product 2SLS (log cost instruments log price),
empirical-Bayes pooling, profit optimisation and uncertainty."""
import numpy as np
import pandas as pd

REQUIRED = ["sku", "week", "price", "quantity", "cost"]
MIN_ROWS, WEAK_F, DRAWS = 30, 10.0, 2000


def demo_data(n_skus=12, weeks=156, seed=7):
    """Synthetic weekly sales with known elasticity and deliberately endogenous prices."""
    rng, frames = np.random.default_rng(seed), []
    dates = pd.date_range("2023-12-04", periods=weeks, freq="W-MON")
    for i in range(n_skus):
        beta = rng.uniform(-3.5, -1.6)
        base_cost = rng.uniform(5, 30)
        shock = np.zeros(weeks)
        for t in range(1, weeks):
            shock[t] = 0.7 * shock[t - 1] + rng.normal(0, 0.07)
        cost = base_cost * np.exp(shock)
        u = rng.normal(0, 0.25, weeks)  # demand shock the seller sees and prices on
        markup = beta / (beta + 1) * rng.uniform(0.8, 1.2)
        price = cost * markup * np.exp(0.25 * u + rng.normal(0, 0.04, weeks))
        promo = (rng.random(weeks) < 0.1).astype(int)
        price = np.where(promo, price * 0.9, price)
        season = 0.2 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
        level = np.log(rng.uniform(80, 600)) - beta * np.log(base_cost * markup)
        qty = np.exp(level + beta * np.log(price) + 0.25 * promo + season + u)
        frames.append(pd.DataFrame(dict(
            sku=f"SKU-{4470 + i}", week=dates, price=price.round(2), quantity=qty.round(),
            cost=cost.round(2), promo=promo, true_elasticity=round(beta, 2))))
    return pd.concat(frames, ignore_index=True)


def clean(df):
    df = df.rename(columns=str.lower).copy()
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if "promo" not in df:
        df["promo"] = 0
    df["week"] = pd.to_datetime(df["week"], errors="coerce")
    for c in ["price", "quantity", "cost", "promo"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=REQUIRED + ["promo"])
    df = df[(df.price > 0) & (df.quantity > 0) & (df.cost > 0)]
    df["unit"] = df.sku.astype(str)
    if "segment" in df:
        df["unit"] += " / " + df.segment.astype(str)
    return df.sort_values(["unit", "week"])


def design(d):
    angle = 2 * np.pi * d.week.dt.dayofyear.to_numpy() / 365.25
    common = [d.promo.to_numpy(float), np.sin(angle), np.cos(angle)]
    one, lp, lc = np.ones(len(d)), np.log(d.price.to_numpy()), np.log(d.cost.to_numpy())
    X = np.column_stack([one, lp, *common])
    Z = np.column_stack([one, lc, *common])
    return X, Z, np.log(d.quantity.to_numpy()), lp, lc


def fit(y, X, Z):
    """Two-stage least squares with robust (HC1) errors. With Z = X this is OLS."""
    Xhat = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    beta = np.linalg.lstsq(Xhat, y, rcond=None)[0]
    e = y - X @ beta
    bread = np.linalg.pinv(Xhat.T @ Xhat)
    V = bread @ (Xhat.T @ (Xhat * (e ** 2)[:, None])) @ bread
    return beta, V * len(y) / (len(y) - X.shape[1])


def estimate(d):
    X, Z, y, lp, lc = design(d)
    F = 0.0
    if np.std(lc) > 1e-6:
        b1, V1 = fit(lp, Z, Z)
        F = float(b1[1] ** 2 / max(V1[1, 1], 1e-12))
    iv, V = fit(y, X, Z)
    ols, _ = fit(y, X, X)
    # backtest: fit on the first 80% of weeks, predict the rest at their actual prices
    k = int(len(d) * 0.8)
    b_tr, _ = fit(y[:k], X[:k], Z[:k])
    pred = np.exp(X[k:] @ b_tr) * np.mean(np.exp(y[:k] - X[:k] @ b_tr))
    actual = np.exp(y[k:])
    return dict(iv=iv, se2=float(max(V[1, 1], 1e-8)), ols=float(ols[1]), F=F,
                wape=float(np.abs(actual - pred).sum() / actual.sum()))


def pool(b, v):
    """DerSimonian-Laird random-effects shrinkage toward the category mean."""
    if len(b) < 3:
        return b, v
    w = 1 / v
    fixed = (w * b).sum() / w.sum()
    Q = (w * (b - fixed) ** 2).sum()
    tau2 = max(0.05, (Q - len(b) + 1) / (w.sum() - (w ** 2).sum() / w.sum()))
    mu = (b / (v + tau2)).sum() / (1 / (v + tau2)).sum()
    var = 1 / (1 / v + 1 / tau2)
    return var * (b / v + mu / tau2), var


def analyse(raw):
    df, rng = clean(raw), np.random.default_rng(0)
    units, skipped = [], []
    for name, d in df.groupby("unit"):
        if len(d) < MIN_ROWS or d.price.nunique() < 5:
            skipped.append(dict(unit=name, reason="needs 30+ weeks and 5+ distinct prices"))
            continue
        units.append((name, d, estimate(d)))
    if not units:
        raise ValueError("No product has enough history (30+ weeks, 5+ distinct prices).")
    strong = [i for i, u in enumerate(units) if u[2]["F"] >= WEAK_F]
    post = {}
    if strong:
        b, v = pool(np.array([units[i][2]["iv"][1] for i in strong]),
                    np.array([units[i][2]["se2"] for i in strong]))
        post = {i: (float(b[j]), float(v[j])) for j, i in enumerate(strong)}

    results = []
    for i, (name, d, est) in enumerate(units):
        row = dict(unit=name, weeks=len(d), first_stage_f=round(est["F"], 1),
                   ols_elasticity=round(est["ols"], 2), backtest_error=round(est["wape"], 3),
                   price=float(d.price.iloc[-1]), cost=float(d.cost.iloc[-1]))
        if "true_elasticity" in d:
            row["true_elasticity"] = float(d.true_elasticity.iloc[0])
        if i not in post:
            row.update(action="Hold", note="Cost barely moves price, so elasticity is not identified.",
                       elasticity=None, best_price=row["price"], gain=0, gain_low=0, gain_high=0, curve=None)
            results.append(row)
            continue
        b, var = post[i]
        p0, c = row["price"], row["cost"]
        recent = d.tail(13)
        q0 = float(np.mean(recent.quantity * (recent.price / p0) ** -b
                           * np.exp(-est["iv"][2] * recent.promo)))
        lo, hi = d.price.quantile([0.05, 0.95])
        grid = np.linspace(lo, hi, 60)
        profit = (grid - c) * q0 * (grid / p0) ** b * 52 / 12
        k = int(profit.argmax())
        best = float(grid[k])
        now = (p0 - c) * q0 * 52 / 12
        draws = rng.normal(b, var ** 0.5, DRAWS)[:, None]
        band = (grid - c) * q0 * (grid / p0) ** draws * 52 / 12
        gains = band[:, k] - now
        g_lo, g_hi = np.percentile(gains, [5, 95])
        action, note = ("Raise" if best > p0 else "Lower"), "90% interval for the gain is above zero."
        if b >= 0:
            action, note = "Hold", "Estimated demand rises with price; check the data."
        elif abs(best / p0 - 1) < 0.01:
            action, note = "Keep", "Current price is already close to the optimum."
        elif k in (0, len(grid) - 1):
            action, note = "Test", "Optimum is at the edge of prices you have tried. Test in small steps."
        elif g_lo <= 0:
            action, note = "Test", "The gain could be zero or negative. Run a price test first."
        row.update(
            elasticity=round(b, 2), se=round(var ** 0.5, 2), action=action, note=note,
            best_price=round(best, 2), gain=float(profit[k] - now),
            gain_low=float(g_lo), gain_high=float(g_hi),
            curve=dict(price=grid.tolist(), profit=profit.tolist(),
                       low=np.percentile(band, 5, axis=0).tolist(),
                       high=np.percentile(band, 95, axis=0).tolist(),
                       demand=(q0 * (grid / p0) ** b).tolist()))
        results.append(row)
    results.sort(key=lambda r: -r["gain"])
    return dict(results=results, skipped=skipped, rows_used=len(df))
