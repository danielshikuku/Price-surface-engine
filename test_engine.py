import numpy as np
import engine


def test_iv_beats_ols():
    rows = engine.analyse(engine.demo_data())["results"]
    ok = [r for r in rows if r["elasticity"] is not None]
    assert ok
    iv = np.mean([abs(r["elasticity"] - r["true_elasticity"]) for r in ok])
    ols = np.mean([abs(r["ols_elasticity"] - r["true_elasticity"]) for r in ok])
    assert iv < ols


def test_no_cost_variation_means_hold():
    df = engine.demo_data(n_skus=1)
    df["cost"] = 10
    row = engine.analyse(df)["results"][0]
    assert row["action"] == "Hold" and row["elasticity"] is None
