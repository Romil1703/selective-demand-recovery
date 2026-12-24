import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import recovery as r

DOW = np.arange(r.DAYS) % 7


def sample(sales, stockout):
    keys = pd.DataFrame({"store_id": [1], "product_id": [1]})
    return r.Sample(keys, sales, stockout, DOW)


def blank(value=1.0):
    shape = (1, r.DAYS, r.CLOSE - r.OPEN)
    return np.full(shape, value), np.zeros(shape, bool)


def test_stockout_hour_gets_median_and_others_stay():
    sales, out = blank(2.0)
    sales[0, 40, 5], out[0, 40, 5] = 0.0, True
    filled = r.recover(sales, out, DOW)
    assert filled[0, 40, 5] == 2.0
    assert (np.delete(filled.ravel(), 40 * 16 + 5) == 2.0).all()


def test_recovery_never_lowers_recorded_sales():
    sales, out = blank(1.0)
    sales[0, 40, 5], out[0, 40, 5] = 9.0, True
    assert r.recover(sales, out, DOW)[0, 40, 5] == 9.0


def test_recovery_ignores_future_days():
    sales, out = blank(1.0)
    out[0, 40, 5] = True
    later = sales.copy()
    later[0, 41:] = 100.0
    assert r.recover(sales, out, DOW)[0, 40, 5] == r.recover(later, out, DOW)[0, 40, 5]


def test_threshold_selects_pairs():
    sales, out = blank()
    out[0, :r.TRAIN, :4] = True        # out of stock in 25% of hours
    s = sample(sales, out)
    assert r.build_history(s, 0.20)[1] == 1.0
    assert r.build_history(s, 0.30)[1] == 0.0


def test_one_day_waste_and_fill():
    s = sample(*blank())               # demand = 16 a day
    over = r.simulate(s, np.full((1, r.DAYS), 20.0), 0, r.TEST_DAYS, 1)
    assert np.isclose(over["fill"], 1) and np.isclose(over["waste"], 4 / 20)
    under = r.simulate(s, np.full((1, r.DAYS), 8.0), 0, r.TEST_DAYS, 1)
    assert np.isclose(under["fill"], 0.5) and under["waste"] == 0


def test_longer_life_carries_stock_over():
    s = sample(*blank())
    res = r.simulate(s, np.full((1, r.DAYS), 20.0), 0, r.TEST_DAYS, 3)
    assert np.isclose(res["fill"], 1) and res["leftover"] == 0
