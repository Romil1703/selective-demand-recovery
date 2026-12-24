"""Demand recovery, forecasting and ordering simulation for FreshRetailNet-50K."""
from dataclasses import dataclass
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OPEN, CLOSE = 6, 22                    # trading hours 06:00-22:00
TRAIN, VAL, DAYS = 56, 14, 90          # days 1-56 train, 57-70 validation, 71-90 test
VAL_DAYS = range(TRAIN, TRAIN + VAL)
TEST_DAYS = range(TRAIN + VAL, DAYS)
LOOKBACK, MIN_MATCHES = 28, 3
FILL_TARGET = 0.95
BUFFERS = np.arange(0, 3.0001, 0.05)   # multiples of mean daily training sales


@dataclass
class Sample:
    keys: pd.DataFrame                 # store_id, product_id
    sales: np.ndarray                  # (pairs, days, trading hours)
    stockout: np.ndarray               # same shape, True = out of stock
    dow: np.ndarray                    # day of week per date

    def __post_init__(self):
        self.daily = self.sales.sum(2)
        self.full = ~self.stockout.any(2)
        self.stockout_share = self.stockout[:, :TRAIN].mean((1, 2))
        self.mean_train = self.daily[:, :TRAIN].mean(1)


def load_sample(path, n_stores, per_store, rng):
    """Draw random stores, then random products within each store."""
    ids = pq.read_table(path, columns=["store_id", "product_id"]).to_pandas().drop_duplicates()
    stores = rng.choice(ids.store_id.unique(), n_stores, replace=False)
    pairs = []
    for s in stores:
        products = ids[ids.store_id == s].product_id.values
        for p in rng.choice(products, min(per_store, len(products)), replace=False):
            pairs.append((s, p))
    pairs = pd.DataFrame(pairs, columns=["store_id", "product_id"])

    cols = ["store_id", "product_id", "dt", "hours_sale", "hours_stock_status", "stock_hour6_22_cnt"]
    df = pq.read_table(path, columns=cols,
                       filters=[("store_id", "in", [int(s) for s in stores])]).to_pandas()
    df = df.merge(pairs, on=["store_id", "product_id"]).sort_values(["store_id", "product_id", "dt"])
    dates = sorted(df.dt.unique())
    n = len(pairs)
    if len(dates) != DAYS or len(df) != n * DAYS:
        raise ValueError(f"expected {DAYS} dates for each of {n} pairs")

    sales = np.stack(df.hours_sale.values).reshape(n, DAYS, 24)[:, :, OPEN:CLOSE]
    out = np.stack(df.hours_stock_status.values).reshape(n, DAYS, 24)[:, :, OPEN:CLOSE]
    counts = df.stock_hour6_22_cnt.values.reshape(n, DAYS)
    if (out.sum(2) == counts).mean() <= 0.99:
        raise ValueError("hourly stockout flags do not match the 06:00-22:00 count")
    if (sales < 0).any():
        raise ValueError("negative sales found")
    keys = df[["store_id", "product_id"]].drop_duplicates().reset_index(drop=True)
    return Sample(keys, sales, out.astype(bool), pd.to_datetime(pd.Series(dates)).dt.dayofweek.values)


def recover(sales, stockout, dow, mask=None):
    """Fill missing hours with the median of comparable in-stock hours.

    Comparable = same pair, same hour, same day type (weekday/weekend), previous 28 days.
    Falls back to all day types if there are under 3 matches, then to recorded sales.
    `mask` marks hours to estimate instead of the flagged stockouts (used by the masking test).
    """
    missing = stockout if mask is None else mask
    weekend, filled = dow >= 5, sales.copy()
    for d in range(1, sales.shape[1]):
        lo = max(0, d - LOOKBACK)
        same = weekend[lo:d] == weekend[d]
        for h in range(sales.shape[2]):
            m = missing[:, d, h]
            if not m.any():
                continue
            hist, ok = sales[m, lo:d, h], ~stockout[m, lo:d, h]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows are handled below
                typed = np.nanmedian(np.where(ok & same, hist, np.nan), 1)
                pooled = np.nanmedian(np.where(ok, hist, np.nan), 1)
            est = np.where((ok & same).sum(1) >= MIN_MATCHES, typed,
                           np.where(ok.sum(1) >= MIN_MATCHES, pooled, np.nan))
            now = sales[m, d, h]
            filled[m, d, h] = np.where(np.isnan(est), now, np.maximum(now, est) if mask is None else est)
    return filled


def build_history(s, threshold):
    """Daily history. None = uncorrected, 0 = full recovery, >0 = selective recovery."""
    if threshold is None:
        return s.daily.copy(), 0.0
    chosen = s.stockout_share >= threshold
    history = s.daily.copy()
    if chosen.any():
        history[chosen] = recover(s.sales[chosen], s.stockout[chosen], s.dow).sum(2)
    return history, float(chosen.mean())


def seasonal_naive(s, history, seed):
    forecast = np.full_like(history, np.nan)
    forecast[:, 7:] = history[:, :-7]
    return forecast


def lightgbm(s, history, seed):
    n = len(history)
    x = pd.concat([pd.DataFrame({
        "pair": np.arange(n), "day": d, "y": history[:, d], "lag1": history[:, d - 1],
        "lag7": history[:, d - 7], "mean7": history[:, d - 7:d].mean(1), "dow": s.dow[d],
        "store": s.keys.store_id.values, "product": s.keys.product_id.values,
    }) for d in range(7, DAYS)])
    for c in ("dow", "store", "product"):
        x[c] = x[c].astype("category")
    features = ["lag1", "lag7", "mean7", "dow", "store", "product"]
    train = x[x.day < TRAIN]
    model = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, learning_rate=0.05,
                              random_state=seed, verbose=-1)
    model.fit(train[features], train.y)
    forecast = np.full_like(history, np.nan)
    forecast[x.pair.values, x.day.values] = np.clip(model.predict(x[features]), 0, None)
    return forecast


MODELS = {"seasonal_naive": seasonal_naive, "lightgbm": lightgbm}


def simulate(s, forecast, buffer, days, shelf_life):
    """Fill rate, waste rate and leftover stock for order = forecast + buffer."""
    order = np.clip(forecast + buffer * s.mean_train[:, None], 0, None)
    if shelf_life == 1:                # independent days, fully stocked days only
        keep = s.full[:, days]
        demand, q = s.daily[:, days][keep], order[:, days][keep]
        waste = np.maximum(q - demand, 0).sum()
        return {"fill": np.minimum(q, demand).sum() / demand.sum(), "waste": waste / q.sum(), "leftover": waste}

    stock = np.zeros((len(order), shelf_life))      # column = days of life already used
    sold = waste = demanded = ordered = 0.0
    for d in days:                     # order up to target, sell oldest first
        q = np.clip(order[:, d] - stock.sum(1), 0, None)
        stock[:, 0] += q
        need = s.daily[:, d].copy()
        ordered, demanded = ordered + q.sum(), demanded + need.sum()
        for age in range(shelf_life - 1, -1, -1):
            take = np.minimum(stock[:, age], need)
            stock[:, age] -= take
            need -= take
            sold += take.sum()
        waste += stock[:, -1].sum()
        stock[:, 1:] = stock[:, :-1].copy()
        stock[:, 0] = 0
    return {"fill": sold / demanded, "waste": waste / max(ordered, 1e-12), "leftover": waste}


def tune_buffer(s, forecast, shelf_life):
    """Smallest buffer that reaches the fill target on validation days."""
    for b in BUFFERS:
        r = simulate(s, forecast, b, VAL_DAYS, shelf_life)
        if r["fill"] >= FILL_TARGET:
            return float(b), r
    return None, None


def at_equal_fill(s, forecast, target):
    """Test-day result with the buffer solved so that fill rate equals `target`."""
    lo, hi = -1.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if simulate(s, forecast, mid, TEST_DAYS, 1)["fill"] < target:
            lo = mid
        else:
            hi = mid
    return simulate(s, forecast, hi, TEST_DAYS, 1)


def forecast_error(s, forecast):
    keep = s.full[:, TEST_DAYS]
    demand, f = s.daily[:, TEST_DAYS][keep], forecast[:, TEST_DAYS][keep]
    return {"wape": np.abs(f - demand).sum() / demand.sum(), "bias": (f - demand).sum() / demand.sum()}


def masking_test(s, rng):
    """Hide known sales in stockout-shaped blocks, then measure recovery error per block."""
    blocks = []
    for row in s.stockout[:, :TRAIN].reshape(-1, CLOSE - OPEN):
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        blocks += [(a, b - a) for a, b in zip(edges[::2], edges[1::2])]
    mask = np.zeros_like(s.stockout)
    for p in range(len(s.sales)):
        for d in TEST_DAYS:
            if s.full[p, d]:
                start, length = blocks[rng.integers(len(blocks))]
                mask[p, d, start:start + length] = True
    est = (recover(s.sales, s.stockout, s.dow, mask) * mask).sum(2)
    true = (s.sales * mask).sum(2)
    return {"wape": np.abs(est - true).sum() / true.sum(), "bias": (est.sum() - true.sum()) / true.sum(),
            "blocks": int(mask.any(2).sum())}
