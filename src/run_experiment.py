"""Run the experiment on one or more random samples and save one JSON file per seed."""
import argparse
import json
from pathlib import Path

import numpy as np

import recovery as r

THRESHOLDS = [None, 0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
EQUAL_FILL = [0.93, 0.935, 0.95]


def run(data, n_stores, per_store, seed):
    rng = np.random.default_rng(seed)
    s = r.load_sample(data, n_stores, per_store, rng)
    runs = []
    for t in THRESHOLDS:
        history, share = r.build_history(s, t)
        for name, model in r.MODELS.items():
            f = model(s, history, seed)
            row = {"threshold": t, "model": name, "share_corrected": share, **r.forecast_error(s, f)}
            for life in (1, 3, 7):
                b, val = r.tune_buffer(s, f, life)
                row[f"life_{life}"] = None if b is None else {
                    "buffer": b, "validation": val, "test": r.simulate(s, f, b, r.TEST_DAYS, life)}
            row["equal_fill"] = {str(x): r.at_equal_fill(s, f, x) for x in EQUAL_FILL}
            runs.append(row)
    return {"seed": seed, "pairs": len(s.keys), "stores": n_stores,
            "mean_stockout_share": s.stockout_share.mean(),
            "fully_stocked_test_share": s.full[:, r.TEST_DAYS].mean(),
            "masking_test": r.masking_test(s, rng), "runs": runs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/train.parquet")
    p.add_argument("--stores", type=int, default=100)
    p.add_argument("--per-store", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        res = run(a.data, a.stores, a.per_store, seed)
        path = a.out / f"seed_{seed}.json"
        path.write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f"{path}: {res['pairs']} pairs")
