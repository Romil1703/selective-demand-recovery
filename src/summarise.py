"""Summarise results/seed_*.json into results/summary.md."""
import argparse
import json
from pathlib import Path

import numpy as np


def pct(x):
    return f"{100 * np.mean(x):.1f}%"


def main(folder):
    files = [json.loads(f.read_text()) for f in sorted(folder.glob("seed_*.json"))]
    lines = [f"# Results ({len(files)} samples, {sum(f['pairs'] for f in files):,} store-product pairs in total)", "",
             "Averages over samples. One-day shelf life unless stated.", ""]
    for model in ("lightgbm", "seasonal_naive"):
        groups = {"Uncorrected": [], "Full recovery": [], "Selective": []}
        for f in files:
            runs = [x for x in f["runs"] if x["model"] == model]
            groups["Uncorrected"].append(next(x for x in runs if x["threshold"] is None))
            groups["Full recovery"].append(next(x for x in runs if x["threshold"] == 0))
            # threshold is chosen on validation days only
            groups["Selective"].append(min((x for x in runs if x["threshold"]),
                                           key=lambda x: x["life_1"]["validation"]["waste"]))
        a, b, c = groups.values()
        lines += [f"## {model}", "", "Thresholds chosen on validation: "
                  + ", ".join(f"{100 * x['threshold']:.0f}%" for x in c), "",
                  "| Measure | " + " | ".join(groups) + " |", "|---|---|---|---|"]
        rows = {"Pairs corrected": lambda x: x["share_corrected"], "WAPE": lambda x: x["wape"],
                "Bias": lambda x: x["bias"], "Test fill rate": lambda x: x["life_1"]["test"]["fill"],
                "Waste rate": lambda x: x["life_1"]["test"]["waste"],
                "Waste rate, 3-day life": lambda x: x["life_3"]["test"]["waste"],
                "Waste rate, 7-day life": lambda x: x["life_7"]["test"]["waste"]}
        for name, get in rows.items():
            lines.append(f"| {name} | " + " | ".join(pct([get(x) for x in g]) for g in (a, b, c)) + " |")
        lines += ["", "Leftover stock (negative = less waste), with the range over samples:", "",
                  "| Comparison | Full vs uncorrected | Selective vs uncorrected | Selective vs full |", "|---|---|---|---|"]

        def change(new, old, get):
            v = [100 * (get(x) / get(y) - 1) for x, y in zip(new, old)]
            return f"{np.mean(v):+.1f}% ({min(v):+.1f} to {max(v):+.1f})"

        views = {"Buffers tuned on validation": lambda x: x["life_1"]["test"]["leftover"]}
        for t in a[0]["equal_fill"]:
            views[f"Test fill rate fixed at {100 * float(t):.1f}%"] = lambda x, t=t: x["equal_fill"][t]["leftover"]
        for name, get in views.items():
            lines.append(f"| {name} | {change(b, a, get)} | {change(c, a, get)} | {change(c, b, get)} |")
        lines.append("")
    m = [f["masking_test"] for f in files]
    lines += ["## Masking test", "", f"Block-level WAPE {pct([x['wape'] for x in m])}, "
              f"bias {pct([x['bias'] for x in m])}.", ""]
    (folder / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    main(p.parse_args().results)
