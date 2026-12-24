# Selective demand recovery for perishables in quick-commerce dark stores

When a dark store sells out, its sales records stop showing what customers wanted. Forecasts trained on those records order too little. This project tests whether that hidden demand should be corrected for every product, or only for products that sell out often.

## Findings

Simulated on five random samples (4,992 store-product pairs in total) with LightGBM forecasts and a one-day shelf life:

- **Correcting hidden demand helps.** At the same fill rate (93.5%), full recovery leaves 11.1% less unsold stock than uncorrected sales, and selective recovery 9.4% less.
- **Selective recovery does not beat full recovery.** With safety buffers tuned on validation days it leaves 2.6% less stock, but it also serves slightly less demand (93.4% against 93.8%). At equal fill rates it leaves 1.9% more.
- **Selective recovery over-forecasts less.** Bias is +3.1%, against +4.5% for full recovery.
- **Shelf life matters most.** With a three- or seven-day life, waste is below 2% for every method.

| Leftover stock, LightGBM | Full vs uncorrected | Selective vs uncorrected | Selective vs full |
|---|---|---|---|
| Buffers tuned on validation days | -8.3% | -10.7% | -2.6% |
| Test fill rate fixed at 93.5% | -11.1% | -9.4% | +1.9% |

Seasonal naïve forecasts show the same pattern. All tables, with ranges over samples, are in [results/summary.md](results/summary.md).

## Method

1. **Sample** 100 stores and up to 10 products in each, for five seeds.
2. **Split** the 90 days into 56 for training, 14 for validation and 20 for testing.
3. **Build three sales histories:** uncorrected, full recovery, and selective recovery (only pairs whose training stockout share is above a threshold). A sold-out hour gets the median of in-stock sales at the same hour, on the same day type, over the previous 28 days.
4. **Forecast** next-day demand with seasonal naïve and LightGBM.
5. **Order** the forecast plus the smallest safety buffer that reaches a 95% fill rate on validation days. The threshold with the least validation waste is used for testing.
6. **Compare** waste on the test days, then again with every method's buffer set to give the same test fill rate. This second step is a diagnostic: a store could not do it in advance.

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

Download the training file from [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) and save it as `data/train.parquet`. Then:

```bash
python src/run_experiment.py    # about a minute, writes results/seed_*.json
python src/summarise.py         # writes results/summary.md
python -m pytest                # tests, no data needed
```

## Limitations

- Waste is simulated. The dataset has no stock quantities, disposals or costs, and its sales are normalised.
- The one-day results use fully stocked days only (about 58% of test days), so the busiest days may be missing.
- The 95% fill target was met on validation days but not on test days (93-94%).
- Median recovery is rough: in a masking test it underestimated hidden sales by 39%.
- The data comes from a Chinese grocery platform, so the results are untested for Indian stores.

## Data

Wang, Y. et al. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail.* [arXiv:2505.16319](https://arxiv.org/abs/2505.16319). The data is not included here.

## Author

Romil Lodha, BITS Pilani
